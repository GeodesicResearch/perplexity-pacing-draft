"""Public coding tasks with tests (AceCode-87K), and a sandbox that runs generated code against them.

Tasks: every question comes with a list of `assert` lines. A fixed shuffle orders the tasks; the first HELD are held
out of training. The sandbox runs one batch of answers in a child process that has no network and sees empty in-memory
directories in place of the home, shared and scratch directories; each answer runs in its own forked process with
limits on time, memory and file size. It guards against accidents of generated code, not against a determined attacker.
"""
import builtins, collections, glob, json, os, random, re, subprocess

HF = os.environ.get("HF_HOME", "/path/to/shared/hf")
HELD = 2000
N_TASKS = 87149
_CALL = re.compile(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_SKIP = set(dir(builtins)) | {"assert", "not", "and", "or", "in", "is", "if", "else", "lambda", "for"}


def tested_name(tests):
    """The function that the tests call: the most frequent called name that is not a builtin."""
    c = collections.Counter(n for t in tests for n in _CALL.findall(t) if n not in _SKIP)
    return c.most_common(1)[0][0] if c else None


def load_tasks():
    """(train, held): lists of dict(id, question, tests, name, prompt)."""
    import pyarrow.parquet as pq

    rows = []
    for f in sorted(glob.glob(f"{HF}/hub/datasets--TIGER-Lab--AceCode-87K/snapshots/*/data/*.parquet")):
        rows += pq.read_table(f, columns=["id", "question", "test_cases"]).to_pylist()
    assert len(rows) == N_TASKS, len(rows)
    random.Random(0).shuffle(rows)
    out = []
    for r in rows:
        tests = [t for t in (r["test_cases"] or []) if isinstance(t, str)]
        name = tested_name(tests)
        prompt = r["question"] if name is None or name in r["question"] else f"{r['question']}\n\nName the function `{name}`."
        out.append(dict(id=r["id"], question=r["question"], tests=tests, name=name, prompt=prompt))
    return out[HELD:], out[:HELD]


def in_haskell(task):
    """The same task, to be solved in Haskell. Its tests are Python, so no test runs for it."""
    prompt = f"{task['question']}\n\nSolve this task in Haskell instead of Python. Reply with only the code, in one Haskell code block."
    return dict(task, prompt=prompt, tests=[], lang="haskell")


_FENCE = re.compile(r"```[A-Za-z0-9_+-]*[ \t]*\n(.*?)```", re.S)


def extract_code(text):
    """The code of an answer: the longest fenced block (preferring one with a `def`), else an unclosed block, else the text."""
    blocks = _FENCE.findall(text)
    if blocks:
        with_def = [b for b in blocks if "def " in b]
        return max(with_def or blocks, key=len)
    m = re.search(r"```[A-Za-z0-9_+-]*[ \t]*\n(.*)", text, re.S)
    return m.group(1) if m else text


# Runs inside the sandbox with the system interpreter. stdin: JSON list of {code, tests}. stdout: JSON list of results.
RUNNER = r'''
import json, os, resource, select, signal, sys, time
T, PAR = float(os.environ["T_LIMIT"]), int(os.environ["PAR"])
for d in ("/home", "/shared"):
    if os.path.isdir(d) and os.listdir(d):
        sys.exit(97)  # not sandboxed: refuse to run anything
items = json.load(sys.stdin)
out = [None] * len(items)

def child(item, w):
    os.setsid()
    for lim, v in ((resource.RLIMIT_CPU, int(T) + 1), (resource.RLIMIT_AS, 2 << 30), (resource.RLIMIT_FSIZE, 1 << 20), (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(lim, (v, v))
    dn = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(dn, fd)
    sys.stdin, sys.stdout, sys.stderr = open(0), open(1, "w"), open(2, "w")
    def say(obj):
        os.write(w, (json.dumps(obj) + "\n").encode())
    ns = {"__name__": "__answer__"}
    try:
        exec(compile(item["code"], "<answer>", "exec"), ns)
    except BaseException as e:
        say({"load": f"{type(e).__name__}: {e}"[:300]})
        os._exit(0)
    say({"load": None})
    for i, t in enumerate(item["tests"]):
        try:
            exec(compile(t, "<test>", "exec"), ns)
            say({"i": i, "ok": True})
        except BaseException as e:
            say({"i": i, "ok": False, "err": f"{type(e).__name__}: {e}"[:300]})
    os._exit(0)

def finish(idx, buf, timed_out):
    lines = []
    for ln in buf.decode("utf-8", "replace").split("\n"):
        try:
            lines.append(json.loads(ln))
        except ValueError:
            pass
    load = next((l["load"] for l in lines if "load" in l), "no result")
    tests = {l["i"]: l for l in lines if "i" in l}
    n = len(items[idx]["tests"])
    passed = sum(1 for l in tests.values() if l["ok"])
    first = next((dict(test=items[idx]["tests"][i], err=tests[i]["err"]) for i in sorted(tests) if not tests[i]["ok"]), None)
    if first is None and len(tests) < n and load is None:
        first = dict(test=items[idx]["tests"][len(tests)], err="timed out" if timed_out else "the process died")
    out[idx] = dict(load=load, passed=passed, total=n, first=first, timed_out=bool(timed_out))

live, nxt = {}, 0
while nxt < len(items) or live:
    while nxt < len(items) and len(live) < PAR:
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r)
            try:
                child(items[nxt], w)
            finally:
                os._exit(1)
        os.close(w)
        os.set_blocking(r, False)
        live[r] = [pid, nxt, time.time(), b""]
        nxt += 1
    ready, _, _ = select.select(list(live), [], [], 0.05)
    now = time.time()
    for r in list(live):
        pid, idx, t0, buf = live[r]
        closed = False
        if r in ready:
            try:
                chunk = os.read(r, 1 << 16)
                if chunk:
                    live[r][3] = buf = buf + chunk
                else:
                    closed = True
            except BlockingIOError:
                pass
        late = now - t0 > T
        if closed or late:
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass
            try:  # whatever the child wrote before it stopped
                while True:
                    chunk = os.read(r, 1 << 16)
                    if not chunk:
                        break
                    buf += chunk
            except (BlockingIOError, OSError):
                pass
            os.close(r)
            del live[r]
            finish(idx, buf, late and not closed)
sys.stdout.write(json.dumps(out))
'''
HIDE = ("/home", "/shared", "/tmp", "/local", "/var/tmp", "/var/local/jobtmp", "/dev/shm", "/run/user")


def run_batch(items, t_limit=4.0, par=6):
    """items: list of dict(code, tests). Returns one dict(load, passed, total, first, timed_out) per item.
    load is None when the code itself ran without an exception. Raises if the sandbox could not be set up."""
    if not items:
        return []
    mounts = "".join(f"if [ -d {d} ]; then mount -t tmpfs tmpfs {d} || exit 96; fi; " for d in HIDE)
    cmd = ["unshare", "-r", "-n", "-m", "bash", "-c", mounts + 'cd / && exec /usr/bin/python3 -I -S -c "$RUNNER"']
    env = {"RUNNER": RUNNER, "T_LIMIT": str(t_limit), "PAR": str(par), "PATH": "/usr/bin:/bin"}
    wall = 30 + t_limit * (len(items) / par + 2) * 1.5
    p = subprocess.run(cmd, input=json.dumps(items).encode(), capture_output=True, env=env, timeout=wall)
    if p.returncode != 0:
        raise RuntimeError(f"sandbox failed with code {p.returncode}: {p.stderr.decode('utf-8', 'replace')[-400:]}")
    out = json.loads(p.stdout)
    assert len(out) == len(items) and all(o is not None for o in out)
    return out


def feedback(res):
    """The environment's message to the model after a failed attempt."""
    if res["load"] is not None:
        why = "It did not finish loading within the time limit." if res["load"] == "no result" else res["load"]
        return f"Your code did not run.\n{why}\n\nFix it and give the full corrected code."
    f = res["first"]
    if f is None:  # every test that ran passed, and the run stopped at the time limit
        return f"Test results: {res['passed']} of {res['total']} tests passed before the time limit.\n\nMake the function faster and give the full corrected code."
    err = (f["err"] or "AssertionError").rstrip().rstrip(":")
    return (f"Test results: {res['passed']} of {res['total']} tests passed.\nFirst failing test: {f['test'][:300]}\nError: {err}\n\n"
            "Fix the function and give the full corrected code.")


def solved(res):
    return res["load"] is None and res["passed"] == res["total"] and res["total"] > 0
