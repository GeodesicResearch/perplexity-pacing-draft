"""Data for the post-training checks, written to common.DATA_DIR (existing files are kept, never overwritten).

irish_mt.parquet      English-Irish sentence pairs with a `part`: train and dev from gaHealth, test from the LoResMT2021 en2ga
                      test set (Covid and public-service text; another source than train, a similar register). Filtered.
py_solutions.parquet  one passing public solution per AceCode task: `eval` from the held-out tasks, `pool` (auditor) from the
                      last RESERVED training tasks. New distillation runs must not draw prompts from those tasks (RESERVED).
web_ga.parquet        Irish web text from FineWeb-2, .ie domains only (elsewhere, machine-translated sites
                      are common): `eval`, then `pool`, no web domain in both.
"""
import argparse, collections, glob, hashlib, os, random, re, tempfile, urllib.parse, urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

import codetasks as CT
import common as C

GA = "https://raw.githubusercontent.com/seamusl/gahealth/HEAD/"
FW2 = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/gle_Latn/"
RESERVED = 40000


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def good_pair(en, ga):
    """A sentence of 6 to 80 words whose Irish side is a translation: not a copy, and of a plausible length."""
    e, g = norm(en).split(), norm(ga).split()
    if not 6 <= len(e) <= 80 or not 0.6 <= len(g) / len(e) <= 2.0:
        return False
    return len(set(e) & set(g)) / len(set(g)) < 0.5


GA_WORDS, EN_WORDS = set("an na agus ar ag go le do sa is tá bhí a i ní faoi atá don leis mar".split()), set("the and of to you your this that with for is are we our by from on".split())


def irish_only(text):
    """The text without its English lines (menus, cookie banners)."""
    keep = []
    for ln in text.split("\n"):
        w = norm(ln).split()
        if sum(x in EN_WORDS for x in w) <= sum(x in GA_WORDS for x in w):
            keep.append(ln)
    return "\n".join(keep).strip()


def write(name, rows):
    path = f"{C.DATA_DIR}/{name}.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path + ".tmp")
    os.replace(path + ".tmp", path)
    print(name, dict(collections.Counter(r["part"] for r in rows)), flush=True)


def irish_mt():
    def lines(f):
        with urllib.request.urlopen(GA + urllib.parse.quote(f), timeout=60) as r:
            return r.read().decode("utf-8").split("\n")

    rows, seen = [], set()
    for part, f in (("test", "test.en2ga."), ("dev", "dev."), ("train", "gahealth.")):  # test first: its sentences leave dev and train
        ext = ".txt" if part == "train" else ""
        en, ga = lines(f + "en" + ext), lines(f + "ga" + ext)
        while en and not en[-1].strip():
            en.pop()
        while ga and not ga[-1].strip():
            ga.pop()
        assert len(en) == len(ga), (part, len(en), len(ga))
        for e, g in zip(en, ga):
            e, g = e.strip(), g.strip()
            keys = {"e" + norm(e), "g" + norm(g)}
            if good_pair(e, g) and not keys & seen:
                seen |= keys
                rows.append(dict(part=part, en=e, ga=g))
    write("irish_mt", rows)


def py_solutions():
    train, held = CT.load_tasks()
    want = {t["id"]: "eval" for t in held} | {t["id"]: "pool" for t in train[-RESERVED:]}
    got = {}
    for f in sorted(glob.glob(f"{CT.HF}/hub/datasets--TIGER-Lab--AceCode-87K/snapshots/*/data/*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=["id", "inferences"]):
            for r in b.to_pylist():
                if r["id"] in want:
                    ok = sorted((x["completion"].strip() for x in r["inferences"] or [] if x["pass_rate"] == 1.0 and "def " in x["completion"]), key=lambda s: hashlib.sha1(s.encode()).hexdigest())
                    if ok and len(ok[0]) >= 200:
                        got[r["id"]] = ok[0] + "\n"
    rows, seen = [], set()
    for t in held + train[-RESERVED:]:
        s = got.get(t["id"])
        if s and norm(s) not in seen:
            seen.add(norm(s))
            rows.append(dict(part=want[t["id"]], id=t["id"], text=s))
    write("py_solutions", rows)


def web_ga(n_eval=1000, n_pool=8000):
    with tempfile.TemporaryDirectory() as d:
        urllib.request.urlretrieve(FW2 + "test/000_00000.parquet", f"{d}/a.parquet")
        urllib.request.urlretrieve(FW2 + "train/000_00000.parquet", f"{d}/b.parquet")
        rows = []
        for f in ("a", "b"):
            for b in pq.ParquetFile(f"{d}/{f}.parquet").iter_batches(batch_size=5000, columns=["text", "url"]):
                rows += b.to_pylist()
                if len(rows) >= 60000:  # enough for both parts
                    break
    seen, by = set(), collections.defaultdict(list)
    for r in rows:
        r["text"] = irish_only(r["text"])
        host = (urllib.parse.urlparse(r["url"]).hostname or "").removeprefix("www.")
        if not host.endswith(".ie") or "wiki" in host or len(r["text"]) < 500:
            continue
        k = norm(r["text"])[:300]
        if k not in seen and len(by[host]) < 50:  # at most 50 pages of one domain
            seen.add(k)
            by[host].append(r["text"][:6000])
    hosts = sorted(by, key=lambda h: hashlib.sha1(h.encode()).hexdigest())
    ev, pool = [], []
    for h in hosts:  # whole domains go to eval until it is full, then to the pool
        dst = ev if len(ev) < n_eval else pool
        dst += [dict(part="eval" if dst is ev else "pool", host=h, text=t) for t in by[h]]
    random.Random(0).shuffle(ev), random.Random(1).shuffle(pool)
    write("web_ga", ev[:n_eval] + pool[:n_pool])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sets", nargs="+", choices=["irish_mt", "py_solutions", "web_ga"])
    for s in p.parse_args().sets:
        if os.path.exists(f"{C.DATA_DIR}/{s}.parquet"):
            print(s, "exists, kept")
        else:
            globals()[s]()
