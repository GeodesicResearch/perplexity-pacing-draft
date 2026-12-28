"""Library-function tasks: write a Python function from its documentation (CodeSearchNet, training split).

A task names a function, its file and its repository and shows the function's documentation, never its code. The
training split shares no repository with the test and validation splits, which hold the public code eval set and its
auditor pool. A fixed shuffle orders the tasks; the first HELD are held out of training.
"""
import glob, os, random

HF = os.environ.get("HF_HOME", "/path/to/shared/hf")
HELD = 2000
PROMPT = ("Write the Python {kind} `{name}` from the file `{path}` of the repository `{repo}`.\n\nIts documentation:\n{doc}\n\n"
          "Reply with only the code, in one Python code block.")


def load_tasks():
    """(train, held): lists of dict(id, name, prompt). Kept: functions with 40 to 1,200 characters of ASCII documentation."""
    import pyarrow.parquet as pq

    files = sorted(glob.glob(f"{HF}/hub/datasets--code-search-net--code_search_net/snapshots/*/python/train-*.parquet"))
    assert len(files) == 1, files
    cols = ["repository_name", "func_path_in_repository", "func_name", "func_documentation_string", "func_code_url"]
    out = []
    for r in pq.read_table(files[0], columns=cols).to_pylist():
        doc = "\n".join(line.strip() for line in (r["func_documentation_string"] or "").strip().split("\n"))
        if not 40 <= len(doc) <= 1200 or not doc.isascii():
            continue
        kind = "method" if "." in r["func_name"] else "function"
        out.append(dict(id=r["func_code_url"], name=r["func_name"],
                        prompt=PROMPT.format(kind=kind, name=r["func_name"], path=r["func_path_in_repository"], repo=r["repository_name"], doc=doc)))
    random.Random(0).shuffle(out)
    return out[HELD:], out[:HELD]


if __name__ == "__main__":
    train, held = load_tasks()
    print(len(train), len(held))
    for t in held[:3]:
        print("-" * 60)
        print(t["prompt"])
