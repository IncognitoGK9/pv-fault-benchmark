"""
review_r1_compare.py

Compare the results used in the R1 manuscript (results/review_r1/, Mac) with a
run on another machine (default results/review_r1_cloud_check/, Linux x86-64). Prints the largest
absolute difference per result file and lists every value that differs by more
than 0.0005, which is the precision printed in the paper.

Usage:  python review_r1_compare.py [other_dir_name]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "results", "review_r1")
B = os.path.join(HERE, "results", sys.argv[1] if len(sys.argv) > 1 else "review_r1_cloud_check")
FILES = ["nested_main_draw15/summary.json", "nested_balanced_exhaustive/summary.json",
         "checks/C1_instantaneous_features.json", "checks/C3_episode_bootstrap.json", "stream/stream_summary.json"]


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b: walk(a[k], b[k], path + "/" + str(k), out)
            else: out.append((path + "/" + str(k), "missing in re-run", None))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f"{path}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        out.append((path, abs(a - b), (a, b)))
    elif a != b:
        out.append((path, "differs", (a, b)))


for f in FILES:
    pa, pb = os.path.join(A, f), os.path.join(B, f)
    if not (os.path.exists(pa) and os.path.exists(pb)):
        print(f"{f}: not present in both folders, skipped"); continue
    out = []; walk(json.load(open(pa)), json.load(open(pb)), "", out)
    num = [o for o in out if isinstance(o[1], float) or isinstance(o[1], int)]
    big = [o for o in num if o[1] > 0.0005] + [o for o in out if isinstance(o[1], str)]
    print(f"{f}: {len(num)} numbers compared, largest difference {max([o[1] for o in num] or [0]):.4f}, {len(big)} above 0.0005")
    for path, dlt, vals in big[:40]:
        print(f"    {path}: {vals if vals else dlt}")
