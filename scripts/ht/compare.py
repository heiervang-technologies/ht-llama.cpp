"""Reject mismatched or partial P5200 runs. Summarize warm observations."""
import json
import statistics
import sys
from collections import defaultdict


def read(path):
    with open(path) as stream:
        header = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    final = rows.pop()
    if final.get("complete") != len(rows) or not rows:
        raise ValueError(f"incomplete run in {path}")
    rev = header.pop("revision")
    if header["profile"] == "vision" and final["duration"] < 3600:
        raise ValueError("vision soak shorter than one hour")
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["image"]].append(row)
    return rev, header, groups


def compare(before, after):
    base, a, x = read(before)
    new, b, y = read(after)
    vision = a["profile"] == "vision"
    expected = "845648f8a" if vision else "6f41f7352"
    if not base.startswith(expected) or new.startswith(expected) or a != b or x.keys() != y.keys():
        raise ValueError("wrong baseline or mismatched device, driver, profile, workload or preset")
    if len(x) != {"vision": 2, "legacy": 3, "256k": 1}[a["profile"]]:
        raise ValueError("missing workloads")
    print(f"{base} -> {new}")
    for case in sorted(x):
        print(case)
        for label, rows in [(base, x[case]), (new, y[case])]:
            if len(rows) < 6:
                raise ValueError("need at least six samples")
            warm = rows[1:] if vision else [r for r in rows if r["index"] % 6]
            stats = [r["timings"] for r in warm]
            print(label, dict(
                samples=len(warm),
                prefill_tps=statistics.median(t["prompt_per_second"] for t in stats),
                decode_tps=statistics.median(t["predicted_per_second"] for t in stats),
                cold_ttft_s=rows[0]["ttft_s"],
                warm_ttft_s=statistics.median(r["ttft_s"] for r in warm),
                warm_latency_s=statistics.median(r["elapsed_s"] for r in warm),
                peak_mib=max(r["peak_mib"] for r in rows),
                drift_mib=rows[-1]["used_mib"] - rows[0]["used_mib"]))


if __name__ == "__main__":
    compare(*sys.argv[1:])
