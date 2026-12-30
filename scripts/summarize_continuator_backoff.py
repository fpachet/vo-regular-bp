"""Pool accepted and first-draw statistics from compare_continuator_backoff.py."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def summarize(run):
    records = run["seeds"]
    first = Counter(record["first_check"] for record in records)
    failures = Counter()
    for record in records:
        failures.update(record["rejected"])
    accepted = sum("accepted" in record for record in records)
    if run["feasible"]:
        assert accepted + sum(failures.values()) == run["calls"]
    else:
        assert not records and run["calls"] == 1
    assert run["cache_misses"] == 1
    row = {
        "case": run["case"],
        "policy": run["mode"],
        "escape": run["escape"] if run["mode"] == "fixed" else None,
        "prefix_slots": run["offset"],
        "free_per_draw": run["free"],
        "feasible": int(run["feasible"]),
        "log_mass": run.get("log_mass"),
        "seeds": len(records),
        "draws": run["calls"] if records else 0,
        "accepted": accepted,
        "first_pass": first["ok"],
        "first_overlap": first["overlap"],
        "first_silence": first["silence"],
        "rejected_overlap": failures["overlap"],
        "rejected_silence": failures["silence"],
        "rejected_other": sum(failures.values()) - failures["overlap"] - failures["silence"],
    }
    for key in (
        "train_s",
        "prepare_s",
        "first_call_s",
        "timing_draws",
        "warm_median_ms",
        "warm_mean_ms",
        "peak_process_mib",
    ):
        row[key] = run[key]
    for tag in ("raw", "accepted"):
        draws = [record[tag] for record in records if tag in record]
        orders = Counter()
        for draw in draws:
            orders.update(draw["orders"])
        assert sum(orders.values()) == run["free"] * len(draws)
        for k in range(1, 5):
            row[f"{tag}_order{k}"] = orders[str(k)] if draws else None
        for key in ("attacks", "attacks4", "empty_bars", "escapes", "free_escapes"):
            row[f"{tag}_{key}"] = sum(draw[key] for draw in draws) if draws else None
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [summarize(json.loads(path.read_text())) for path in args.inputs]
    rows.sort(key=lambda r: (r["prefix_slots"], r["case"], r["policy"], r["escape"]))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
