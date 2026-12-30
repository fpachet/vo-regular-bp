"""Compare singleton policies with the paper's Bach MAXORDER experiment."""

import argparse
import csv
import random
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import vo_regular_bp as bp
from paper.variable_order_regular_bp.scripts.eval_bach_scalability import (
    build_policy_stack_optimized_constraint,
    forbidden_windows,
    load_bach_pitches,
    longest_copied_span,
)


def run(pitches, bundle, windows, k, policy, args):
    def train():
        return bp.OrderStackModel.from_sequences([pitches], max_order=k)

    spec = bp.ConstraintSet(
        positional=bundle.positional_constraints,
        regular_acceptors=(bundle.regular_acceptor,),
    )

    def prepare(model):
        backend = bp.prepare_constrained_order_stack(
            model,
            spec,
            length=32,
            prefix=pitches[:6],
            policy=policy,
        )
        # The independent regular stack evaluates beta lazily.
        backend.result.start_order_masses()
        return backend

    # Give every preparation fresh counts, including the independent stack
    # which otherwise reuses compiled graphs. Keep profiling out of timings.
    prepare(train())
    model = train()
    tracemalloc.start()
    prepare(model)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    training, durations, sampling, copies = [], [], [], []
    orders, interior, distinct = Counter(), Counter(), set()
    for seed in range(args.seed, args.seed + args.repeats):
        del model
        start = time.perf_counter()
        model = train()
        training.append(time.perf_counter() - start)
        start = time.perf_counter()
        backend = prepare(model)
        durations.append(time.perf_counter() - start)
        log_mass = getattr(backend.result, "log_partition_function", None)
        if not backend.result.success_mass:
            break
        start = time.perf_counter()
        draws = backend.sample_many_with_orders(args.samples, rng=random.Random(seed))
        sampling.append(time.perf_counter() - start)
        del backend
        for draw in draws:
            assert bundle.validation_acceptor.accepts(draw.sequence)
            orders.update(draw.orders)
            # MAXORDER is evaluated over the generated suffix. After the
            # first four slots, any order >=4 would copy a forbidden 5-gram.
            interior.update(draw.orders[4:])
            distinct.add(draw.sequence)
            copies.append(longest_copied_span(draw.sequence, windows))

    total = sum(orders.values())
    assert max(interior, default=0) <= 3
    return {
        "K": k,
        "feasible": int(bool(total)),
        "samples": len(copies),
        "distinct": len(distinct),
        "mean_order": sum(i * n for i, n in orders.items()) / total if total else None,
        "max_order_share": orders[k] / total if total else None,
        "interior_mean": sum(i * n for i, n in interior.items()) / sum(interior.values())
        if total
        else None,
        "interior_order3": interior[3] / sum(interior.values()) if total else None,
        "orders": " ".join(f"{i}={orders[i]}" for i in sorted(orders)),
        "mean_copy": statistics.mean(copies) if copies else None,
        "max_copy": max(copies, default=None),
        "log_mass": log_mass,
        "train_ms": statistics.median(training) * 1000,
        "prepare_ms": statistics.median(durations) * 1000,
        "sample_ms": statistics.median(sampling) * 1000 / args.samples if sampling else None,
        "peak_mib": peak / 1024**2,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/shared_backoff/bach.csv"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--escapes",
        type=float,
        nargs="+",
        default=[],
        help="additional fixed-source escape probabilities, e.g. .001 .01 .05",
    )
    args = parser.parse_args()
    if min(args.samples, args.repeats) < 1:
        parser.error("--samples and --repeats must be positive")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pitches = load_bach_pitches()
    bundle, _ = build_policy_stack_optimized_constraint(pitches, set(pitches), 32, 5, 0)
    windows = {length: forbidden_windows(pitches, length) for length in range(1, 33)}
    policies = {
        "paper": bp.LongestFeasiblePolicy(),
        "stack": bp.SingletonAvoidingBackoffPolicy(),
        "fixed": bp.SharedBackoffPolicy("fixed"),
        "longest": bp.SharedBackoffPolicy(
            "local", bp.SingletonAvoidingBackoffPolicy(acceptance_probability=1.0)
        ),
        "local": bp.SharedBackoffPolicy("local"),
    }
    for rate in args.escapes:
        if rate:
            policies[f"fixed_{rate}"] = bp.SharedBackoffPolicy("fixed", escape_probability=rate)
    with args.output.open("w", newline="") as handle:
        writer = None
        for k in range(1, 7):
            for name, policy in policies.items():
                escape = policy.escape_probability if name.startswith("fixed") else None
                row = dict(
                    policy=name, escape=escape, **run(pitches, bundle, windows, k, policy, args)
                )
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                print(k, name, row["samples"], row["mean_order"], flush=True)


if __name__ == "__main__":
    main()
