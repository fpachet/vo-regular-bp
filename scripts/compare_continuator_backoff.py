"""Aggregate-only comparison in the private, staged 32-bar Continuator experiment.

Run from the isolated experiment directory containing the archived pair module,
ctor, old/000.json, charts.bin, and the library version under test. Import the
private experiment only at runtime. Never write notes, melodies or model data.
"""

import argparse
import json
import resource
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch


def blocked_slots(counts, fixed, seq, start, max_order, offset):
    """Direct support check inside fixed runs, independent of BP tables.

    Once the preceding max_order slots are known, no earlier history can
    change the support. A learned multi-successor row ends a fixed scan.
    """
    failed = []
    for i in sorted(fixed):
        if i < offset or any(j not in fixed for j in range(max(0, i - max_order), i)):
            continue
        h = (start,) + seq[:i]
        declined = set()
        possible = set()
        for k in range(min(max_order, len(h)), 0, -1):
            options = set(counts.get(h[-k:], ()))
            if k > 1:
                options -= declined
            possible.update(options)
            if len(options) > 1 or k == 1:
                break
            if options:
                declined = options
        if seq[i] not in possible:
            failed.append(
                {
                    "index": i,
                    "stop_order": k,
                    "choices": len(options),
                    "exists_at_one": seq[i] in counts.get(h[-1:], ()),
                }
            )
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stack", "longest", "local", "fixed", "forward"))
    parser.add_argument("case", choices=("baseline", "search"))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--escape", type=float, default=0.0)
    parser.add_argument("--timing-draws", type=int, default=0)
    parser.add_argument("--opening-prefix", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.escape and args.mode != "fixed":
        parser.error("--escape requires fixed mode")
    if args.seeds < 1 or args.timing_draws < 0:
        parser.error("provide at least one seed and a nonnegative timing draw count")
    import ctor.sequence_model as adapter
    from material32 import intervals, windows
    from pair import (
        ANY,
        T,
        bp,
        check,
        domain,
        encode,
        fix,
        grid,
        prepare,
        recover,
        safe,
    )

    data = json.loads(Path("old/000.json").read_text())
    source = data[args.case]
    model, _, _, blocked = prepare()
    if args.mode == "forward":
        # Optional control run with the previous experimental dependency.
        from vo_regular_bp.local_bp import LocalBackoff

        model.policy = LocalBackoff()
    elif args.mode == "longest":
        model.policy = bp.SharedBackoffPolicy(
            "local", bp.SingletonAvoidingBackoffPolicy(acceptance_probability=1.0)
        )
    elif args.mode == "fixed":
        model.policy = bp.SharedBackoffPolicy("fixed", escape_probability=args.escape)
    elif args.mode == "stack":
        # Pin the original control regardless of the installed adapter default.
        model.policy = bp.SingletonAvoidingBackoffPolicy()
    else:
        model.policy = bp.SharedBackoffPolicy(args.mode)
    # Repeat training on the same encoded material in a fresh adapter. Include
    # lazy count construction, exclude extraction and the overlap index.
    fresh = type(model)(kmax=model.kmax, policy=model.policy)
    start = time.perf_counter()
    fresh.learn_sequences(model._sequences)
    training_counts = fresh.order_model.counts
    train_s = time.perf_counter() - start
    assert training_counts == model.order_model.counts
    del fresh, training_counts
    prepare_times = []
    prepare_plan = adapter.prepare_constrained_order_stack_plan

    def time_plan(*a, **kw):
        start = time.perf_counter()
        plan = prepare_plan(*a, **kw)
        prepare_times.append(time.perf_counter() - start)
        return plan

    masks = [ANY] * T
    fixed = {0, 1, 31}
    relations = []
    reserved = []
    if args.case == "search":
        for transform in data["plan"]:
            fixed.update(k - 1 for k in transform["target"])
            relations.append(
                (transform["rule"] - 1, transform["source"][0], transform["target"][0])
            )
        # Original inversion release occupies two sixteenths of bar 27.
        reserved = [416, 417]
        for j in reserved:
            masks[j] = frozenset({0})
    for i in fixed:
        fix(masks, i, source["bars"][i])
    free = [j for j in range(T) if j // 16 not in fixed and j not in reserved]
    assert len(free) == (464 if args.case == "baseline" else 398)
    pos = domain(masks)
    pos[T] = frozenset({model.end_symbol})
    offset = 32 if args.opening_prefix else 0
    original = encode(grid(source["bars"], 16))
    prefix = (model.start_symbol,) + original[:offset]
    spec = bp.ConstraintSet(positional={j - offset: mask for j, mask in pos.items() if j >= offset})
    counts = model.order_model.counts

    def metrics(seq, bars):
        trace = dict(enumerate(model.last_trace, offset))
        history = list(prefix)
        assert len(seq) == len(trace) + offset == T + 1
        for j, step in trace.items():
            assert step.symbol == seq[j] and seq[j] in pos[j]
            assert step.context == tuple(history[-step.order :])
            assert counts[step.context][step.symbol] > 0
            assert step.order in step.candidate_orders
            history.append(step.symbol)
        assert encode(grid(bars, 16)) == tuple(seq[:-1])
        for i in fixed:
            assert [list(note) for note in bars[i]] == source["bars"][i]
        attacks = [i for i in free if seq[i] > 1]
        delta = intervals(bars)
        return {
            "orders": dict(Counter(trace[i].order for i in free)),
            "available4": sum(4 in trace[i].candidate_orders for i in free),
            "skipped4": sum(4 in trace[i].skipped_orders for i in free),
            "free_escapes": sum(len(getattr(trace[i], "escaped_orders", ())) for i in free),
            "escapes": sum(len(getattr(s, "escaped_orders", ())) for s in trace.values()),
            "attacks": len(attacks),
            "attacks4": sum(trace[i].order == 4 for i in attacks),
            "empty_bars": sum(not b for b in bars),
            "overlap7": sum(w in blocked[0] for w in windows(delta, 7)),
            "overlap9": sum(w in blocked[1] for w in windows([p for _, p in delta], 9)),
        }

    rows = []
    result = {
        "mode": args.mode,
        "case": args.case,
        "free": len(free),
        "seeds": rows,
        "offset": offset,
        "trained_contexts": len(counts),
        "feasible": True,
        "train_s": train_s,
        "escape": args.escape,
    }
    if args.mode == "fixed" and not args.escape:
        result["blocked"] = blocked_slots(
            counts,
            set(range(T)).difference(free),
            original,
            model.start_symbol,
            4,
            offset,
        )
    times = []
    for seed in range(source["seed"], source["seed"] + args.seeds):
        model.rng.seed(seed)
        record = {"seed": seed, "rejected": Counter()}
        for attempt in range(128):
            with patch.object(adapter, "prepare_constrained_order_stack_plan", time_plan):
                t = time.perf_counter()
                seq = model.sample_sequence(T + 1 - offset, prefix=prefix, constraints=spec)
                times.append(time.perf_counter() - t)
            if seq is None:
                assert not rows and attempt == 0
                result["feasible"] = False
                plan = next(iter(model._cache.values()))[0].plan
                assert not plan.for_prefix(prefix).success_mass
                if hasattr(plan, "log_betas"):
                    # Latest position with no positive mass from any context.
                    result["last_dead_index"] = max(
                        (j for j, row in enumerate(plan.log_betas) if max(row) == -float("inf")),
                        default=None,
                    )
                break
            seq = original[:offset] + tuple(seq)
            bars = recover(seq[:-1])
            stats = metrics(seq, bars)
            reason = safe(bars, blocked)
            if reason == "ok" and relations:
                reason = check(bars, relations)
            if attempt == 0:
                record["raw"] = stats
                record["first_check"] = reason
            if reason == "ok":
                record["accepted"] = stats
                break
            record["rejected"][reason] += 1
        if not result["feasible"]:
            break
        rows.append(record)
    assert len(prepare_times) == 1
    warm = []
    if rows and args.timing_draws:
        model.rng.seed(0)
        for _ in range(args.timing_draws):
            t = time.perf_counter()
            draw = model.sample_sequence(T + 1 - offset, prefix=prefix, constraints=spec)
            warm.append(time.perf_counter() - t)
            assert draw and all(x in spec.positional[i] for i, x in enumerate(draw))
        assert model.cache_misses == 1
    result.update(
        prepare_s=prepare_times[0],
        timing_draws=len(warm),
        warm_median_ms=statistics.median(warm) * 1000 if warm else None,
        warm_mean_ms=statistics.mean(warm) * 1000 if warm else None,
        first_call_s=times[0],
        subsequent_calls_s=sum(times[1:]),
        calls=len(times),
        cache_misses=model.cache_misses,
        cache_hits=model.cache_hits,
        peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
    )
    if rows:
        result["log_mass"] = getattr(model._last_backend.result, "log_partition_function", None)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        args.mode,
        args.case,
        "seeds",
        len(rows),
        "calls",
        len(times),
        "cold",
        round(times[0], 3),
        "cache misses",
        model.cache_misses,
        flush=True,
    )


if __name__ == "__main__":
    main()
