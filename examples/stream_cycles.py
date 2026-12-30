"""Run with python examples/stream_cycles.py from an installed checkout."""

import random
from time import perf_counter

from vo_regular_bp import (
    LongestFeasiblePolicy,
    OrderStackModel,
    SingletonAvoidingBackoffPolicy,
    analyze_policy_cycles,
    forbidden_substring_acceptor,
    prepare_order_stack_dfa_bp,
    prepare_stream_constraints,
    true_acceptor,
)


def size(graph):
    return f"{len(graph.edges)} states, {sum(map(len, graph.edges.values()))} edges"


def show_policy(plan, prefix, q):
    started = perf_counter()
    report = analyze_policy_cycles(plan, prefix=prefix, start_acceptor_state=q)
    elapsed = perf_counter() - started
    print(f"  Rolling {report.policy.policy_name}, H={plan.length}, {size(report.analysis)}")
    print(f"  Policy exploration including structural comparison took {elapsed * 1000:.3f} ms")
    print(f"  First step {dict(report.first_probabilities)}, start is {report.initial_classification}")
    return report


def show_tail_and_roll():
    training = ["sa", "ax", "xy", "yx", "sb", "bb", "bc", "cb", "sd", "de"]
    model = OrderStackModel.from_sequences(training, max_order=1)
    dfa = true_acceptor()
    prefix = ("s",)
    q = dfa.next_state(dfa.start_state, prefix[0])
    assert q is not None
    started = perf_counter()
    prepared = prepare_stream_constraints(
        model, dfa, prefix=prefix, start_acceptor_state=q, prevent_forced_cycles=True,
    )
    elapsed = perf_counter() - started
    graph = prepared.analysis
    print(f"Structural preparation took {elapsed * 1000:.3f} ms for {size(graph)}")
    print(f"  {len(graph.live)} live, {len(graph.keep)} in Keep, {len(graph.finite_only)} finite-only")
    print(f"  Closed cycles {graph.forced_cycles}, feeders {graph.feeders}")
    for source, label, destination in graph.entrances:
        print(f"  Removed {source} --{label}--> {destination}")

    effective = prepared.acceptor
    q0 = prepared.start_acceptor_state
    assert effective.accepts("de") and effective.accepts("b" * 1000 + "cb")
    print("  The finite path de and 1,000 repetitions of b followed by cb remain legal.")

    for horizon in (2, 3):
        for name, constraint, start in [("Original", dfa, q), ("Protected", effective, q0)]:
            plan = prepare_order_stack_dfa_bp(model, constraint, length=horizon)
            result = plan.for_prefix(prefix, start_acceptor_state=start)
            print(f"{name} order-one mass {dict(result.start_order_masses())[1]:.6g}")
            show_policy(plan, prefix, start)

    # A two-step request can emit de. With H=3 that finite tail is
    # infeasible at the first decision in this particular graph.
    plan = prepared.prepare_plan(length=3)
    history, q = prefix, plan.start_acceptor_state
    rng = random.Random(17)
    emitted = []
    started = perf_counter()
    for _ in range(24):
        result = plan.for_prefix(history, start_acceptor_state=q)
        symbol = result.sample_next(rng=rng)
        q = effective.next_state(q, symbol)
        assert q is not None
        history = (history + (symbol,))[-model.max_order:]
        emitted.append(symbol)
    elapsed = perf_counter() - started
    print(f"24 rolling decisions took {elapsed * 1000:.3f} ms and emitted {''.join(emitted)}")


def show_policy_only_trap():
    model = OrderStackModel.from_sequences(["xyxy", "xz", "yz", "zx", "zy"], max_order=2)
    dfa = true_acceptor()
    longest = prepare_order_stack_dfa_bp(model, dfa, length=6, policy=LongestFeasiblePolicy())
    print("Order selection can hide a structural escape")
    trapped = show_policy(longest, "xy", dfa.start_state)
    assert trapped.initial_state in trapped.structurally_escapable
    alternative = prepare_order_stack_dfa_bp(
        model, dfa, length=6, policy=SingletonAvoidingBackoffPolicy(),
    )
    show_policy(alternative, "xy", dfa.start_state)

    print("Starting earlier from z")
    before = show_policy(longest, "z", dfa.start_state)
    for src, label, dst in before.analysis.entrances:
        suffix = before.witness(src) + (label,)
        print(f"  Reachable trap at {dst} via {''.join(suffix)}")
    print("  A witness proves reachability. It gives no probability of eventually entering.")
    extra = forbidden_substring_acceptor(["zxy", "zyx"])
    q = extra.next_state(extra.start_state, "z")
    assert q is not None
    rebuilt = prepare_order_stack_dfa_bp(model, extra, length=6, policy=longest.policy)
    print("After forbidding zxy and zyx and rebuilding BP")
    after = show_policy(rebuilt, "z", q)
    assert not after.analysis.forced


if __name__ == "__main__":
    show_tail_and_roll()
    show_policy_only_trap()
