"""Structural support, exact entrance cuts and regular BP integration."""

from collections import Counter, defaultdict
from fractions import Fraction
import random

import pytest

import vo_regular_bp as bp

TRAINING = ["sa", "ax", "xy", "yx", "sb", "bb", "bc", "cb", "sd", "de"]
DIRECT = ["sa", "ababc", "cd", "sd", "dd", "de", "ed"]
INDIRECT = ["sa", "babcx", "xd", "sd", "dd", "de", "ed"]


def vertex(label):
    return ((label,), 0)


def advance(dfa, symbols, start=None):
    state = dfa.start_state if start is None else start
    for symbol in symbols:
        state = dfa.next_state(state, symbol)
        assert state is not None
    return state


def prepare(model, dfa, prefix="s", protect=True):
    return bp.prepare_stream_constraints(
        model, dfa, prefix=prefix, start_acceptor_state=advance(dfa, prefix),
        prevent_forced_cycles=protect,
    )


def test_trap_entrance_and_retained_tail():
    model = bp.OrderStackModel.from_sequences(TRAINING + ["zz", "xy"], max_order=1)
    dfa = bp.true_acceptor()
    prepared = prepare(model, dfa)
    report = prepared.analysis
    assert len(report.edges) == 8 and len(report.live) == 6
    assert vertex("z") not in report.edges
    assert report.forced_cycles == (frozenset(map(vertex, "xy")),)
    assert report.feeders == {vertex("a")}
    assert report.keep == set(map(vertex, "sbc"))
    assert report.finite_only == set(map(vertex, "de"))
    assert report.entrances == {(vertex("s"), "a", vertex("a"))}
    assert prepared.initial_classification == "keep"
    assert not prepared.acceptor.accepts("a")
    assert prepared.acceptor.accepts("de")
    assert prepared.acceptor.accepts("b" * 10_000 + "cb")
    again = bp.prepare_stream_constraints(
        model, prepared.acceptor, prefix="s", prevent_forced_cycles=True,
    )
    assert again.acceptor is prepared.acceptor
    assert not again.analysis.forced
    assert len(again.analysis.finite_only) == 2


def reference_paths(training, horizon, removed):
    """Enumerate original count probabilities before conditioning on legality."""
    counts = defaultdict(Counter)
    for row in training:
        for a, b in zip(row, row[1:]):
            counts[a][b] += 1
    paths = {(): Fraction(1)}
    for _ in range(horizon):
        extended = {}
        for path, mass in paths.items():
            src = path[-1] if path else "s"
            row = counts[src]
            for label, count in row.items():
                if (src, label) not in removed:
                    extended[path + (label,)] = mass * Fraction(count, sum(row.values()))
        paths = extended
    return paths


def bp_paths(result):
    pending = [((), result.start_acceptor_state, 1.0)]
    paths = {}
    while pending:
        path, q, probability = pending.pop()
        if len(path) == result.length:
            paths[path] = probability
            continue
        row, = result._candidate_sets(len(path), result.prefix + path, q)
        assert row.order == 1
        for edge, weight in zip(row.edges, row.weights):
            dst = result.acceptor.next_state(q, edge.symbol)
            assert dst is not None
            pending.append((path + (edge.symbol,), dst, probability * weight / sum(row.weights)))
    return paths


@pytest.mark.parametrize("horizon, original, protected", [
    (1, 1, 2/3), (2, 1, 2/3), (3, 2/3, 1/3), (7, 2/3, 1/3),
])
@pytest.mark.parametrize("extra", [[], ["sa", "sd", "sd", "bc"]])
def test_backward_masses_and_exhaustive_weighted_paths(horizon, original, protected, extra):
    training = TRAINING + extra
    model = bp.OrderStackModel.from_sequences(training, max_order=1)
    dfa = bp.true_acceptor()
    for protect in (False, True):
        prepared = prepare(model, dfa, protect=protect)
        plan = bp.prepare_order_stack_dfa_bp(model, prepared.acceptor, length=horizon)
        result = plan.for_prefix("s", start_acceptor_state=prepared.start_acceptor_state)
        masses = reference_paths(training, horizon, {("s", "a")} if protect else set())
        total = sum(masses.values())
        mass = dict(result.start_order_masses())[1]
        assert mass == pytest.approx(float(total))
        paths = bp_paths(result)
        assert paths == pytest.approx({path: float(w / total) for path, w in masses.items()})
        if not extra:
            assert mass == pytest.approx(protected if protect else original)
            if protect and horizon == 2:
                assert sum(p for path, p in paths.items() if path[0] == "b") == pytest.approx(0.5)
                assert paths[("d", "e")] == pytest.approx(0.5)
                keep_only = reference_paths(training, 2, {("s", "a"), ("s", "d")})
                assert sum(keep_only.values()) == Fraction(1, 3)
            if protect and horizon >= 3:
                assert {path[0] for path in paths} == {"b"}
        for seed in range(10):
            sequence, orders = result.sample_with_orders(rng=seed)
            traced, trace = result.sample_with_trace(rng=seed)
            assert sequence == traced == tuple(step.symbol for step in trace)
            assert sequence in paths
            assert orders == (1,) * horizon == tuple(step.order for step in trace)
            assert [step.context for step in trace] == [(s,) for s in ("s",) + sequence[:-1]]


@pytest.mark.parametrize("minimize", [False, True])
def test_later_cut_changes_an_earlier_decision_via_beta(minimize):
    model = bp.OrderStackModel.from_sequences(
        ["su", "sv", "ua", "ub", "vb", "ax", "xx", "bb", "bc", "cb"], max_order=1,
    )
    dfa = bp.forbidden_substring_acceptor(["bbb"])
    protected = prepare(model, dfa)
    assert protected.acceptor.accepts("ubbcb")
    assert not protected.acceptor.accepts("ubbb")
    for constraint, horizon, mass, probabilities in [
        (dfa, 2, 1, {"u": 1/2, "v": 1/2}),
        (protected.acceptor, 1, 1, {"u": 1/2, "v": 1/2}),
        # Both first labels survive. Only half the mass after u survives.
        (protected.acceptor, 2, 3/4, {"u": 1/3, "v": 2/3}),
    ]:
        plan = bp.prepare_order_stack_dfa_bp(
            model, constraint, length=horizon, minimize_source_graphs=minimize,
        )
        report = bp.analyze_policy_cycles(plan, prefix="s")
        assert report.first_probabilities == pytest.approx(probabilities)
        assert dict(plan.for_prefix("s").start_order_masses())[1] == pytest.approx(mass)


def test_new_exit_reanalysis_and_interleaved_plan_bindings():
    model = bp.OrderStackModel.from_sequences(TRAINING, max_order=1)
    dfa = bp.true_acceptor()
    old = prepare(model, dfa)
    plain = bp.prepare_order_stack_dfa_bp(model, dfa, length=3)
    plan = bp.prepare_order_stack_dfa_bp(model, old.acceptor, length=3)
    assert plan.backwards[1] is not plain.backwards[1]
    result = plan.for_prefix("s")
    samples = [result.sample_with_trace(rng=i) for i in range(8)]
    updated = model.with_sequences(["yb"])
    new = prepare(updated, dfa)
    assert new.acceptor is dfa and new.start_acceptor_state == 0
    assert not new.analysis.forced
    assert vertex("x") in new.analysis.keep
    assert set(plain.for_prefix("s").sample(rng=i)[0] for i in range(20)) == {"a", "b"}
    for suffix in ["b", "bbc", "bcbb"]:
        q = advance(old.acceptor, suffix)
        bound = plan.for_prefix("s" + suffix, start_acceptor_state=q)
        assert bound.backwards is result.backwards
        assert set(bound.sample(rng=3)) <= {"b", "c"}
    assert samples == [plan.for_prefix("s").sample_with_trace(rng=i) for i in range(8)]
    assert dict(result.start_order_masses())[1] == pytest.approx(1/3)
    assert prepare(model, dfa).analysis.forced == old.analysis.forced
    with pytest.raises(ValueError, match="model snapshot"):
        bp.prepare_order_stack_dfa_bp(updated, old.acceptor, length=3).for_prefix("s")
    with pytest.raises(ValueError, match="incompatible"):
        plan.for_prefix("b")
    with pytest.raises(ValueError, match="incompatible"):
        plan.for_prefix("s", start_acceptor_state=prepare(model, dfa).start_acceptor_state)
    with pytest.raises(ValueError, match="incompatible"):
        plan.for_prefix("s", start_acceptor_state=dfa.start_state)


@pytest.mark.parametrize("training, counts", [(DIRECT, (8, 8, 6)), (INDIRECT, (10, 9, 7))])
@pytest.mark.parametrize("order", [1, 4])
@pytest.mark.parametrize("tuples", [False, True])
def test_maxorder_direct_and_finite_exit_dense_sparse_parity(training, counts, order, tuples):
    def token(s):
        return (0, s) if tuples else s

    def encode(word):
        return tuple(map(token, word))

    memory = [encode(word) for word in training]
    model = bp.OrderStackModel.from_sequences(memory, max_order=order)
    prefix = encode("s")
    assert not prepare(model, bp.true_acceptor(), prefix).analysis.forced
    patterns = [row[i:i+5] for row in memory for i in range(len(row)-4)]
    sparse = bp.max_order_acceptor(memory, max_order=4)
    dense = bp.dense_forbidden_substring_acceptor(patterns, alphabet=map(token, sorted(set("".join(training)))))
    signatures = []
    for dfa in (sparse, dense):
        prepared = prepare(model, dfa, prefix)
        r = prepared.analysis
        assert (len(r.edges), len(r.live), len(r.keep)) == counts
        assert [len(cycle) for cycle in r.forced_cycles] == [2]
        assert not r.feeders
        src, label, dst = next(iter(r.entrances))
        assert len(r.entrances) == 1
        assert (src[0], label, dst[0]) == (encode("b"), token("a"), encode("a"))
        assert prepared.acceptor.accepts(encode("abc" + ("x" if training == INDIRECT else "") + "dd"))
        assert not prepared.acceptor.accepts(encode("aba"))
        assert not prepared.acceptor.accepts(patterns[0])
        late = (encode("b"), advance(dfa, encode("sabab")))
        assert late in r.forced and src in r.keep and late != src
        assert token("c") in r.edges[src]
        if training == DIRECT:
            assert token("c") not in r.edges[late]
        else:
            assert len(r.edges[late]) == 2  # degree alone would suggest an escape
            dead = r.edges[late][token("c")]
            assert dead in r.finite_only and not r.edges[dead]
            assert dfa.next_state(dead[1], token("x")) is None

        def canonical(v):
            context, state = v
            return context, dense.prefixes[state] if dfa is dense else state

        signatures.append({
            canonical(v): (r.classification(v), {s: canonical(w) for s, w in row.items()})
            for v, row in r.edges.items()
        })
        result = bp.prepare_order_stack_dfa_bp(model, prepared.acceptor, length=10).for_prefix(prefix)
        for seed in range(10):
            path = result.sample(rng=seed)
            assert dfa.accepts(prefix + path)
            assert not path[:3] == encode("aba")
    assert signatures[0] == signatures[1]


@pytest.mark.parametrize("start, reason", [("a", "forced"), ("x", "forced"),
                                            ("d", "finite_only"), ("e", "finite_only")])
def test_prevention_infeasible_without_changing_finite_sampling(start, reason):
    model = bp.OrderStackModel.from_sequences(TRAINING, max_order=1)
    dfa = bp.true_acceptor()
    diagnosis = prepare(model, dfa, start, protect=False)
    assert diagnosis.initial_classification == reason
    assert diagnosis.acceptor is dfa
    with pytest.raises(bp.StreamInfeasibleError) as error:
        prepare(model, dfa, start)
    assert error.value.reason == reason
    length = int(start != "e")
    assert len(bp.run_order_stack_dfa_bp(model, dfa, length=length, prefix=start).sample()) == length


@pytest.mark.parametrize("protect", [False, True])
@pytest.mark.parametrize("policy", [bp.LongestFeasiblePolicy(), bp.SingletonAvoidingBackoffPolicy()])
def test_noop_preserves_identity_seeded_results_traces_and_rng(protect, policy):
    training = TRAINING + (["yb"] if protect else [])
    model = bp.OrderStackModel.from_sequences(training, max_order=3)
    dfa = bp.forbidden_substring_acceptor(["szz"])
    q = advance(dfa, "s")
    prepared = bp.prepare_stream_constraints(
        model, dfa, prefix="s", start_acceptor_state=q, prevent_forced_cycles=protect,
    )
    assert prepared.acceptor is dfa and prepared.start_acceptor_state is q
    assert prepared.analysis.finite_only
    assert bool(prepared.analysis.forced) != protect
    a = bp.prepare_order_stack_dfa_bp(model, dfa, length=2, policy=policy).for_prefix(
        "s", start_acceptor_state=q,
    )
    b = bp.prepare_order_stack_dfa_bp(model, prepared.acceptor, length=2, policy=policy).for_prefix(
        "s", start_acceptor_state=prepared.start_acceptor_state,
    )
    assert a.start_order_masses() == b.start_order_masses()
    left, right = random.Random(123), random.Random(123)
    for _ in range(25):
        assert a.sample(rng=left) == b.sample(rng=right)
        assert a.sample_with_orders(rng=left) == b.sample_with_orders(rng=right)
        assert a.sample_with_trace(rng=left) == b.sample_with_trace(rng=right)
        assert left.getstate() == right.getstate()


def test_explicit_primer_binding_and_rolling_at_order_one():
    model = bp.OrderStackModel.from_sequences(TRAINING + ["yb"], max_order=1)
    dfa = bp.forbidden_substring_acceptor(["sa", "rsb", "cbb"])
    for prefix, expected in [("s", {"b", "d"}), ("rs", {"d"})]:
        prepared = prepare(model, dfa, prefix, protect=False)
        assert prepared.start_acceptor_state == tuple(prefix)
        row = prepared.analysis.edges[prepared.initial_state]
        assert set(row) == expected
        fresh = bp.prepare_stream_constraints(model, dfa, prefix=prefix)
        assert set(fresh.analysis.edges[fresh.initial_state]) == {"a", "b", "d"}
        plan = bp.prepare_order_stack_dfa_bp(model, dfa, length=1)
        assert set(bp.analyze_policy_cycles(plan, prefix=prefix).first_probabilities) == {"a", "b", "d"}
        after = bp.analyze_policy_cycles(plan, prefix=prefix, start_acceptor_state=prepared.start_acceptor_state)
        assert set(after.first_probabilities) == expected
    plan = bp.prepare_order_stack_dfa_bp(model, dfa, length=3)
    q = advance(dfa, "s")
    rng = random.Random(3)
    path = ("s",)
    for _ in range(30):
        result = plan.for_prefix(path[-1:], start_acceptor_state=q)
        symbol = result.sample_next(rng=rng)
        q = advance(dfa, (symbol,), start=q)
        path += (symbol,)
        assert q == advance(dfa, path)
    assert path[1] == "b" and dfa.accepts(path)


def test_markers_zero_counts_and_terminal_generation():
    model = bp.OrderStackModel.from_sequences(
        ["ab", "ab", "a^"], max_order=2, start_symbol="^", end_symbol="$",
    )
    dfa = bp.true_acceptor()
    r = prepare(model, dfa, "^", protect=False).analysis
    assert set(r.edges) == r.finite_only == set(map(vertex, "^ab"))
    assert r.edges[vertex("a")] == {"b": vertex("b")}
    assert not r.edges[vertex("b")]
    result = bp.run_order_stack_dfa_bp(model, dfa, length=1, prefix="a")
    assert dict(result.start_order_masses())[1] == pytest.approx(2/3)
    until = bp.prepare_until_end_order_stack(model, prefix="a", end_symbol="$", max_length=3)
    assert until.sample(rng=4) == ("b", "$")
    zero = bp.OrderStackModel({("a",): Counter(a=1, b=0)}, max_order=1)
    assert prepare(zero, dfa, "a", protect=False).analysis.forced == {vertex("a")}


def test_disabled_and_structural_paths_do_not_trigger_other_analyses(monkeypatch):
    import vo_regular_bp.policy_cycles as policy
    import vo_regular_bp.stream_constraints as structural

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected analysis")

    model = bp.OrderStackModel.from_sequences(TRAINING, max_order=1)
    dfa = bp.true_acceptor()
    monkeypatch.setattr(policy, "analyze_stream_support", unexpected)
    protected = prepare(model, dfa)
    monkeypatch.setattr(structural, "analyze_stream_support", unexpected)
    for constraint in [dfa, protected.acceptor]:
        bp.prepare_order_stack_dfa_bp(model, constraint, length=3).for_prefix("s").sample(rng=4)
    result = bp.run_order_stack_bp(model, length=2, prefix="s", constraints={0: {"d"}})
    assert result.sample() == tuple("de")


def test_custom_table_domain_and_reachable_prefix_closure():
    model = bp.OrderStackModel.from_sequences(["ab", "aa", "ba"], max_order=1)
    table = {0: {"a": 0, "b": 1}, 1: {"a": 0}, 2: {}}
    dfa = bp.DFA(start_state=0, transitions=table, accept_states={0, 1})
    valid = bp.prepare_stream_constraints(model, dfa, prefix="a")
    assert len(valid.analysis.keep) == 2  # nonaccepting 2 is unreachable
    for bad, message in [
        (bp.DFA(start_state=0, transitions=table, accept_states={0}), "prefix-closed"),
        (bp.DFA(start_state=0, transitions=table, accept_states={0, 1}, states={0}), "finite state"),
    ]:
        with pytest.raises(ValueError, match=message):
            bp.prepare_stream_constraints(model, bad, prefix="a")
        plan = bp.prepare_order_stack_dfa_bp(model, bad, length=1)
        with pytest.raises(ValueError, match=message):
            bp.analyze_policy_cycles(plan, prefix="a")


def test_custom_callbacks_are_rejected_without_invoking_them():
    def transition(q, symbol):
        pytest.fail("unbounded or mutable transition callback was invoked")

    for domain in (None, {0}):
        dfa = bp.DFA(start_state=0, states=domain, transition_func=transition, accept_states={0})
        model = bp.OrderStackModel.from_sequences(["aa"], max_order=1)
        with pytest.raises(ValueError, match="finite"):
            bp.prepare_stream_constraints(model, dfa, prefix="a")


@pytest.mark.parametrize("weight", [
    {"transition_weights": {0: {"a": 0.0}}},
    {"transition_weight_func": lambda q, label: 0.0 if label == "a" else 1.0},
])
def test_custom_weights_unsupported_but_zero_remains_a_ban_in_finite_bp(weight):
    model = bp.OrderStackModel.from_sequences(["sa", "sb"], max_order=1)
    dfa = bp.DFA(start_state=0, accept_states={0}, transitions={0: {"a": 0, "b": 0}}, **weight)
    plan = bp.prepare_order_stack_dfa_bp(model, dfa, length=1)
    with pytest.raises(ValueError, match="weights"):
        bp.prepare_stream_constraints(model, dfa, prefix="s")
    with pytest.raises(ValueError, match="weights"):
        bp.analyze_policy_cycles(plan, prefix="s")
    assert plan.for_prefix("s").sample() == ("b",)
    assert dict(plan.for_prefix("s").start_order_masses())[1] == pytest.approx(0.5)


def test_reject_unsupported_sources_and_bindings():
    dfa = bp.true_acceptor()
    model = bp.OrderStackModel.from_sequences(TRAINING, max_order=1)
    for prefix in ("", "unknown"):
        with pytest.raises(ValueError, match="prefix"):
            bp.prepare_stream_constraints(model, dfa, prefix=prefix)
    for state in (None, -1):
        with pytest.raises(ValueError, match="invalid DFA"):
            bp.prepare_stream_constraints(model, dfa, prefix="s", start_acceptor_state=state)
    with pytest.raises(ValueError, match="incomplete"):
        bp.prepare_stream_constraints(model, dfa, prefix="s", max_states=5)
    with pytest.raises(TypeError, match="count-based"):
        bp.prepare_stream_constraints(object(), dfa, prefix="s")
    with pytest.raises(ValueError, match="order-one support"):
        bp.prepare_stream_constraints(
            bp.OrderStackModel({("s",): Counter(a=1), ("x", "s"): Counter(b=1)}, max_order=2),
            dfa, prefix="xs",
        )
    with pytest.raises(ValueError, match="nonnegative"):
        bp.prepare_stream_constraints(
            bp.OrderStackModel({("s",): Counter(a=-1)}, max_order=1), dfa, prefix="s",
        )
