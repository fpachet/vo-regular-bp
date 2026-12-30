"""Rolling BP, order selection and the limits of structural prevention."""

from collections import Counter
from itertools import product
import random

import pytest

import vo_regular_bp as bp
from vo_regular_bp.order_stack_bp import FixedOrderContextGraph, OrderCandidateSet, StackEdge
from vo_regular_bp.policy_cycles import _decision_probabilities

CHOICE = ["xyxy", "xz", "yz", "zx", "zy"]
FORK = ["axuuuuuu", "axvvvvvv", "xb", "bb", "bc", "cb"]
LONGEST = bp.LongestFeasiblePolicy()
DEFAULT = bp.SingletonAvoidingBackoffPolicy()


def state(word, q=0):
    return (tuple(word), q)


def make_plan(training=CHOICE, policy=DEFAULT, horizon=6):
    model = bp.OrderStackModel.from_sequences(training, max_order=2)
    return bp.prepare_order_stack_dfa_bp(model, bp.true_acceptor(), length=horizon, policy=policy)


def test_longest_can_hide_all_escapes_while_default_retains_choice():
    plan = make_plan(policy=LONGEST)
    prepared = bp.prepare_stream_constraints(
        plan.model, plan.acceptor, prefix="xy", prevent_forced_cycles=True,
    )
    assert prepared.acceptor is plan.acceptor
    assert not prepared.analysis.forced
    longest = bp.analyze_policy_cycles(plan, prefix="xy")
    assert longest.policy is plan.policy and longest.horizon == 6
    assert longest.initial_classification == "forced"
    assert longest.analysis.edges == {
        state("xy"): {"x": state("yx")}, state("yx"): {"y": state("xy")},
    }
    assert longest.structurally_escapable == longest.analysis.forced == {state("xy"), state("yx")}
    assert longest.analysis.forced_cycles == (longest.analysis.forced,)
    assert longest.witness(state("yx")) == ("x",)
    assert longest.witness(state("xy")) == ()

    default = bp.analyze_policy_cycles(make_plan(), prefix="xy")
    assert not default.analysis.forced
    assert default.first_probabilities == pytest.approx({"x": 2/3, "z": 1/3})
    assert default.initial_classification == "keep"
    assert not default.structurally_escapable


@pytest.mark.parametrize("dense", [False, True])
def test_prevent_policy_only_trap_from_earlier_binding_with_additional_dfa(dense):
    original = make_plan(policy=LONGEST)
    report = bp.analyze_policy_cycles(original, prefix="z")
    assert report.initial_state == state("z")
    assert report.initial_classification == "keep"
    assert len(report.analysis.edges) == 7
    assert report.analysis.entrances == {
        (state("zx"), "y", state("xy")), (state("zy"), "x", state("yx")),
    }
    assert report.witness(state("xy")) == tuple("xy")
    assert report.witness(state("yx")) == tuple("yx")
    assert report.analysis.edges[state("zx")] != report.analysis.edges[state("yx")]
    for target in report.analysis.edges:
        current = report.initial_state
        for symbol in report.witness(target):
            current = report.analysis.edges[current][symbol]
        assert current == target

    factory = bp.dense_forbidden_substring_acceptor if dense else bp.forbidden_substring_acceptor
    dfa = factory(["zxy", "zyx"], alphabet="xyz") if dense else factory(["zxy", "zyx"])
    q = dfa.next_state(dfa.start_state, "z")
    assert q is not None
    rebuilt = bp.prepare_order_stack_dfa_bp(
        original.model, dfa, length=6, policy=LONGEST, start_acceptor_state=q,
    )
    after = bp.analyze_policy_cycles(rebuilt, prefix="z")
    assert after.initial_state == state("z", q)
    assert len(after.analysis.edges) == 5
    assert not after.analysis.forced and not after.analysis.finite_only
    assert set(after.first_probabilities) == {"x", "y"}
    for seed in range(10):
        emitted = rebuilt.for_prefix("z").sample(rng=seed)
        assert dfa.accepts(("z",) + emitted)
    # A reset on the suffix would make the two entrances available again.
    reset = bp.analyze_policy_cycles(rebuilt, prefix="z", start_acceptor_state=dfa.start_state)
    assert reset.analysis.forced
    assert bp.analyze_policy_cycles(original, prefix="xy").initial_classification == "forced"


@pytest.mark.parametrize("horizon", [1, 6])
def test_hidden_safe_choice_creates_feeder_and_rebuilding_exposes_order_one(horizon):
    plan = make_plan(FORK, horizon=horizon)
    before = bp.analyze_policy_cycles(plan, prefix="ax")
    assert before.first_probabilities == {"u": 0.5, "v": 0.5}
    assert before.initial_state in before.analysis.feeders
    assert before.initial_classification == "forced"
    assert before.structurally_escapable == {state("ax")}
    assert state("x") in before.structural.keep
    assert set(before.structural.edges[state("x")]) == {"u", "v", "b"}
    for graph, order in [(before.structural, 1), (before.analysis, 2)]:
        assert set(graph.forced_cycles) == {frozenset({state(s * order)}) for s in "uv"}
    protected = bp.prepare_stream_constraints(
        plan.model, plan.acceptor, prefix="ax", prevent_forced_cycles=True,
    )
    fresh = bp.prepare_order_stack_dfa_bp(plan.model, protected.acceptor, length=horizon, policy=DEFAULT)
    after = bp.analyze_policy_cycles(
        fresh, prefix="ax", start_acceptor_state=protected.start_acceptor_state,
    )
    assert after.first_probabilities == {"b": 1.0}
    assert after.analysis.keep == after.analysis.edges.keys()
    assert after.analysis.branching_components
    assert not after.structural.forced
    result = fresh.for_prefix("ax")
    assert dict(result.start_order_masses())[2] == 0
    assert result.sample_with_trace(rng=3)[1][0].order == 1
    assert plan.for_prefix("ax").sample_with_trace(rng=3)[1][0].order == 2


def test_finite_exit_makes_default_trap_horizon_dependent():
    model = bp.OrderStackModel.from_sequences(CHOICE + ["xyd", "yxd"], max_order=2)
    dfa = bp.true_acceptor()
    for horizon in (1, 2, 6, 1):
        plan = bp.prepare_order_stack_dfa_bp(model, dfa, length=horizon, policy=DEFAULT)
        report = bp.analyze_policy_cycles(plan, prefix="xy")
        assert not report.structural.forced
        assert report.horizon == horizon
        if horizon == 1:
            assert report.first_probabilities == {"x": 0.5, "d": 0.5}
            assert report.analysis.finite_only == {state("xd"), state("yd")}
            assert report.analysis.forced_cycles == (frozenset({state("xy"), state("yx")}),)
            assert report.structurally_escapable == report.analysis.forced
        else:
            assert set(report.first_probabilities) == {"x", "z"}
            assert not report.analysis.forced and not report.analysis.finite_only


class ExtremalDraws:
    def __init__(self, declines, last):
        self.draws = iter([0.999] * declines + [0.999 if last else 0.0])

    def random(self):
        return next(self.draws)


def candidate(order, labels, weights=None):
    weights = tuple(weights) if weights is not None else (1.0,) * len(labels)
    graph = FixedOrderContextGraph(order)
    edges = tuple(StackEdge(0, 0, label, weight, order) for label, weight in zip(labels, weights))
    return OrderCandidateSet(order, graph, 0, edges, weights)


def test_exhaustive_singleton_choice_proposition_45056_stacks():
    subsets = [tuple(i for i in range(4) if bits & (1 << i)) for bits in range(16)]
    options = {
        h: [candidate(h, labels) if labels else None for labels in subsets]
        for h in range(1, 5)
    }
    checked = 0
    for low in options[1]:
        if low is None or len(low.edges) < 2:
            continue
        for high in product(options[4], options[3], options[2]):
            stack = [row for row in high if row] + [low]
            # Count how many coin draws preceded selection along the all-decline
            # branch, using the trace from a real choice, not the support code.
            last = DEFAULT.choose(stack, ExtremalDraws(3, True))
            declines = len(last.decision.skipped_orders)
            first = DEFAULT.choose(stack, ExtremalDraws(declines, False))
            assert first.edge.symbol != last.edge.symbol
            support = _decision_probabilities(DEFAULT, stack)
            assert {first.edge.symbol, last.edge.symbol} <= support.keys()
            checked += 1
    assert checked == 45_056


def test_suppression_empty_rows_unequal_weights_and_coincident_labels():
    stack = [
        candidate(4, "a"), candidate(3, "a"), candidate(2, "ab", (4, 7)),
        candidate(1, "abc", (1, 2, 5)),
    ]
    # Accept a at order 4. On decline, order 3 vanishes, and at order 2
    # only b survives. At order 1 both skipped symbols are eligible again.
    p1 = (4/5) * (2/3)
    assert _decision_probabilities(DEFAULT, stack) == pytest.approx({
        "a": 1/5 + p1/8, "b": (4/5)/3 + 2*p1/8, "c": 5*p1/8,
    })
    choice = DEFAULT.choose(stack, ExtremalDraws(2, False))
    assert choice.edge.symbol == "a"
    assert choice.decision.skipped_orders == (4, 2)
    assert choice.decision.suppressed_skipped_symbol
    assert _decision_probabilities(LONGEST, stack) == {"a": 1.0}
    stack[2] = candidate(2, "abc", (1, 2, 6))
    assert _decision_probabilities(DEFAULT, stack) == pytest.approx({"a": 0.2, "b": 0.2, "c": 0.6})


def test_zero_relative_mass_is_absent_and_a_zero_filtered_row_cannot_be_sampled():
    row = candidate(2, "ab", (1.0, 0.0))
    for policy in [LONGEST, DEFAULT]:
        assert _decision_probabilities(policy, [row]) == {"a": 1.0}
    stack = [candidate(3, "a"), row, candidate(1, "ab")]
    with pytest.raises(ValueError, match="positive BP weights"):
        _decision_probabilities(DEFAULT, stack)
    with pytest.raises(ValueError, match="non-positive"):
        DEFAULT.choose(stack, ExtremalDraws(1, False))


class GridRandom(random.Random):
    def __init__(self, indices):
        self.points = iter((i + 0.5) / 6 for i in indices)

    def random(self):
        return next(self.points)


@pytest.mark.parametrize("policy", [DEFAULT, LONGEST])
def test_probabilities_against_exhaustive_draw_intervals_at_each_vertex(policy):
    # At H=1 every nontrivial decision threshold is 1/2 or 1/3 in this
    # fixture. All 36 rectangles have equal area. No sampling error.
    plan = make_plan(policy=policy, horizon=1)
    report = bp.analyze_policy_cycles(plan, prefix="z")
    for vertex, probabilities in report.probabilities.items():
        history, q = vertex
        result = plan.for_prefix(history, start_acceptor_state=q)
        counts = Counter()
        for indices in product(range(6), repeat=2):
            symbol = result.sample_next(rng=GridRandom(indices))
            assert result.sample(rng=GridRandom(indices)) == (symbol,)
            assert result.sample_with_orders(rng=GridRandom(indices))[0] == (symbol,)
            assert result.sample_with_trace(rng=GridRandom(indices))[0] == (symbol,)
            counts[symbol] += 1
        assert probabilities == pytest.approx({s: n/36 for s, n in counts.items()})
        assert report.analysis.edges[vertex].keys() == counts.keys()


@pytest.mark.parametrize("policy", [LONGEST, DEFAULT])
def test_diagnostics_leave_random_stream_and_inference_caches_untouched(policy):
    plan = make_plan(policy=policy)
    result = plan.for_prefix("z")
    control = make_plan(policy=policy).for_prefix("z")
    rng, other = random.Random(12), random.Random(12)
    assert result.sample_with_trace(rng=rng) == control.sample_with_trace(rng=other)
    global_state = random.getstate()
    bp.analyze_policy_cycles(plan, prefix="z")
    # Reading backend diagnostics warms the start masses. Read each once.
    assert (bp.ConstrainedOrderStackBackend(control).diagnostics.as_dict()
            == bp.ConstrainedOrderStackBackend(result).diagnostics.as_dict())
    assert global_state == random.getstate()
    assert rng.getstate() == other.getstate()
    for _ in range(10):
        assert result.sample_with_orders(rng=rng) == control.sample_with_orders(rng=other)
        assert result.sample_with_trace(rng=rng) == control.sample_with_trace(rng=other)
        assert rng.getstate() == other.getstate()


def test_log_space_rolling_when_absolute_backward_mass_underflows():
    model = bp.OrderStackModel.from_sequences(["aa", "ab", "ax", "ay", "ba", "bb", "bx", "by"], max_order=1)
    dfa = bp.forbidden_substring_acceptor(["x", "y"])
    plan = bp.prepare_order_stack_dfa_bp(model, dfa, length=1200, policy=DEFAULT)
    assert dict(plan.for_prefix("a").start_order_masses())[1] == 0
    report = bp.analyze_policy_cycles(plan, prefix="a")
    assert report.first_probabilities == pytest.approx({"a": 0.5, "b": 0.5})
    assert len(report.analysis.keep) == 2


@pytest.mark.parametrize("dense", [False, True])
def test_equal_history_distinct_constraint_states_and_shared_plan(dense):
    # The last symbol alone does not determine whether another 'a' is legal.
    model = bp.OrderStackModel.from_sequences(["aa", "ab", "ba", "bb"], max_order=1)
    dfa = (bp.dense_forbidden_substring_acceptor(["aaa"], alphabet="ab") if dense
           else bp.forbidden_substring_acceptor(["aaa"]))
    plan = bp.prepare_order_stack_dfa_bp(model, dfa, length=2)
    q1 = dfa.next_state(dfa.start_state, "a")
    q2 = dfa.next_state(q1, "a")
    report = bp.analyze_policy_cycles(plan, prefix="a", start_acceptor_state=q1)
    assert set(report.analysis.edges[state("a", q1)]) == {"a", "b"}
    assert report.analysis.edges[state("a", q2)] == {"b": state("b", dfa.start_state)}
    assert report.witness(state("a", q2)) == ("a",)
    assert bp.analyze_policy_cycles(plan, prefix="aa", start_acceptor_state=q2).first_probabilities == {"b": 1}


def test_policy_graph_limits_and_rejections():
    class CustomPolicy(bp.LongestFeasiblePolicy):
        pass

    for policy in [object(), CustomPolicy()]:
        with pytest.raises(TypeError, match="unsupported order policy"):
            bp.analyze_policy_cycles(make_plan(policy=policy), prefix="xy")
    for policy in [
        bp.SingletonAvoidingBackoffPolicy(acceptance_probability=0),
        bp.SingletonAvoidingBackoffPolicy(min_singleton_order=3),
        bp.SingletonAvoidingBackoffPolicy(suppress_skipped_symbol=False),
    ]:
        with pytest.raises(ValueError, match="default"):
            bp.analyze_policy_cycles(make_plan(policy=policy), prefix="xy")
    plan = make_plan(horizon=0)
    with pytest.raises(ValueError, match="positive"):
        bp.analyze_policy_cycles(plan, prefix="xy")
    with pytest.raises(ValueError, match="positive"):
        plan.for_prefix("xy").sample_next()
    with pytest.raises(ValueError, match="incomplete"):
        bp.analyze_policy_cycles(make_plan(), prefix="z", max_states=4)
    plain = bp.prepare_order_stack_bp(plan.model, length=2)
    with pytest.raises(TypeError, match="regular"):
        bp.analyze_policy_cycles(plain, prefix="xy")
    for kwargs in [{"constraints": {0: {"z"}}}, {"allowed_forbidden_symbols": {1: {"END"}}}]:
        masked = bp.prepare_order_stack_masked_dfa_bp(plan.model, plan.acceptor, length=2, **kwargs)
        with pytest.raises(ValueError, match="positional"):
            bp.analyze_policy_cycles(masked, prefix="xy")
        assert len(masked.for_prefix("xy").sample()) == 2
    terminal = bp.positional_acceptor(2, {1: "z"})
    finite_plan = bp.prepare_order_stack_dfa_bp(plan.model, terminal, length=2)
    with pytest.raises(ValueError, match="terminal"):
        bp.analyze_policy_cycles(finite_plan, prefix="xy")
    assert finite_plan.for_prefix("xy").sample()[-1] == "z"


def test_terminal_only_binding_has_empty_policy_row():
    plan = make_plan(["xy"])
    report = bp.analyze_policy_cycles(plan, prefix="y")
    assert report.initial_classification == "finite_only"
    assert not report.first_probabilities and not report.analysis.forced
    with pytest.raises(ValueError, match="positive constrained"):
        plan.for_prefix("y").sample_next()
