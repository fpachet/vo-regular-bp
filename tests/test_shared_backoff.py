"""Independent enumeration over full histories and latent order decisions."""

import math
import random
from collections import Counter
from fractions import Fraction
from itertools import product

import pytest

import vo_regular_bp as bp


def policy(mode, probability=None, suppress=True, escape=0.0):
    return bp.SharedBackoffPolicy(
        mode,
        bp.SingletonAvoidingBackoffPolicy(
            acceptance_probability=probability,
            suppress_skipped_symbol=suppress,
        ),
        escape_probability=escape,
    )


def enumerate_joint(model, prefix, length, masks, acceptor, local, probability, suppress, escape):
    """Enumerate successful strings, then factor each possible order trace.

    The feasible prefix set is computed by brute force before looking at
    order selection. All numeric path calculations use rational arithmetic.
    """
    prefix = tuple(prefix)
    scores = {}
    prefixes = set()
    for seq in product(model.alphabet, repeat=length):
        q = acceptor.start_state
        score = Fraction(1)
        for i, x in enumerate(seq):
            if x not in masks.get(i, model.alphabet):
                break
            if not model.counts.get((prefix + seq[:i])[-1:], {}).get(x):
                break
            new = acceptor.next_state(q, x)
            if new is None:
                break
            score *= Fraction(acceptor.transition_weight(q, x))
            q = new
        else:
            if score and acceptor.is_accepting(q):
                scores[seq] = score
                prefixes.update(seq[:j] for j in range(1, length + 1))

    joint = {}
    for seq, score in scores.items():
        paths = {(): score}
        for i, x in enumerate(seq):
            h = prefix + seq[:i]
            weights = {}
            remaining = Fraction(1)
            blocked = set()
            for k in range(min(model.max_order, len(h)), 0, -1):
                row = model.counts.get(h[-k:], {})
                allowed = set(row)
                if k > 1 and suppress:
                    allowed -= blocked
                viable = {y for y in allowed if not local or seq[:i] + (y,) in prefixes}
                if not viable:
                    continue
                accept = Fraction(1)
                if k > 1 and len(viable) == 1:
                    accept = Fraction(1, k + 1) if probability is None else Fraction(probability)
                elif k > 1:
                    accept = 1 - Fraction(escape)
                if x in viable and accept:
                    weights[k] = remaining * accept * Fraction(row[x], sum(row[y] for y in allowed))
                if accept == 1:
                    break
                remaining *= 1 - accept
                if len(viable) == 1:
                    blocked = viable
            paths = {
                orders + (k,): p * w for orders, p in paths.items() for k, w in weights.items()
            }
        joint.update({(seq, orders): p for orders, p in paths.items()})
    return joint


@pytest.mark.parametrize(
    "mode,escape", [("fixed", 0), ("local", 0), ("fixed", 0.125), ("fixed", 1.0)]
)
@pytest.mark.parametrize("probability", [0.0, None, 1.0])
@pytest.mark.parametrize("suppress", [False, True])
@pytest.mark.parametrize("regular", [False, True])
def test_joint_against_fractions(mode, escape, probability, suppress, regular):
    model = bp.OrderStackModel.from_sequences(
        ["ABCDAB", "BCDCA", "CDBD", "DCABA", "DADA", "BDBD"], max_order=4
    )
    masks = {1: "ABC", 2: "ABD"}
    weighted = bp.WeightedDFA(
        start_state=0,
        accept_states={1},
        transition_func=lambda q, x: None if q and x == "C" else int(q or x == "A"),
        transition_weight_func=lambda q, x: {"A": 0.5, "D": 0, "C": 2}.get(x, 1),
    )
    spec = bp.ConstraintSet(positional=masks, regular_acceptors=(weighted,) if regular else ())
    plan = bp.prepare_constrained_order_stack_plan(
        model, spec, length=3, policy=policy(mode, probability, suppress, escape)
    )
    assert plan.is_regular == regular
    for prefix in ("ABCD", "D", "???CD", "ABCD"):
        backend = plan.for_prefix(prefix)
        r = backend.result
        expected = enumerate_joint(
            model,
            prefix,
            3,
            masks,
            weighted if regular else bp.true_acceptor(),
            mode == "local",
            probability,
            suppress,
            escape,
        )
        z = sum(expected.values())
        assert r.partition_function == pytest.approx(float(z))
        assert sum(dict(r.start_order_masses()).values()) == pytest.approx(float(z))
        assert bool(r.success_mass) == bool(z)
        marginals = Counter()
        for (s, orders), mass in expected.items():
            assert r.conditional_probability(s, orders=orders) == pytest.approx(float(mass / z))
            marginals[s] += mass
        for seq in product(model.alphabet, repeat=3):
            assert r.conditional_probability(seq) == pytest.approx(
                float(marginals[seq] / z) if z else 0
            )
        if z:
            seq, trace = backend.sample_with_trace(rng=12)
            orders = tuple(t.order for t in trace)
            assert (seq, orders) in expected
            assert backend.sample_with_orders(rng=12) == bp.GeneratedSequence(seq, orders)
            assert backend.sample(rng=12) == seq


@pytest.mark.parametrize("mode,denom", [("fixed", 11), ("local", 13)])
@pytest.mark.parametrize("first", ["ABCDXY", "ABCDXYZ"])
def test_example_against_all_order_traces(mode, denom, first):
    model = bp.OrderStackModel.from_sequences([first, "ABJDEFG", "QQDEFG"], max_order=2)
    for spec in (
        bp.ConstraintSet(positional={2: "E"}),
        bp.ConstraintSet(regular_acceptors=(bp.positional_acceptor(5, {2: "E"}),)),
        bp.ConstraintSet(forbidden_substrings=["DX"]),
    ):
        r = bp.run_constrained_order_stack(model, spec, length=5, prefix="AB", policy=policy(mode))
        assert r.partition_function == pytest.approx(denom / 18)
        assert r.conditional_probability("CDEFG") == pytest.approx((denom - 7) / denom)
        assert r.conditional_probability("JDEFG") == pytest.approx(7 / denom)
        mass = sum(
            r.conditional_probability("JDEFG", orders=o)
            for o in product((1, 2), repeat=5)
            if o[2] == 2
        )
        assert mass == pytest.approx(3 / denom)
        assert r.conditional_probability("CDEFG", orders=(2, 2, 2, 2, 2)) == 0
        assert r.conditional_probability("CDEFG", orders=(2, 2, 1, 2, 2)) > 0
    draws = r.sample_many_with_orders(3000, rng=3)
    j = [o for s, o in draws if s[0] == "J"]
    assert len(j) / len(draws) == pytest.approx(7 / denom, abs=0.035)
    assert sum(o[2] == 2 for o in j) / len(j) == pytest.approx(3 / 7, abs=0.045)


def test_fixed_source_conditioning_matches_filtering_a_looser_language():
    model = bp.OrderStackModel.from_sequences(["ABCDXYZ", "ABJDEFG", "QQDEFG"], max_order=2)
    for mode in ("fixed", "local"):
        loose = bp.run_constrained_order_stack(model, length=5, prefix="AB", policy=policy(mode))
        strict = bp.run_constrained_order_stack(
            model, bp.ConstraintSet(positional={2: "E"}), length=5, prefix="AB", policy=policy(mode)
        )
        c, j = (loose.conditional_probability(s) for s in ("CDEFG", "JDEFG"))
        assert c / (c + j) == pytest.approx(4 / 11)
        assert strict.conditional_probability("CDEFG") == pytest.approx(
            4 / 11 if mode == "fixed" else 6 / 13
        )


def test_fixed_matches_independent_rational_product():
    # Collapse the two possible ways of emitting E at JD into one fixed row.
    # Use integer/Fraction edges so the reference has no floating point BP.
    distributions = {
        "AB": {"C": Fraction(1, 2), "J": Fraction(1, 2)},
        "BC": {"D": 1},
        "BJ": {"D": 1},
        "CD": {"X": Fraction(5, 9), "E": Fraction(4, 9)},
        "JD": {"X": Fraction(2, 9), "E": Fraction(7, 9)},
        "DX": {"Y": 1},
        "XY": {"Z": 1},
        "DE": {"F": 1},
        "EF": {"G": 1},
    }
    graph = bp.ContextGraph(
        {
            tuple(h): [bp.Edge(x, p, tuple(h[-1] + x)) for x, p in row.items()]
            for h, row in distributions.items()
        },
        start_state="AB",
        max_order=2,
    )
    model = bp.OrderStackModel.from_sequences(["ABCDXYZ", "ABJDEFG", "QQDEFG"], max_order=2)
    for dfa in (bp.true_acceptor(), bp.forbidden_substring_acceptor(["DX", "BC"])):
        exact = bp.run_bp_exact(graph, dfa, length=5)
        reference = bp.run_bp(graph, dfa, length=5)
        result = bp.run_constrained_order_stack(
            model,
            bp.ConstraintSet(regular_acceptors=(dfa,)),
            prefix="AB",
            length=5,
            policy=policy("fixed"),
        )
        assert result.partition_function == pytest.approx(float(exact.partition_function))
        for s in ("CDEFG", "JDEFG", "CDXYZ", "JDXYZ"):
            assert result.conditional_probability(s) == pytest.approx(
                reference.conditional_probability(s)
            )


def test_public_options_and_unsupported_combinations():
    model = bp.OrderStackModel.from_sequences(["aaa"], max_order=2)
    p = policy("local")
    with pytest.raises(ValueError, match="mode"):
        bp.SharedBackoffPolicy("unknown")
    with pytest.raises(ValueError, match="order one"):
        bp.SharedBackoffPolicy("fixed", bp.SingletonAvoidingBackoffPolicy(min_singleton_order=1))
    with pytest.raises(TypeError, match="fixed horizon"):
        bp.prepare_until_order_stack(model, prefix="a", stop="a", policy=p)
    with pytest.raises(ValueError, match="minimization"):
        bp.prepare_constrained_order_stack_plan(
            model, length=2, policy=p, minimize_source_graphs=True
        )
    with pytest.raises(ValueError, match="non-empty"):
        bp.prepare_constrained_order_stack(model, prefix="", length=1, policy=p)
    plan = bp.prepare_continuation_plan(["aaa"], max_order=2, horizon=3, policy=p)
    assert plan.for_prefix("a").sample_events(rng=0) == tuple("aaa")


def test_deterministic_local_and_reference_stack_stay_distinct():
    model = bp.OrderStackModel.from_sequences(["ABCDXY", "ABJDXY", "QQDEFG"], max_order=2)
    spec = bp.ConstraintSet(positional={2: "E"})
    for p, expected in (
        (bp.LongestFeasiblePolicy(), (1, 1, 1, 2, 2)),
        (policy("local", 1), (2, 2, 1, 2, 2)),
    ):
        b = bp.prepare_constrained_order_stack(model, spec, length=5, prefix="AB", policy=p)
        seq, trace = b.sample_with_trace(rng=1)
        assert seq == tuple("CDEFG")
        assert tuple(t.order for t in trace) == expected
        assert trace[3].context == ("D", "E")


@pytest.mark.parametrize("escape", [-0.1, 1.01, math.inf, math.nan])
def test_escape_validation(escape):
    with pytest.raises(ValueError, match="escape_probability"):
        policy("fixed", escape=escape)


def test_escape_only_for_fixed():
    with pytest.raises(ValueError, match="fixed"):
        policy("local", escape=0.1)
    assert bp.SharedBackoffPolicy("fixed").escape_probability == 0


@pytest.mark.parametrize("epsilon", [1e-30, 0.01, 1.0])
@pytest.mark.parametrize("regular", [False, True])
def test_conditioning_forces_multi_successor_escape(epsilon, regular):
    model = bp.OrderStackModel.from_sequences(["ABC", "ABJ", "QBE"], max_order=2)
    p = policy("fixed", escape=epsilon)
    loose = bp.run_constrained_order_stack(model, length=1, prefix="AB", policy=p)
    assert loose.partition_function == pytest.approx(1)
    assert loose.conditional_probability("C") == pytest.approx((1 - epsilon) / 2 + epsilon / 3)
    assert loose.conditional_probability("C", orders=(1,)) == pytest.approx(
        epsilon / 3, rel=1e-12, abs=0
    )
    spec = (
        bp.ConstraintSet(regular_acceptors=(bp.positional_acceptor(1, {0: "E"}),))
        if regular
        else bp.ConstraintSet(positional={0: "E"})
    )
    r = bp.run_constrained_order_stack(model, spec, length=1, prefix="AB", policy=p)
    assert r.partition_function == pytest.approx(epsilon / 3, rel=1e-12, abs=0)
    assert r.partition_function == pytest.approx(
        loose.conditional_probability("E"), rel=1e-12, abs=0
    )
    assert r.conditional_probability("E", orders=(1,)) == pytest.approx(1)
    seq, (step,) = r.sample_with_trace(rng=7)
    assert seq == ("E",) and step.order == 1
    assert step.escaped_orders == (2,) and step.skipped_orders == ()


def test_future_constraint_reweights_escape_even_for_an_identical_emission():
    # Only C can precede the final D. The two ways of emitting C contribute
    # 1/2 * 1/2 and 1/2 * 1/3, giving a posterior escape probability of 2/5.
    model = bp.OrderStackModel.from_sequences(["ABCD", "ABJF", "QBEF"], max_order=2)
    r = bp.run_constrained_order_stack(
        model,
        bp.ConstraintSet(positional={1: "D"}),
        length=2,
        prefix="AB",
        policy=policy("fixed", escape=0.5),
    )
    assert dict(r.start_order_masses()) == pytest.approx({2: 1 / 4, 1: 1 / 6})
    draws = r.sample_many_with_orders(3000, rng=3)
    assert all(seq == ("C", "D") for seq, _ in draws)
    assert sum(o[0] == 1 for _, o in draws) / len(draws) == pytest.approx(0.4, abs=0.035)


@pytest.mark.parametrize("regular", [False, True])
def test_multiple_escapes_after_a_declined_singleton(regular):
    # At ABCD decline X, then escape both Y/Z rows. Only order one offers W.
    model = bp.OrderStackModel.from_sequences(["ABCDX", "BCDY", "BCDZ", "QDW"], max_order=4)
    spec = bp.ConstraintSet(
        positional={0: "W"}, regular_acceptors=(bp.true_acceptor(),) if regular else ()
    )
    r = bp.run_constrained_order_stack(
        model, spec, length=1, prefix="ABCD", policy=policy("fixed", escape=0.01)
    )
    assert r.partition_function == pytest.approx(0.8 * 0.01**2 / 4)
    _, (step,) = r.sample_with_trace(rng=0)
    assert step.order == 1 and step.escaped_orders == (3, 2)
    assert step.skipped_orders == (4,) and step.skipped_symbol == "X"
    assert step.suppressed_skipped_symbol
    loose = bp.run_constrained_order_stack(
        model, length=1, prefix="ABCD", policy=policy("fixed", escape=0.01)
    )
    assert loose.conditional_probability("X", orders=(2,)) == 0
    assert loose.conditional_probability("X", orders=(1,)) == pytest.approx(r.partition_function)


def test_blocked_non_singleton_and_empty_horizon():
    model = bp.OrderStackModel.from_sequences(["ABC", "ABJ", "QBE"], max_order=2)
    spec = bp.ConstraintSet(positional={0: "E"})
    fixed = bp.run_constrained_order_stack(
        model, spec, length=1, prefix="AB", policy=policy("fixed")
    )
    assert not fixed.success_mass
    with pytest.raises(ValueError):
        fixed.sample()
    local = bp.run_constrained_order_stack(
        model, spec, length=1, prefix="AB", policy=policy("local")
    )
    assert local.sample_with_orders() == (("E",), (1,))
    assert local.partition_function == pytest.approx(1 / 3)
    for mode in ("local", "fixed"):
        empty = bp.run_constrained_order_stack(model, length=0, prefix="?", policy=policy(mode))
        assert empty.partition_function == 1 and empty.sample() == ()
        assert empty.start_order_masses() == ()
        dead = bp.run_constrained_order_stack(model, length=1, prefix="?", policy=policy(mode))
        assert not dead.success_mass
        reject = bp.DFA(start_state=0, accept_states={1}, transitions={})
        dead = bp.run_constrained_order_stack(
            model,
            bp.ConstraintSet(regular_acceptors=(reject,)),
            length=0,
            prefix="AB",
            policy=policy(mode),
        )
        assert dead.partition_function == 0


@pytest.mark.parametrize("mode", ["local", "fixed"])
def test_skips_preserve_prior_and_history(mode):
    # 4: A declined. 3: only A, suppressed. 2: A or B, leaving B,
    # declined. At order 1 both symbols are available again.
    model = bp.OrderStackModel.from_sequences(["XYZDA", "ZDB"], max_order=4)
    r = bp.run_constrained_order_stack(model, prefix="XYZD", length=1, policy=policy(mode, 0))
    assert r.conditional_probability("A") == pytest.approx(0.5)
    _, (step,) = r.sample_with_trace(rng=0)
    assert step.skipped_orders == (4, 2)
    assert step.suppressed_skipped_symbol and step.skipped_symbol == "B"
    assert step.candidate_counts == (1, 1, 2, 2)
    assert step.order == 1
    # Sparse table: a non-predicting prefix of a longer row still needs retaining.
    sparse = bp.OrderStackModel(
        {
            tuple("B"): Counter(C=1),
            tuple("C"): Counter(D=1),
            tuple("ABC"): Counter(D=1),
        },
        max_order=3,
    )
    r = bp.run_constrained_order_stack(sparse, prefix="AB", length=2, policy=policy(mode, 1))
    seq, trace = r.sample_with_trace(rng=2)
    assert seq == ("C", "D") and trace[1].context == tuple("ABC")


@pytest.mark.parametrize("mode", ["local", "fixed"])
def test_boundary_override_and_soft_rebinding(mode):
    model = bp.OrderStackModel.from_sequences(
        ["A", "B"], max_order=1, start_symbol="^", end_symbol="$"
    )
    spec = bp.ConstraintSet(positional={1: "$"}, forbidden_substrings=["AB"])
    none = bp.run_constrained_order_stack(model, spec, length=2, prefix="^", policy=policy(mode))
    assert not none.success_mass
    for hard in (spec, bp.ConstraintSet(positional={1: "$"})):
        support = bp.prepare_constrained_order_stack_support_plan(
            model,
            hard,
            length=2,
            policy=policy(mode),
            allowed_forbidden_symbols={1: "$"},
        )
        weighted = bp.WeightedDFA(
            start_state=0,
            accept_states={0},
            transition_func=lambda q, x: q,
            transition_weights={0: {"B": 3}},
        )
        b = support.with_soft_acceptor(weighted, prefix="^")
        assert b.result.conditional_probability("B$") == pytest.approx(0.75)
        assert b.diagnostics.backend == f"shared_{mode}_regular"
        assert support.for_prefix("^").result.conditional_probability("B$") == pytest.approx(0.5)


@pytest.mark.parametrize("mode", ["local", "fixed"])
@pytest.mark.parametrize("regular", [False, True])
def test_long_horizon_and_log_masses(mode, regular):
    model = bp.OrderStackModel.from_sequences(["aa", "ab"], max_order=1)
    n = 1300
    spec = bp.ConstraintSet(
        positional={i: "a" for i in range(n)},
        regular_acceptors=(bp.true_acceptor(),) if regular else (),
    )
    r = bp.run_constrained_order_stack(model, spec, prefix="a", length=n, policy=policy(mode))
    assert r.partition_function == 0 and r.success_mass == 1
    assert r.log_partition_function == pytest.approx(-n * math.log(2))
    assert r.sample(rng=random.Random(5)) == tuple("a" * n)
    assert r.conditional_probability("a" * n) == pytest.approx(1)
