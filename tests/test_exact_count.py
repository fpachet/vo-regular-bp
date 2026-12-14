from collections import Counter
from fractions import Fraction
from itertools import product
import math
import os
import random
import subprocess
import sys

import pytest

from vo_regular_bp import (
    ContextGraph,
    DFA,
    Edge,
    WeightedDFA,
    all_of,
    count_accepted,
    forbidden_substring_acceptor,
    iter_accepted,
    meter_acceptor,
    positional_acceptor,
    run_bp,
    run_bp_exact,
    sample_accepted,
    true_acceptor,
)


def _reject_all():
    return DFA(start_state=0, accept_states=(), transition_func=lambda state, symbol: state)


@pytest.mark.parametrize("size", range(2, 6))
@pytest.mark.parametrize("length", range(7))
def test_counts_match_brute_force(size, length):
    alphabet = tuple(range(size))
    forbidden = forbidden_substring_acceptor([(0, 0), (1, 0, 1)], alphabet=alphabet)
    positional = positional_acceptor(length, {0: (0, 1)} if length else {}, alphabet=alphabet)
    meter = meter_acceptor([0, None, 1, None, 0, None][:length], lambda value: value % 2,
                           alphabet=alphabet)

    for acceptor in (forbidden, positional, meter, all_of(forbidden, positional, meter)):
        expected = [sequence for sequence in product(alphabet, repeat=length)
                    if acceptor.accepts(sequence)]
        assert count_accepted(acceptor, length=length) == len(expected)
        assert list(iter_accepted(acceptor, length=length, alphabet=alphabet)) == expected


def test_empty_language_and_empty_sequence():
    alphabet = ("a", "b")
    options = dict(length=0, alphabet=alphabet)
    assert count_accepted(_reject_all(), **options) == 0
    assert count_accepted(_reject_all(), length=5, alphabet=alphabet) == 0
    assert list(iter_accepted(_reject_all(), **options)) == []
    with pytest.raises(ValueError, match="no sequence"):
        sample_accepted(_reject_all(), rng=0, **options)
    assert count_accepted(true_acceptor(), **options) == 1
    assert count_accepted(true_acceptor(), length=2, alphabet=()) == 0
    assert list(iter_accepted(true_acceptor(), **options)) == [()]
    assert sample_accepted(true_acceptor(), rng=0, **options) == ()


def test_large_counts_match_closed_forms():
    count = count_accepted(true_acceptor(), length=12, alphabet=range(348))
    assert type(count) is int
    assert count == 348**12

    size, length = 12, 24
    alphabet = tuple(range(size))
    acceptor = forbidden_substring_acceptor([(symbol, symbol) for symbol in alphabet])
    expected = size * (size - 1)**(length - 1)
    assert expected > 2**64
    assert count_accepted(acceptor, length=length, alphabet=alphabet) == expected


def test_start_override_and_reachable_states_only():
    def transition(state, symbol):
        assert state in {"initial", "reachable"}
        return "reachable" if symbol == "a" else state

    acceptor = DFA(start_state="initial", states=("initial", "reachable", "unused"),
                   accept_states={"reachable"}, transition_func=transition)
    options = dict(length=3, alphabet=("a", "b"))
    assert count_accepted(acceptor, **options) == 7
    assert count_accepted(acceptor, start_acceptor_state="reachable", **options) == 8


def test_multiplicities_match_expanded_alphabet():
    expanded = ("a1", "a2", "a3", "b")
    classes = {"a": 3, "b": 1}
    acceptor = forbidden_substring_acceptor([("b", "b")])
    assert count_accepted(acceptor, length=5, alphabet=expanded) == count_accepted(
        acceptor, length=5, alphabet=classes,
    )
    assert list(iter_accepted(acceptor, length=2, alphabet=classes)) == [
        ("a", "a"), ("a", "b"), ("b", "a"),
    ]


def test_sample_accepted_is_uniform():
    alphabet = ("a", "b")
    acceptor = forbidden_substring_acceptor([("a", "a")], alphabet=alphabet)
    generator = random.Random(1837)
    draws = 3000
    observed = Counter(
        sample_accepted(acceptor, length=2, alphabet=alphabet, rng=generator)
        for _ in range(draws)
    )
    assert set(observed) == {("a", "b"), ("b", "a"), ("b", "b")}
    expected = draws / 3
    chi_squared = sum((count - expected)**2 / expected for count in observed.values())
    # The chi-square survival function with two degrees of freedom.
    assert math.exp(-chi_squared / 2) > 0.001


def test_sampling_resolves_unit_mass_next_to_large_multiplicity():
    class LastRank(random.Random):
        def getrandbits(self, bits):
            assert bits == 121
            return 2**120

    options = dict(length=1, alphabet={"common": 2**120, "rare": 1})
    assert sample_accepted(true_acceptor(), rng=LastRank(), **options) == ("rare",)


def test_iteration_is_ordered_limited_and_handles_long_lengths():
    alphabet = ("b", "a", "b")
    acceptor = true_acceptor()
    assert list(iter_accepted(acceptor, length=2, alphabet=alphabet, limit=3)) == [
        ("b", "b"), ("b", "a"), ("a", "b"),
    ]
    assert list(iter_accepted(acceptor, length=2, alphabet=alphabet, limit=0)) == []
    assert list(iter_accepted(acceptor, length=1200, alphabet=alphabet, limit=1)) == [
        ("b",) * 1200,
    ]


def test_count_enumeration_and_sampling_are_hash_seed_independent():
    script = """
from vo_regular_bp import count_accepted, iter_accepted, positional_acceptor, sample_accepted

alphabet = {'c', 'a', 'b'}
acceptor = positional_acceptor(3, {0: {'a', 'c'}}, alphabet=alphabet)
print(count_accepted(acceptor, length=3))
print(list(iter_accepted(acceptor, length=3, alphabet=acceptor.alphabet, limit=7)))
print(sample_accepted(acceptor, length=3, alphabet=alphabet, rng=54))
"""
    results = [
        subprocess.check_output([sys.executable, "-c", script],
                                env={**os.environ, "PYTHONHASHSEED": seed})
        for seed in ("1", "2", "3")
    ]
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("multiplicity", [0, -1])
def test_count_rejects_nonpositive_multiplicities(multiplicity):
    with pytest.raises(ValueError, match="multiplicity"):
        count_accepted(true_acceptor(), length=1, alphabet={"a": multiplicity})


def test_count_validates_alphabet_length_and_limit():
    with pytest.raises(ValueError, match="alphabet"):
        count_accepted(true_acceptor(), length=0)
    with pytest.raises(ValueError, match="length"):
        count_accepted(true_acceptor(), length=-1, alphabet="a")
    with pytest.raises(TypeError, match="multiplicity"):
        count_accepted(true_acceptor(), length=1, alphabet={"a": 1.0})
    with pytest.raises(ValueError, match="limit"):
        list(iter_accepted(true_acceptor(), length=1, alphabet="a", limit=-1))
    with pytest.raises(TypeError, match="limit"):
        list(iter_accepted(true_acceptor(), length=1, alphabet="a", limit=1.5))


@pytest.mark.parametrize("length", range(7))
def test_exact_bp_agrees_with_float_bp_for_unit_weights(length):
    alphabet = ("a", "b", "c")
    graph = ContextGraph({(): [Edge(symbol, 1, ()) for symbol in alphabet]}, validate=False)
    acceptor = all_of(
        forbidden_substring_acceptor([("a", "b"), ("c", "c")], alphabet=alphabet),
        positional_acceptor(length, {0: ("a", "b")} if length else {}, alphabet=alphabet),
        meter_acceptor([None, 0, None, 1, None, 0][:length], {"a": 0, "b": 1, "c": 0}),
    )
    result = run_bp_exact(graph, acceptor, length=length)
    assert result.partition_function == run_bp(graph, acceptor, length=length).partition_function
    assert result.partition_function == count_accepted(acceptor, length=length)
    assert all(type(mass) is int for layer in result.betas for mass in layer.values())
    assert all(type(edge.probability) is float for edge in graph.outgoing(()))


def test_exact_bp_multiplies_rational_weights_through_nested_products():
    class IntegerWeights(WeightedDFA):
        def transition_weight(self, _state, symbol):
            return {"a": 2, "b": 3}[symbol]

    graph = ContextGraph.from_probabilities({(): {"a": Fraction(1, 3), "b": Fraction(2, 3)}})
    first = WeightedDFA(
        start_state=0, accept_states={0}, transition_func=lambda state, symbol: state,
        transition_weights={0: {"a": Fraction(5, 7), "b": Fraction(1, 2)}},
    )
    second = IntegerWeights(start_state=0, accept_states={0}, transition_func=lambda state, symbol: state)
    acceptor = all_of(first, all_of(second, forbidden_substring_acceptor([("a", "a")])))
    result = run_bp_exact(graph, acceptor, length=2)
    assert result.partition_function == Fraction(41, 21)
    assert all(isinstance(mass, (int, Fraction)) for layer in result.betas for mass in layer.values())


def test_exact_bp_preserves_probabilities_below_float_range_and_start_overrides():
    tiny = Fraction(1, 2**1500)
    graph = ContextGraph.from_probabilities({(): {"b": 1}, ("a",): {"a": tiny, "b": 1 - tiny}})
    acceptor = positional_acceptor(2, {1: "a"})
    result = run_bp_exact(graph, acceptor, length=1, start_context=["a"], start_acceptor_state=1)
    assert result.start_state == (("a",), 1)
    assert result.partition_function == tiny
    assert graph.outgoing(("a",))[0].probability == 0.0
    assert run_bp_exact(graph, _reject_all(), length=0).partition_function == 0


def test_exact_bp_accepts_structural_context_models_and_large_integers():
    class UnitGraph:
        start_state = ()

        def outgoing(self, context):
            return (Edge("a", 1, context),)

    weight = 2**1200
    acceptor = WeightedDFA(
        start_state=0, accept_states={0}, transition_func=lambda state, symbol: state,
        transition_weight_func=lambda state, symbol: weight,
    )
    assert run_bp_exact(UnitGraph(), acceptor, length=2).partition_function == weight**2


def test_zero_dfa_weights_ban_transitions_in_both_exact_modes():
    graph = ContextGraph.from_probabilities({(): {"a": Fraction(1, 2), "b": Fraction(1, 2)}})
    acceptor = WeightedDFA(
        start_state=0, accept_states={0}, transition_func=lambda state, symbol: state,
        transition_weight_func=lambda state, symbol: 0 if symbol == "a" else 2,
    )
    assert count_accepted(acceptor, length=2, alphabet="ab") == 1
    assert run_bp_exact(graph, acceptor, length=2).partition_function == 1


def test_exact_bp_rejects_float_probabilities_in_reached_context_rows():
    graph = ContextGraph.from_probabilities({(): {"a": Fraction(1, 2), "b": 0.5}})
    acceptor = positional_acceptor(1, {0: "a"})
    with pytest.raises(TypeError, match="context probabilities"):
        run_bp_exact(graph, acceptor, length=1)


@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0, float("nan")])
def test_exact_bp_rejects_floats_in_dfa_and_product(weight):
    graph = ContextGraph.from_probabilities({(): {"a": 1}})
    acceptor = WeightedDFA(
        start_state=0, accept_states={0}, transition_func=lambda state, symbol: state,
        transition_weights={0: {"a": weight}},
    )
    with pytest.raises(TypeError, match="DFA transition weights"):
        run_bp_exact(graph, all_of(true_acceptor(), acceptor), length=1)
