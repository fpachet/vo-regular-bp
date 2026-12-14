"""Integer counting, sampling and enumeration for fixed-length DFA languages."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Set
import random

from .acceptors import DFA, State, Symbol, _exact_weight_reader
from .product_bp import _coerce_rng

Alphabet = Iterable[Symbol] | Mapping[Symbol, int]
AlphabetItems = tuple[tuple[Symbol, int], ...]


def _symbol_key(symbol: Symbol) -> tuple[str, str, object]:
    kind = type(symbol)
    if isinstance(symbol, tuple):
        value = tuple(map(_symbol_key, symbol))
    elif isinstance(symbol, frozenset):
        value = tuple(sorted(map(_symbol_key, symbol)))
    else:
        value = repr(symbol)
    return kind.__module__, kind.__qualname__, value


def _alphabet_items(acceptor: DFA, alphabet: Alphabet | None) -> AlphabetItems:
    if alphabet is None:
        alphabet = getattr(acceptor, "alphabet", None)
    if alphabet is None:
        raise ValueError("an alphabet is required when the acceptor has none")
    if isinstance(alphabet, Mapping):
        items = tuple(alphabet.items())
        for symbol, multiplicity in items:
            if not isinstance(multiplicity, int):
                raise TypeError(f"multiplicity for symbol {symbol!r} must be an integer")
            if multiplicity <= 0:
                raise ValueError(f"multiplicity for symbol {symbol!r} must be positive")
        return items
    if isinstance(alphabet, Set):
        symbols_by_key = {_symbol_key(symbol): symbol for symbol in alphabet}
        if len(symbols_by_key) != len(alphabet):
            raise ValueError("unordered alphabet has ambiguous symbols; pass an ordered alphabet")
        return tuple((symbols_by_key[key], 1) for key in sorted(symbols_by_key))
    return tuple((symbol, 1) for symbol in dict.fromkeys(alphabet))


def _count_table(
    acceptor: DFA, length: int, alphabet: AlphabetItems, start: State,
) -> tuple[Callable[[State, Symbol], State | None], list[dict[State, int]]]:
    next_state = acceptor.next_state
    weight = _exact_weight_reader(acceptor)
    if weight is not None:
        # A zero-weight transition is a hard ban, as in DFA.accepts.
        def transition(state, symbol):
            child = next_state(state, symbol)
            if child is not None and weight(state, symbol) > 0:
                return child
            return None
    else:
        transition = next_state

    # Dictionary keys are the reachable states. Recompute transitions on the
    # backward pass so there is no edge table to retain.
    betas = [{start: 0}]
    for _ in range(length):
        layer = {}
        for state in betas[-1]:
            for symbol, _ in alphabet:
                child = transition(state, symbol)
                if child is not None:
                    layer[child] = 0
        betas.append(layer)

    for state in betas[-1]:
        betas[-1][state] = 1 if acceptor.is_accepting(state) else 0
    for time in range(length - 1, -1, -1):
        suffix_counts = betas[time + 1]
        for state in betas[time]:
            total = 0
            for symbol, multiplicity in alphabet:
                child = transition(state, symbol)
                if child is not None:
                    total += multiplicity * suffix_counts[child]
            betas[time][state] = total
    return transition, betas


def count_accepted(
    acceptor: DFA,
    *,
    length: int,
    alphabet: Alphabet | None = None,
    start_acceptor_state: State | None = None,
) -> int:
    """Count accepted sequences of exactly ``length`` using integer arithmetic.

    A mapping alphabet assigns a positive integer multiplicity to each symbol.
    Positive DFA weights contribute one legal transition, and zero bans it.
    """

    if length < 0:
        raise ValueError("length must be non-negative")
    items = _alphabet_items(acceptor, alphabet)
    start = acceptor.start_state if start_acceptor_state is None else start_acceptor_state
    _, betas = _count_table(acceptor, length, items, start)
    return betas[0][start]


def sample_accepted(
    acceptor: DFA, *, length: int, alphabet: Alphabet, rng: random.Random | int,
) -> tuple[Symbol, ...]:
    """Sample uniformly among accepted sequences, returning class symbols."""

    if length < 0:
        raise ValueError("length must be non-negative")
    items = _alphabet_items(acceptor, alphabet)
    state = acceptor.start_state
    transition, betas = _count_table(acceptor, length, items, state)
    total = betas[0][state]
    if not total:
        raise ValueError("cannot sample because no sequence is accepted")

    generator = _coerce_rng(rng)
    bits = total.bit_length()
    rank = generator.getrandbits(bits)
    while rank >= total:
        rank = generator.getrandbits(bits)
    sequence = []
    for time in range(1, length + 1):
        suffix_counts = betas[time]
        for symbol, multiplicity in items:
            child = transition(state, symbol)
            if child is None:
                continue
            suffix_count = suffix_counts[child]
            block = multiplicity * suffix_count
            if rank < block:
                sequence.append(symbol)
                state = child
                # Each represented symbol occupies one copy of the suffix ranks.
                rank %= suffix_count
                break
            rank -= block
    return tuple(sequence)


def iter_accepted(
    acceptor: DFA, *, length: int, alphabet: Alphabet, limit: int | None = None,
) -> Iterator[tuple[Symbol, ...]]:
    """Yield accepted class sequences in alphabet order, each once."""

    if length < 0:
        raise ValueError("length must be non-negative")
    if limit is not None:
        if not isinstance(limit, int):
            raise TypeError("limit must be an integer")
        if limit < 0:
            raise ValueError("limit must be non-negative")
    items = _alphabet_items(acceptor, alphabet)
    if limit == 0:
        return
    start = acceptor.start_state
    transition, betas = _count_table(acceptor, length, items, start)
    if not betas[0][start]:
        return
    if length == 0:
        yield ()
        return

    prefix: list[Symbol] = []
    stack = [(start, iter(items))]
    while stack:
        state, symbols = stack[-1]
        choice = next(symbols, None)
        if choice is None:
            stack.pop()
            if stack:
                prefix.pop()
            continue

        symbol, _ = choice
        child = transition(state, symbol)
        if child is None or not betas[len(stack)][child]:
            continue
        if len(stack) < length:
            prefix.append(symbol)
            stack.append((child, iter(items)))
            continue

        yield (*prefix, symbol)
        if limit is not None:
            limit -= 1
            if limit == 0:
                return
