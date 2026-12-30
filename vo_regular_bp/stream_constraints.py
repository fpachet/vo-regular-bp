"""Reachable stationary products for ongoing order-stack generation."""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

from .acceptors import DFA, DenseForbiddenSubstringDFA, has_custom_transition_weights
from .context import Context, Symbol
from .order_stack_bp import (
    OrderPolicy,
    OrderStackModel,
    RegularOrderStackBPPlan,
    prepare_order_stack_dfa_bp,
)
from .stream_support import StreamSupport, analyze_stream_support

StreamState = tuple[Context, Hashable]
_DEFAULT_STATE = object()


@dataclass(frozen=True)
class StreamConstraints:
    """Structural analysis before any cut, and the effective BP binding.

    Structural vertices are (one-symbol context, original DFA state).
    Use prepare_plan to carry the effective binding into regular BP.
    """

    analysis: StreamSupport
    initial_state: StreamState
    acceptor: DFA
    start_acceptor_state: Hashable
    model: OrderStackModel = field(repr=False)

    @property
    def initial_classification(self) -> str:
        return self.analysis.classification(self.initial_state)

    def prepare_plan(
        self,
        *,
        length: int,
        policy: OrderPolicy | None = None,
        minimize_source_graphs: bool = False,
    ) -> RegularOrderStackBPPlan:
        """Create a fresh regular plan with this snapshot and effective DFA state.

        The first for_prefix call can use the plan's default start. After each
        rolling decision supply the advanced state explicitly when rebinding.
        This method runs no further graph analysis.
        """
        return prepare_order_stack_dfa_bp(
            self.model,
            self.acceptor,
            length=length,
            start_acceptor_state=self.start_acceptor_state,
            policy=policy,
            minimize_source_graphs=minimize_source_graphs,
        )


class StreamInfeasibleError(ValueError):
    """The initial product state is forced or finite-only."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        detail = "only eventually periodic infinite paths" if reason == "forced" else "no infinite path"
        super().__init__(f"initial state is {reason} ({detail})")


@dataclass(frozen=True, eq=False)
class _ProtectedState:
    # Identity equality prevents using a state from a different preparation.
    context: Context
    original_state: Hashable


class _ProtectedDFA(DFA):
    """Hard table indexed by reachable product states of one model snapshot."""

    def __init__(self, model: OrderStackModel, initial: StreamState, support: StreamSupport) -> None:
        rows = support.without_forced()
        states = {vertex: _ProtectedState(*vertex) for vertex in rows}
        super().__init__(
            start_state=states[initial],
            states=states.values(),
            accept_states=states.values(),
            transitions={
                states[src]: {label: states[dst] for label, dst in row.items()}
                for src, row in rows.items()
            },
            name="prevent_forced_cycles",
        )
        self._model = model

    def _validate_stream_binding(
        self, model: OrderStackModel, prefix: Sequence[Symbol], state: Hashable,
    ) -> None:
        if model is not self._model:
            raise ValueError("protected DFA requires its original model snapshot")
        if not isinstance(state, _ProtectedState) or state not in self.states:
            raise ValueError("protected DFA state is incompatible with this preparation")
        if state.context != tuple(prefix[-1:]):
            raise ValueError("protected DFA state is incompatible with this prefix or preparation")


def _validate_model(model: OrderStackModel) -> None:
    if type(model) is not OrderStackModel:
        raise TypeError("stream analysis requires a count-based OrderStackModel")
    # Also handle directly constructed count tables, for which the subset
    # invariant of from_sequences and with_sequences is not automatic.
    for context, counts in model.counts.items():
        if not isinstance(context, tuple) or not 1 <= len(context) <= model.max_order:
            raise ValueError("invalid count context for stream analysis")
        base = model.counts.get(context[-1:], {})
        for symbol, count in counts.items():
            if not isinstance(count, int) or count < 0:
                raise ValueError("stream analysis requires nonnegative integer counts")
            if count and not base.get(symbol, 0):
                raise ValueError("higher-order support must be contained in order-one support")


def _dfa_domain(acceptor: DFA) -> frozenset[Hashable]:
    if not isinstance(acceptor, DFA):
        raise TypeError("stream analysis requires a finite hard DFA")
    if has_custom_transition_weights(acceptor) or "transition_weight" in vars(acceptor):
        raise ValueError("custom transition weights are unsupported for stream analysis")
    if type(acceptor) not in (DFA, DenseForbiddenSubstringDFA, _ProtectedDFA):
        raise TypeError("stream analysis requires a stationary hard DFA")
    # A finite set alone cannot establish that an arbitrary callback is
    # stationary or safe to call from a read-only diagnostic.
    transition = getattr(acceptor, "_transition_func", None)
    if (
        transition is not getattr(acceptor, "_stationary_transition", None)
        or getattr(acceptor, "_accept_func", None) is not None
        or "next_state" in vars(acceptor)
        or "is_accepting" in vars(acceptor)
    ):
        raise ValueError("use a finite hard transition table instead of custom or terminal callbacks")
    if acceptor.states is not None:
        return acceptor.states
    # A hard table alone also gives a finite bound, including implicit sinks.
    return frozenset({
        acceptor.start_state, *acceptor.accept_states, *acceptor.transitions,
        *(dst for row in acceptor.transitions.values() for dst in row.values()),
    })


def _check_state(acceptor: DFA, domain: frozenset[Hashable], state: Hashable) -> None:
    if state is None or state not in domain:
        raise ValueError(f"invalid DFA state {state!r} outside the finite state set")
    if not acceptor.is_accepting(state):
        raise ValueError("stream constraints must be prefix-closed (reachable nonaccepting state)")


def _check_limit(size: int, max_states: int | None) -> None:
    if max_states is not None and size > max_states:
        raise ValueError(f"stream graph exceeds max_states={max_states}; analysis incomplete")


def prepare_stream_constraints(
    model: OrderStackModel,
    acceptor: DFA,
    *,
    prefix: Sequence[Symbol],
    start_acceptor_state: Hashable = _DEFAULT_STATE,
    prevent_forced_cycles: bool = False,
    max_states: int | None = None,
) -> StreamConstraints:
    """Diagnose structural support and optionally exclude forced vertices before BP.

    The prefix supplies model context only. Omit start_acceptor_state to
    constrain the suffix from the DFA start, or supply the state after the
    primer. Use a hard prefix-closed DFA table, true_acceptor or a built-in
    substring constraint. Keep model and DFA immutable throughout.

    Prevention raises StreamInfeasibleError for forced or finite-only starts.
    Finite tails remain available to finite-horizon BP. A state limit aborts
    the analysis with ValueError instead of returning a partial report.
    """
    _validate_model(model)
    if not prefix:
        raise ValueError("stream analysis requires a non-empty prefix")
    domain = _dfa_domain(acceptor)
    q0 = acceptor.start_state if start_acceptor_state is _DEFAULT_STATE else start_acceptor_state
    _check_state(acceptor, domain, q0)
    if isinstance(acceptor, _ProtectedDFA):
        acceptor._validate_stream_binding(model, prefix, q0)

    graph = model.compile_graph(1)
    initial = (tuple(prefix[-1:]), q0)
    if graph.state_id(initial[0]) is None:
        raise ValueError("prefix does not end in a known order-one state")

    rows: dict[StreamState, dict[Symbol, StreamState]] = {initial: {}}
    _check_limit(len(rows), max_states)
    queue = deque([initial])
    while queue:
        vertex = queue.popleft()
        context, q = vertex
        for edge in graph.outgoing[graph.context_to_id[context]]:
            if edge.probability <= 0 or edge.symbol in model.forbidden_symbols:
                continue
            next_q = acceptor.next_state(q, edge.symbol)
            if next_q is None:
                continue
            dst = (graph.contexts[edge.dst], next_q)
            if dst not in rows:
                _check_state(acceptor, domain, next_q)
                _check_limit(len(rows) + 1, max_states)
                rows[dst] = {}
                queue.append(dst)
            rows[vertex][edge.symbol] = dst

    analysis = analyze_stream_support(rows)
    if prevent_forced_cycles:
        if initial not in analysis.keep:
            raise StreamInfeasibleError(analysis.classification(initial))
        if analysis.forced:
            acceptor = _ProtectedDFA(model, initial, analysis)
            q0 = acceptor.start_state
    return StreamConstraints(analysis, initial, acceptor, q0, model)
