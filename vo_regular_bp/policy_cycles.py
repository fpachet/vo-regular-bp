"""Read-only support of a fixed-lookahead rolling order-selection policy."""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from .context import Symbol
from .order_stack_bp import (
    LongestFeasiblePolicy,
    OrderCandidateSet,
    RegularOrderStackBPPlan,
    SingletonAvoidingBackoffPolicy,
    _regular_plan_from_graphs,
)
from .stream_constraints import (
    StreamState,
    _check_limit,
    _DEFAULT_STATE,
    prepare_stream_constraints,
)
from .stream_support import StreamSupport, analyze_stream_support

_Policy = LongestFeasiblePolicy | SingletonAvoidingBackoffPolicy


@dataclass(frozen=True)
class PolicyCycleReport:
    """Rolling support and one-step probabilities on (history, DFA state).

    analysis describes the policy graph. structural describes the same
    binding before order selection. structurally_escapable contains the
    forced policy states whose order-one projections still belong to Keep.
    """

    policy: _Policy
    horizon: int
    initial_state: StreamState
    analysis: StreamSupport
    structural: StreamSupport
    structurally_escapable: frozenset[StreamState]
    probabilities: Mapping[StreamState, Mapping[Symbol, float]]
    _parents: Mapping[StreamState, tuple[StreamState, Symbol]] = field(repr=False)

    @property
    def initial_classification(self) -> str:
        return self.analysis.classification(self.initial_state)

    @property
    def first_probabilities(self) -> Mapping[Symbol, float]:
        """Next-symbol distribution at the supplied binding, empty if infeasible."""
        return self.probabilities[self.initial_state]

    def witness(self, state: StreamState) -> tuple[Symbol, ...]:
        """A shortest emitted suffix reaching state, excluding the primer."""
        labels = []
        while state != self.initial_state:
            state, label = self._parents[state]
            labels.append(label)
        return tuple(reversed(labels))


def _decision_probabilities(
    policy: _Policy, candidates: Sequence[OrderCandidateSet],
) -> dict[Symbol, float]:
    """Integrate over the single continuing branch of singleton declines."""
    remaining = 1.0
    probabilities = {}
    skipped = None
    for row in candidates:
        if isinstance(policy, SingletonAvoidingBackoffPolicy):
            filtered = policy._filtered_row(row, skipped)
            if filtered is None:
                continue  # preserve the skip
            edges, weights, _ = filtered
            if not any(weights):
                # Extreme log ratios can round all remaining weights to zero
                # after suppression. The sampler cannot normalize that row.
                raise ValueError("no positive BP weights remain after skipped-symbol suppression")
            if len(edges) == 1 and row.order >= policy.min_singleton_order:
                symbol = edges[0].symbol
                p = policy.singleton_acceptance_probability(row.order)
                if p > 0:
                    probabilities[symbol] = probabilities.get(symbol, 0.0) + remaining * p
                if p == 1:
                    break
                remaining *= 1 - p
                skipped = symbol
                continue
        else:
            edges, weights = row.edges, row.weights

        total = sum(weights)
        for edge, weight in zip(edges, weights):
            if weight > 0:
                symbol = edge.symbol
                probabilities[symbol] = probabilities.get(symbol, 0.0) + remaining * (weight / total)
        break
    return probabilities


def analyze_policy_cycles(
    plan: RegularOrderStackBPPlan,
    *,
    prefix: Sequence[Symbol],
    start_acceptor_state: Hashable = _DEFAULT_STATE,
    max_states: int | None = None,
) -> PolicyCycleReport:
    """Enumerate positive next decisions, restarting the same horizon each time.

    Supports longest feasible and the default singleton-avoiding rule on
    stationary hard constraints. Omission uses the plan's start state. This
    recomputes structural support for comparison. An optional max_states
    bounds each graph separately and raises ValueError on overflow.
    """
    if not isinstance(plan, RegularOrderStackBPPlan):
        raise TypeError("policy diagnosis requires a regular order-stack plan")
    if plan.length <= 0:
        raise ValueError("policy diagnosis requires a positive horizon")
    if plan.constraints or plan.allowed_forbidden_symbols:
        raise ValueError("positional masks and forbidden-symbol overrides are unsupported")
    policy = plan.policy
    if type(policy) is SingletonAvoidingBackoffPolicy:
        if policy != SingletonAvoidingBackoffPolicy():
            raise ValueError("only the default singleton-avoidance settings are supported")
    elif type(policy) is not LongestFeasiblePolicy:
        raise TypeError("unsupported order policy for cycle analysis")

    q0 = plan.start_acceptor_state if start_acceptor_state is _DEFAULT_STATE else start_acceptor_state
    structural = prepare_stream_constraints(
        plan.model, plan.acceptor, prefix=prefix, start_acceptor_state=q0, max_states=max_states,
    ).analysis
    # Share compiled source graphs, but keep the caller's counters, numerical
    # fallback mode and candidate caches untouched. All probes share one set
    # of lazy backward tables regardless of the history being queried.
    probe = _regular_plan_from_graphs(
        model=plan.model, length=plan.length, acceptor=plan.acceptor,
        start_acceptor_state=q0, graphs=plan.graphs, policy=policy,
        constraints={}, allowed_forbidden_symbols={},
    )
    k = plan.model.max_order
    initial = (tuple(prefix[-k:]), q0)
    rows: dict[StreamState, dict[Symbol, StreamState]] = {initial: {}}
    probabilities = {}
    parents = {}
    pending = deque([initial])
    while pending:
        vertex = pending.popleft()
        history, q = vertex
        result = probe.for_prefix(history, start_acceptor_state=q)
        candidates = result._candidate_sets(
            0, history, q, first_only=type(policy) is LongestFeasiblePolicy,
        )
        distribution = _decision_probabilities(policy, candidates)
        probabilities[vertex] = MappingProxyType(distribution)
        for symbol in distribution:
            # The verified hard DFA successor is independent of the selected order.
            _, next_q = structural.edges[(history[-1:], q)][symbol]
            dst = ((history + (symbol,))[-k:], next_q)
            if dst not in rows:
                _check_limit(len(rows) + 1, max_states)
                parents[dst] = (vertex, symbol)
                rows[dst] = {}
                pending.append(dst)
            rows[vertex][symbol] = dst

    analysis = analyze_stream_support(rows)
    discrepancies = frozenset(
        (history, q) for history, q in analysis.forced
        if (history[-1:], q) in structural.keep
    )
    return PolicyCycleReport(
        policy=policy, horizon=plan.length, initial_state=initial,
        analysis=analysis, structural=structural, structurally_escapable=discrepancies,
        probabilities=MappingProxyType(probabilities), _parents=MappingProxyType(parents),
    )
