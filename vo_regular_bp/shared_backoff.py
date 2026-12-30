"""Shared-suffix BP with a latent singleton decision at each emitted symbol.

The fixed rule counts successors in the source. The local rule counts them
after looking at viable *shared* futures. Both use the same sum over complete
skip/emit decisions, and draw from that same joint law in the forward pass.
"""

from __future__ import annotations

import math
import random
from array import array
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from ._numerics import NEG_INF, log_sum, mass_from_log, relative_weights
from .acceptors import DFA, all_of, transition_weight
from .constraints import CompiledConstraints
from .context import Context, Symbol
from .order_stack_bp import (
    OrderSampleStep,
    OrderStackModel,
    SingletonAvoidingBackoffPolicy,
    _normalize_allowed_forbidden_symbols,
)
from .positional_bp import (
    AllowedForbiddenSymbols,
    _coerce_rng,
    _validate_constraint_positions,
)


@dataclass(frozen=True)
class SharedBackoffPolicy:
    """Select fixed-source conditioning or constraint-dependent local backoff.

    The singleton parameter is a prior. Fixed mode can also decline a row
    with multiple successors with probability escape_probability. A posterior
    order draw accounts for successful completion through each branch.
    """

    mode: Literal["fixed", "local"]
    singleton: SingletonAvoidingBackoffPolicy = field(
        default_factory=SingletonAvoidingBackoffPolicy
    )
    escape_probability: float = 0.0

    def __post_init__(self):
        if self.mode not in ("fixed", "local"):
            raise ValueError("mode must be 'fixed' or 'local'")
        if not 0 <= self.escape_probability <= 1:
            raise ValueError("escape_probability must be between 0 and 1")
        if self.escape_probability and self.mode != "fixed":
            raise ValueError("escape_probability is only available in fixed mode")
        if not isinstance(self.singleton, SingletonAvoidingBackoffPolicy):
            raise TypeError("expected a SingletonAvoidingBackoffPolicy")
        if self.singleton.min_singleton_order < 2:
            raise ValueError("shared backoff requires order one as the final fallback")
        p = self.singleton.acceptance_probability
        if p is not None and not math.isfinite(p):
            raise ValueError("singleton acceptance probability must be finite")

    @property
    def policy_name(self) -> str:
        return f"shared_{self.mode}"


@dataclass(frozen=True, slots=True)
class _Option:
    order: int
    symbol: Symbol
    log_prior: float
    skipped: tuple[int, ...]
    skipped_symbol: Symbol | None
    singleton: bool
    suppressed: bool
    escaped: tuple[int, ...]


class _SuffixGraph:
    """Rows for each suffix share one successor per (retained context, symbol)."""

    def __init__(self, model: OrderStackModel, policy: SharedBackoffPolicy):
        self.policy = policy
        self.max_order = model.max_order
        # Prefix closure ensures we can grow a useful long context even when
        # some shorter histories have no prediction row in a sparse table.
        self.ids = {(): 0}
        learned = {}
        for h, counts in model.counts.items():
            if len(h) > self.max_order:
                raise ValueError("context longer than the model maximum order")
            learned[h] = {x: n for x, n in counts.items() if n > 0}
            for k in range(1, len(h) + 1):
                self.ids.setdefault(h[:k], len(self.ids))
        self.contexts = tuple(self.ids)
        self.rows = []
        self.targets = []
        for h in self.ids:
            rows = []
            targets = {}
            for k in range(len(h), 0, -1):
                row = learned.get(h[-k:])
                if row:
                    rows.append((k, row))
                    for x in row:
                        if x not in targets:
                            targets[x] = self.state(h + (x,))
            self.rows.append(rows)
            self.targets.append(targets)

    def state(self, history: Sequence[Symbol]) -> int:
        h = tuple(history[-self.max_order :])
        while h not in self.ids:
            h = h[1:]
        return self.ids[h]

    def decisions(self, state: int, viable: frozenset[Symbol] | None) -> tuple[_Option, ...]:
        """Integrate over the one continuing (decline) branch, in log space.

        None denotes a fixed rule independent of the constraint. A skipped
        symbol is removed from intermediate source rows before normalization.
        Masks and viability affect singleton detection in local mode, but
        never renormalize away the cost of satisfying a constraint.
        """
        policy = self.policy.singleton
        skipped = ()
        escaped = ()
        blocked = None
        suppressed = False
        remaining = 0.0
        options = []
        for k, row in self.rows[state]:
            if (
                skipped
                and policy.suppress_skipped_symbol
                and k >= policy.min_singleton_order
                and blocked in row
            ):
                row = {x: n for x, n in row.items() if x != blocked}
                suppressed = True
            candidates = row if viable is None else [x for x in row if x in viable]
            if not candidates:
                continue
            singleton = len(candidates) == 1 and k >= policy.min_singleton_order
            if singleton:
                accept = policy.singleton_acceptance_probability(k)
                log_accept = math.log(accept) if accept else NEG_INF
                log_decline = math.log1p(-accept) if accept < 1 else NEG_INF
            elif k > 1 and len(candidates) > 1 and self.policy.escape_probability:
                # Preserve escapes smaller than one ulp at 1.0. No particular
                # symbol was declined, so keep any earlier singleton block.
                epsilon = self.policy.escape_probability
                log_accept = math.log1p(-epsilon) if epsilon < 1 else NEG_INF
                log_decline = math.log(epsilon)
            else:
                log_accept, log_decline = 0.0, NEG_INF
            if log_accept != NEG_INF:
                base = remaining + log_accept - math.log(sum(row.values()))
                for x in candidates:
                    options.append(
                        _Option(
                            k,
                            x,
                            base + math.log(row[x]),
                            skipped,
                            blocked,
                            singleton,
                            suppressed,
                            escaped,
                        )
                    )
            if log_decline == NEG_INF:
                break
            remaining += log_decline
            if singleton:
                skipped += (k,)
                blocked = next(iter(candidates))
            else:
                escaped += (k,)
        return tuple(options)


_Product = tuple[int, Hashable]
_Transition = tuple[Symbol, _Product, float]


class SharedBackoffPlan:
    """One log table over suffixes, optionally crossed with a sparse DFA."""

    def __init__(
        self,
        model: OrderStackModel,
        constraints: CompiledConstraints,
        *,
        length: int,
        policy: SharedBackoffPolicy,
        allowed_forbidden_symbols: AllowedForbiddenSymbols | None = None,
    ):
        if not isinstance(model, OrderStackModel):
            raise TypeError("shared backoff requires materialized OrderStackModel counts")
        if length < 0:
            raise ValueError("length must be non-negative")
        _validate_constraint_positions(constraints.positional, length)
        self.model = model
        self.length = length
        self.policy = policy
        self.acceptor = constraints.regular_acceptor
        self.graph = _SuffixGraph(model, policy)
        # Eligibility depends on support, not on the numerical beta values.
        # Bound the cache even when a different mask occurs at every time.
        self._decisions = lru_cache(maxsize=32768)(self.graph.decisions)
        overrides = _normalize_allowed_forbidden_symbols(allowed_forbidden_symbols, length)
        self.masks = []
        ordinary = model.alphabet.difference(model.forbidden_symbols)
        for i in range(length):
            mask = constraints.positional.get(i)
            allowed = ordinary
            if i in overrides:
                allowed = ordinary.union(model.forbidden_symbols & overrides[i])
            if callable(mask):
                allowed = frozenset(x for x in allowed if mask(x))
            elif mask is not None:
                allowed = allowed.intersection(mask)
            self.masks.append(allowed)
        self.transitions: dict[_Product, tuple[_Transition, ...]] = {}
        if self.acceptor is None:
            # Contiguous log doubles keep prefix-independent plans compact.
            self.log_betas = [array("d") for _ in range(length + 1)]
            self.log_betas[-1] = array("d", [0.0]) * len(self.graph.ids)
            if policy.mode == "fixed":
                self._fixed_positional()
            else:
                for i in range(length - 1, -1, -1):
                    for state in range(len(self.graph.ids)):
                        self.log_betas[i].append(self._mass(state, self._future(i, state)))
        else:
            self.log_betas = [{} for _ in range(length + 1)]
        # The Continuator adapter estimates positional cache sizes by reading
        # the width of each table. There is only one shared table here.
        self.backwards = {0: self.log_betas}

    def _fixed_positional(self):
        # All orders emitting x share its destination. Marginalize the fixed
        # prior once per context, retaining the joint options for sampling.
        rows = []
        for state, targets in enumerate(self.graph.targets):
            groups = {}
            for opt in self._decisions(state, None):
                groups.setdefault(opt.symbol, []).append(opt.log_prior)
            rows.append(tuple((x, targets[x], log_sum(p)) for x, p in groups.items()))
        for i in range(self.length - 1, -1, -1):
            allowed = self.masks[i]
            child = self.log_betas[i + 1]
            current = self.log_betas[i]
            for row in rows:
                current.append(
                    log_sum(
                        prior + child[d]
                        for x, d, prior in row
                        if x in allowed and child[d] != NEG_INF
                    )
                )

    def _options(self, state, future):
        viable = frozenset(future) if self.policy.mode == "local" else None
        return self._decisions(state, viable)

    def _mass(self, state, future):
        if not future:
            return NEG_INF
        return log_sum(
            opt.log_prior + future[opt.symbol]
            for opt in self._options(state, future)
            if opt.symbol in future
        )

    def _transitions(self, key: _Product) -> tuple[_Transition, ...]:
        if key not in self.transitions:
            state, q = key
            edges = []
            for x, dest in self.graph.targets[state].items():
                q2 = self.acceptor.next_state(q, x)
                if q2 is not None:
                    w = transition_weight(self.acceptor, q, x)
                    if w > 0:
                        edges.append((x, (dest, q2), math.log(w)))
            self.transitions[key] = tuple(edges)
        return self.transitions[key]

    def _future(self, i, key):
        allowed = self.masks[i]
        child = self.log_betas[i + 1]
        if self.acceptor is None:
            return {
                x: child[d]
                for x, d in self.graph.targets[key].items()
                if x in allowed and child[d] != NEG_INF
            }
        return {
            x: w + child[d]
            for x, d, w in self._transitions(key)
            if x in allowed and child[d] != NEG_INF
        }

    def _prepare_product(self, start: _Product):
        # Expand only missing reachable (time, context, DFA) cells. Rebinding
        # a prefix shares solved subproblems and requires no Python recursion.
        if start in self.log_betas[0]:
            return
        layers = [{start}]
        for i, mask in enumerate(self.masks):
            known = self.log_betas[i + 1]
            layers.append(
                {
                    d
                    for key in layers[-1]
                    for x, d, _ in self._transitions(key)
                    if x in mask and d not in known
                }
            )
        for key in layers.pop():
            self.log_betas[-1][key] = 0.0 if self.acceptor.is_accepting(key[1]) else NEG_INF
        while layers:
            i = len(layers) - 1
            for key in layers.pop():
                self.log_betas[i][key] = self._mass(key[0], self._future(i, key))

    def for_prefix(
        self, prefix: Sequence[Symbol], *, start_acceptor_state=None
    ) -> SharedBackoffResult:
        if not prefix:
            raise ValueError("shared backoff requires a non-empty prefix")
        start = self.graph.state(prefix)
        if self.acceptor is not None:
            q = self.acceptor.start_state if start_acceptor_state is None else start_acceptor_state
            start = (start, q)
            self._prepare_product(start)
        elif start_acceptor_state is not None:
            raise ValueError("start_acceptor_state requires a regular acceptor")
        return SharedBackoffResult(self, tuple(prefix), start)

    def with_soft_acceptor(self, acceptor: DFA, *, prefix, start_acceptor_state=None):
        q = acceptor.start_state if start_acceptor_state is None else start_acceptor_state
        if self.acceptor is not None:
            q = (self.acceptor.start_state, q)
            acceptor = all_of(self.acceptor, acceptor)
        plan = SharedBackoffPlan(
            self.model,
            CompiledConstraints(dict(enumerate(self.masks)), acceptor),
            length=self.length,
            policy=self.policy,
            allowed_forbidden_symbols={
                i: mask & self.model.forbidden_symbols for i, mask in enumerate(self.masks)
            },
        )
        return plan.for_prefix(prefix, start_acceptor_state=q)


class SharedBackoffResult:
    """Prefix-bound joint posterior over emitted symbols and selected orders."""

    def __init__(self, plan: SharedBackoffPlan, prefix: Context, start):
        self.plan = plan
        self.prefix = prefix
        self.start = start
        self.model = plan.model
        self.policy = plan.policy
        self.length = plan.length
        self.log_partition_function = plan.log_betas[0][start]

    @property
    def partition_function(self):
        """For local selection this normalizer is specific to the constraint."""
        return mass_from_log(self.log_partition_function)

    @property
    def success_mass(self):
        return float(self.log_partition_function != NEG_INF)

    def _choices(self, i, key):
        plan = self.plan
        state = key if plan.acceptor is None else key[0]
        future = plan._future(i, key)
        options = [
            (opt, opt.log_prior + future[opt.symbol])
            for opt in plan._options(state, future)
            if opt.symbol in future
        ]
        return options, future

    def start_log_order_masses(self):
        if not self.length:
            return ()
        options, _ = self._choices(0, self.start)
        return tuple(
            (k, log_sum(w for opt, w in options if opt.order == k))
            for k in range(1, min(len(self.prefix), self.model.max_order) + 1)
        )

    def start_order_masses(self):
        return tuple((k, mass_from_log(w)) for k, w in self.start_log_order_masses())

    def _next(self, key, symbol):
        if self.plan.acceptor is None:
            return self.plan.graph.targets[key][symbol]
        return next(d for x, d, _ in self.plan.transitions[key] if x == symbol)

    def log_conditional_probability(self, sequence, *, orders=None):
        """Marginalize the order trace unless a specific one is supplied."""
        if len(sequence) != self.length or (orders is not None and len(orders) != self.length):
            raise ValueError("sequence and orders must match the BP horizon")
        if not self.success_mass:
            return NEG_INF
        key = self.start
        value = 0.0
        for i, x in enumerate(sequence):
            options, _ = self._choices(i, key)
            mass = log_sum(
                w
                for opt, w in options
                if opt.symbol == x and (orders is None or orders[i] == opt.order)
            )
            if mass == NEG_INF:
                return NEG_INF
            value += mass - self.plan.log_betas[i][key]
            key = self._next(key, x)
        return value

    def conditional_probability(self, sequence, *, orders=None):
        return mass_from_log(self.log_conditional_probability(sequence, orders=orders))

    def _sample(self, rng, trace):
        if not self.success_mass:
            raise ValueError("No context path satisfies the constraints under shared backoff.")
        generator = _coerce_rng(rng)
        key = self.start
        output, records = [], []
        for i in range(self.length):
            options, future = self._choices(i, key)
            weights = relative_weights([w for _, w in options])
            opt = generator.choices(options, weights=weights, k=1)[0][0]
            if trace:
                state = key if self.plan.acceptor is None else key[0]
                counts = [
                    (k, sum(x in future for x in row)) for k, row in self.plan.graph.rows[state]
                ]
                records.append(
                    OrderSampleStep(
                        position=i,
                        symbol=opt.symbol,
                        order=opt.order,
                        context=self.plan.graph.contexts[state][-opt.order :],
                        policy=self.policy.policy_name,
                        candidate_orders=tuple(k for k, n in counts if n),
                        candidate_counts=tuple(n for _, n in counts if n),
                        skipped_orders=opt.skipped,
                        skipped_symbol=opt.skipped_symbol,
                        accepted_singleton=opt.singleton,
                        suppressed_skipped_symbol=opt.suppressed,
                        escaped_orders=opt.escaped,
                    )
                )
            else:
                records.append(opt.order)
            output.append(opt.symbol)
            key = self._next(key, opt.symbol)
        return tuple(output), tuple(records)

    def sample_with_trace(self, *, rng: random.Random | int | None = None):
        return self._sample(rng, True)

    def sample_with_orders(self, *, rng: random.Random | int | None = None):
        return self._sample(rng, False)

    def sample(self, *, rng: random.Random | int | None = None):
        return self.sample_with_orders(rng=rng)[0]

    def sample_many_with_orders(self, count: int, *, rng: random.Random | int | None = None):
        generator = _coerce_rng(rng)
        return [self.sample_with_orders(rng=generator) for _ in range(count)]
