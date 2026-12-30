# Library Usage Guide

`vo_regular_bp` is meant to be imported by other projects through the top-level
package:

```python
from vo_regular_bp import (
    ContextGraph,
    ConstraintSet,
    DEFAULT_CONTINUATOR_POLICY,
    OrderStackModel,
    analyze_policy_cycles,
    analyze_stream_support,
    most_probable_sequence,
    prepare_constrained_order_stack,
    prepare_constrained_order_stack_plan,
    prepare_stream_constraints,
    prepare_until_order_stack,
    run_bp,
)
```

The public surface is project-agnostic. Symbols may be pitches, tokens, tuples,
or any other hashable values. Projects with richer event objects can use
`EventCodec` or the Continuator-shaped facade to encode events at the boundary.

## Backends

Use `run_bp(graph, acceptor, length=...)` for partition computation and
conditional sampling from a generic context graph. Use
`most_probable_sequence(graph, acceptor, length=...)` to optimize the same
fixed-horizon model. Its result reports the sequence, unnormalized log-weight,
and feasibility; see the [optimization contract](#most-probable-sequence) below.

Use `prepare_constrained_order_stack(...)` when you already have an
`OrderStackModel`. It compiles constraints, runs the backward pass once, and
returns a reusable `ConstrainedOrderStackBackend`.

Use `prepare_constrained_order_stack_plan(...)` when the same
`model + length + constraints` will be reused with several prefixes. The plan is
prefix-independent; call `plan.for_prefix(prefix)` to get the ordinary
`ConstrainedOrderStackBackend` for that prefix. Existing prefix-taking APIs are
kept as convenience wrappers, so callers can adopt plans only where repeated
prefixes make caching worthwhile.

Use `prepare_constrained_order_stack_from_sequences(...)` when your training
material is already a sequence of hashable symbols.

Use `prepare_constrained_order_stack_plan_from_sequences(...)` for the same
sequence-building convenience without binding a prefix yet.

Use `prepare_until_order_stack(...)` when you want a variable-length generated
suffix that stops at the first generated symbol matching a stop constraint.
The prefix is conditioning context only and is not included in the returned
suffix. `stop` can be one symbol, an iterable/set of symbols, or a predicate
`stop(symbol) -> bool`. `prepare_until_end_order_stack(..., end_symbol=...)`
is the convenience form for learned END/sentinel stops.

Use `prepare_constrained_order_stack_from_events(...)` when your project keeps
rich event objects and needs explicit encode/decode functions.

Use `prepare_continuation_backend(...)` when integrating with a Continuator-like
project vocabulary. This facade is still dependency-free and does not import a
Continuator package.

Use `prepare_continuation_plan(...)` for Continuator-like integrations that make
many repeated calls with different prefixes but the same training material,
horizon, and constraints. Both Continuator entry points use
`DEFAULT_CONTINUATOR_POLICY`, a fixed source with a 2% multi-successor escape
prior. See [the Continuator API](shared_backoff.md#continuator-api) for
overrides, graph minimization, trace inspection and migration.

For the lower-level exact product-BP engine, use `ContextGraph`, DFA helpers,
and `run_bp(...)`.

## Exact counting

`count_accepted(acceptor, length=..., alphabet=...)` returns a Python integer
for the number of accepted sequences of exactly that length. It builds only
reachable DFA states and retains integer suffix counts by layer. The alphabet
defaults to `acceptor.alphabet`. Supply one explicitly if the acceptor has none.
`start_acceptor_state` optionally selects the state before the first symbol.
For length zero, the count is one if the chosen state accepts the empty sequence
and zero otherwise.

```python
from vo_regular_bp import (
    count_accepted, forbidden_substring_acceptor, iter_accepted, sample_accepted,
)

alphabet = ("a", "b")
acceptor = forbidden_substring_acceptor([("b", "b")], alphabet=alphabet)
assert count_accepted(acceptor, length=2) == 3
assert list(iter_accepted(acceptor, length=2, alphabet=alphabet, limit=2)) == [
    ("a", "a"), ("a", "b"),
]
draw = sample_accepted(acceptor, length=2, alphabet=alphabet, rng=42)
```

Pass `{symbol: multiplicity}` when a symbol stands for several interchangeable
symbols. Multiplicities are positive integers. Counting and sampling include all
represented sequences, while sampling returns their class symbols. Enumeration
yields each class sequence once. Ordered inputs use their supplied order, and
sets use a deterministic symbol sort. For custom symbols, pass an ordered
alphabet to specify the order directly. Sampling accepts an integer seed or a
`random.Random` instance and raises `ValueError` if no sequence is accepted.

Counting, sampling, and enumeration treat positive DFA weights as one legal
transition and zero as a ban. Explicit DFA weights in these APIs must be integers
or `Fraction` values.

For weighted context models, `run_bp_exact` returns an `ExactProductBPResult`
with exact `partition_function` and per-layer `betas` indexed by
`(context_state, acceptor_state)`. Both context probabilities and DFA weights
must be supplied as `int` or `fractions.Fraction`. A float in a reached context
row or on a legal DFA transition raises `TypeError`. Pass rational probabilities
directly to `ContextGraph.from_probabilities` or through `Edge` values when
constructing a `ContextGraph`.

```python
from fractions import Fraction
from vo_regular_bp import ContextGraph, positional_acceptor, run_bp_exact

graph = ContextGraph.from_probabilities({(): {"a": Fraction(1, 3), "b": Fraction(2, 3)}})
acceptor = positional_acceptor(2, {0: "a"})
assert run_bp_exact(graph, acceptor, length=2).partition_function == Fraction(1, 3)
```

## Most Probable Sequence

The public fixed-horizon optimization API is:

```python
from vo_regular_bp import MostProbableSequenceResult, most_probable_sequence

best = most_probable_sequence(
    graph, acceptor, length=length,
    start_context=None, start_acceptor_state=None,
)
```

It returns an immutable `MostProbableSequenceResult`:

| Field | Feasible model | Infeasible model |
| --- | --- | --- |
| `sequence` | Tuple of exactly `length` symbols | `None` |
| `log_weight` | Unnormalized natural-log path weight | `-math.inf` |
| `feasible` | `True` | `False` |

For a Snarky adapter, this is a maximization operation over the same weighted
model as `run_bp`, with no random seed or partition normalization. Its objective
is the product of source edge probabilities and acceptor transition weights.
The existing generic model has unit initial weight and terminal weight one for
accepting states, zero otherwise; it has no separate initial/terminal weight
hooks. Start overrides select the state immediately before the first emission.
They do not consume or score a prefix. At length zero, acceptance of that start
acceptor state determines feasibility, and the empty product has log weight zero.
For positive accepted mass, conditioning divides every candidate weight by the
same constant and therefore preserves the optimum.

Supported sources are `ContextGraph` (first-order or variable-order, including
`from_backoff_sequences`) and `LazyBackoffContextModel`. Structural sources
implementing `start_state` and `outgoing(context)` with ordinary `Edge` rows
also work. They must obey the same deterministic, finite, nonnegative probability
contract as a validated `ContextGraph`: at most one edge per symbol per context,
normalized nonempty rows, and stable transitions throughout a call. Acceptor
transitions must likewise be deterministic and stable; missing transitions
reject, missing `transition_weight` means one, and zero weight forbids an edge.
Negative or nonfinite acceptor weights raise `ValueError`, as in BP. Horizon
length must be a nonnegative integer; negative lengths raise `ValueError`.

Positional restrictions use `positional_acceptor`; combine them with regular
constraints using `all_of`, exactly as for generic BP. Weighted acceptors,
including weights greater than one, use their existing multiplicative semantics.
Explicit backoff mixtures already marginalize order contributions into each
edge probability. The operation optimizes emitted sequences under that mixture;
`order_weights` metadata does not add another factor to the objective.

The implementation builds only horizon-reachable product rows, caches each
product-state row, and never scans all source or acceptor states. Lazy sources
remain lazy; terminal-layer outgoing rows are not requested. Max-plus DP with
backpointers takes time linear in the time-indexed reachable states and edges,
apart from source/acceptor callback costs. Memory holds the sparse layered
product, shared transition rows, backpointers, and two score layers. It performs
neither complete-word enumeration nor partition computation. An optimization
call is independent of a previous BP result; no reusable optimization plan is
provided yet.

Ties use the first outgoing edge with the largest **computed** score, recursively
at each position. This is the existing graph/sampler row order (usually mapping
insertion order), not sorted symbol order. It works with noncomparable hashable
symbols and is independent of product-state set iteration. Reordering source
rows can change which tied optimum is returned. Custom or transformed sources
must preserve row ordering if identical tie results are required.

Arithmetic uses Python floats and `math.log` separately on each positive source
and acceptor factor, then adds log scores backwards. It never multiplies those
two factors or full path weights before taking logs, so even subnormal positive
inputs retain support. Logs and additions still round: distinct real weights
can become computed ties or be misordered, and mathematically equal products
can have unequal computed scores. No comparison tolerance is applied. This is
exhaustive dynamic programming over the reachable product, but not an exact-real
or rational optimality certificate. A Snarky adapter must expose that limitation
and treat `log_weight` as an approximate unnormalized score, not a probability
or a certified bound. Values already rounded to zero upstream cannot be recovered;
for example, `all_of` multiplies component acceptor weights in ordinary floating
point before this operation sees them. Overflow in such upstream weights is
rejected by the existing weight validator.

The separate `OrderStackModel`, `FixedOrderContextGraph`, prepared order-stack
backends, Continuator/event facades, and first-hit variable-length APIs are not
accepted by this operation. Their policy may select or randomize orders using
future feasibility, suppress symbols, or select a length. Those decisions define
a different distribution from one fixed context graph. In particular, maximizing
a latent order path would not generally maximize the marginal probability of
an emitted sequence. Extending these APIs requires an explicit objective and
state representation for the policy distribution. A caller may explicitly model
its intended source as a generic `ContextGraph`; doing so must establish the
desired semantics rather than assume equivalence to an order-stack policy.

Run `python examples/most_probable_sequence.py` for optimization and sampling on
the same model. Its best word is `('b', 'x')` with weight `0.4`, while sampling
also returns `('a', 'x')` and `('a', 'y')`, each with weight `0.3`. Greedy selection
from conditional sampling weights chooses `a` first because its *total* suffix
mass is `0.6`, and consequently misses the best complete word.

## Online Learning and Continuator Integration

Keep one symbolic model between phrases. `with_sequences(...)` returns a new
snapshot with added phrase counts; it never mutates the original model or its
prepared plans. Phrase boundaries, duplicate multiplicities, and START/END
padding match rebuilding from the complete phrase memory.

```python
model = OrderStackModel.from_sequences(
    phrase_memory, max_order=4, start_symbol=START, end_symbol=END,
)

# After receiving a phrase (encode events to stable hashable symbols first):
phrase_memory.append(new_symbolic_phrase)
model = model.with_sequences([new_symbolic_phrase])
plan_cache.clear()
backend_cache.clear()

# On the next request, prepare with the new model, then cache as usual:
plan = prepare_constrained_order_stack_plan(
    model, constraints, length=64, policy=DEFAULT_CONTINUATOR_POLICY,
)
sample = plan.for_prefix(prefix_symbols).sample(rng=123)
```

`with_sequences` counts only the supplied phrases, copies the count dictionary,
and copies only changed count rows. It remembers padding from `from_sequences`;
for a model built directly from a count mapping, additions have no automatic
padding. Never modify public `counts`, graph rows, or transforms in place:
unchanged rows are shared between snapshots. Retain phrase memory separately
for persistence and independent rebuild checks.

Compiled ordinary graphs are reused lazily. Context IDs remain stable on the
reuse path; rows whose effective count suffix changes are replaced. A new
longer suffix can remove backoff transitions and orphan closure states; that
order then uses full graph construction automatically. Minimized graphs are
always recomputed. `model.with_sequences(phrases, reuse_graphs=False)` forces
full graph construction; `OrderStackModel.from_sequences(phrase_memory, ...)`
remains the independent full-count/full-graph reference.

Every preparation on the new snapshot has fresh backward messages, regular
transition tables and sampling candidates. Old plans intentionally remain valid
for their old snapshot. Continuator must clear its own plan/backend caches (or
key them by model identity plus request parameters) after assigning the updated
model. Release old backends to reclaim old inference memory. Multiple updates
before generation coalesce changed contexts without retaining prior models.

`VirtualAugmentedOrderStackModel.with_sequences(...)` updates base counts and
returns a fresh virtual wrapper. All transformed count/context/graph caches are
rebuilt; transformed graph reuse is deliberately deferred. Reuse the wrapper
between generations as before. Rebuild the entire model if order, encoding,
sentinels or transforms change, or when removing/replacing learned phrases.

The event/Continuator convenience facades that take all training events continue
to rebuild. For online use, keep the encoded `OrderStackModel` and use the
model-taking preparation APIs above, decoding sampled symbols through the
application's current event decoder. Update the decoder when learning new
symbols. Generation and BP remain entirely in this library.

Measurements, reproduction commands and the incremental-BP assessment are in
the [online-learning report](../reports/online_learning_2026_10_20.md).

## Cache Lifetime and Numerical Range

Treat a prepared plan's training model, transforms, positional predicates, and
acceptors as immutable. For changing soft weights, use the support-plan API to
obtain fresh regular messages. A regular plan shares its DFA-symbol transition
cache across source orders. Each order retains at most 65,536 transition-cache
entries (an empty row costs one entry); additional rows are evaluated without
being retained. Beta messages and sampled candidate sets remain reusable.
Diagnostics expose `regular_transition_cache_entries` and
`regular_transition_cache_skipped_rows`; `regular_transition_rows` counts
currently retained rows, not all rows ever evaluated.

Virtual models now share lazy source graphs across prefixes and horizons, with
stable context IDs. `virtual_model.clear_caches()` releases model-owned compiled
views. Existing plans keep their graph references and remain usable; discard
those plans too when their memory is no longer needed.

`sample()` avoids order-output allocation. For the exact built-in
`LongestFeasiblePolicy`, non-trace sampling also avoids decision metadata and
stops evaluating orders at the first feasible one. Custom policies and traces
retain the full candidate interface. Consequently, requesting a trace for the
first time can perform work that sequence-only sampling did not need.

Product and positional BP results expose `log_partition_function` and
`log_conditional_probability(sequence)`. Ordinary float masses may round to
zero or infinity outside their representable range; use logarithmic values to
distinguish underflow from an impossible language (`-inf`). Sampling uses stable
relative weights when message arithmetic approaches those limits. Order-stack
results expose `start_log_order_masses()`, also available in backend diagnostics.
Long regular horizons use an iterative log-space evaluator without changing the
process-wide recursion limit. Short ordinary queries retain the fast recurrence.
Individual transition weights must still be finite; values already underflowed
inside a caller's weight function cannot be recovered by BP.

For first-hit generation with `constraints=None`, candidate lengths share suffix
views of one backward table. Additional constraints use the generic per-length
backend. The same length-selection policy is preserved. If absolute length
masses are outside float range, `length_weights` contains proportional rescaled
weights instead; feasible lengths remain available.

Full lifecycle timings, memory measurements, and limitations are recorded in
[`reports/implementation_results_2026_09_07.md`](../reports/implementation_results_2026_09_07.md).

## Constraint Semantics

All high-level constraints are fixed-horizon constraints over the generated
suffix only. Positions are zero-based in the generated sequence, not in the
training corpus and not in `prefix + generated`.

`positional` constraints are per-time symbol masks or predicates. They do not
inflate the regular DFA state; the backend applies them directly at the relevant
time step.

`forbidden_substrings` are regular constraints over generated substrings. The
compiler uses a dense finite-alphabet forbidden-substring DFA by default. This
is the library form of the paper's MAXORDER copied n-gram constraint.

`regular_acceptors` are caller-supplied deterministic acceptors. A transition
returning `None` rejects the emitted symbol from the current acceptor state.
Acceptors may also implement `transition_weight(state, symbol) -> float` to add
soft multiplicative transition weights. The default weight is `1.0`, and a
weight of `0.0` rejects the transition. Multiple regular constraints are
intersected exactly, multiplying their transition weights.

For example, an adaptive repetition penalty can be represented by a DFA whose
state tracks recent symbols and whose `transition_weight(...)` returns
`exp(-lambda * repetition_cost)`. For a fixed BP run these weights are treated
as ordinary edge potentials, so beta messages and sampling use the same
normalized distribution.

`meter` is a finite per-position class pattern. It is useful for constraints
such as strong/weak beats, stress classes, or symbolic duration classes.

`cumulative_meter` tracks an integer cumulative cost such as duration. It can
enforce a final accepted total, a maximum total, and optional predicates at each
step.

For note symbols such as `(pitch, duration)`, an exact generated duration of
32 over a fixed eight-note horizon can be expressed as:

```python
from vo_regular_bp import duration_total_constraint, prepare_continuation_backend

backend = prepare_continuation_backend(
    [training_notes],
    prefix=prefix_notes,
    horizon=8,
    max_order=3,
    constraints=duration_total_constraint(
        32,
        horizon=8,
        symbol_to_duration=lambda symbol: symbol[1],
    ),
    event_to_symbol=lambda note: (note.pitch, note.duration),
)

generated = backend.sample_events_with_orders(rng=0)
assert sum(note.duration for note in generated.events) == 32
```

This is a regular/cumulative constraint, so the backend uses the regular
order-stack path. It remains exact: no beam search or rejection sampling is
involved. See `examples/duration_total_order_stack_backend.py` for a complete
small example.

For variable musical length inside a fixed BP horizon, use explicit PAD
symbols. PAD has zero duration, may appear only after the target duration has
been reached, and is absorbing:

```python
from vo_regular_bp import (
    append_padding,
    padded_duration_total_constraint,
    prepare_continuation_backend,
)

PAD = Note(-1, 0)

def encode(note):
    return "<PAD>" if note == PAD else (note.pitch, note.duration)

backend = prepare_continuation_backend(
    append_padding([training_phrase], pad_symbol=PAD, pad_count=max_order + 1),
    prefix=prefix_notes,
    horizon=16,
    max_order=max_order,
    constraints=padded_duration_total_constraint(
        32,
        horizon=16,
        pad_symbol="<PAD>",
        symbol_to_duration=lambda symbol: symbol[1],
    ),
    event_to_symbol=encode,
)
```

Appending at least `max_order + 1` PAD events gives the order-stack model PAD
self-loops at every fixed order. The cumulative constraint then guarantees that
all generated real notes sum to the requested total and every following symbol
is PAD. See `examples/padded_duration_order_stack_backend.py`.

This is exact for the padded fixed-horizon model. Its probabilities include the
model probability of entering PAD from the last real context. That is usually
appropriate when PAD marks learned phrase/bar endings. If a project wants
length-neutral probabilities after marginalizing over possible stop lengths, it
should use a dedicated first-hit cumulative-duration backend rather than
treating PAD as an ordinary learned symbol.

## Prefix-Independent Plans

Prefix-independent plans separate reusable constrained preparation from the
prefix-dependent sampling start:

```python
plan = prepare_constrained_order_stack_plan(
    model,
    constraints,
    length=8,
)

backend = plan.for_prefix(prefix)
generated = backend.sample_with_orders(rng=0)
```

For positional-only constraints, the fixed-order backward tables are prepared for
all graph states up front. For regular constraints, the plan owns shared lazy beta
caches keyed by time, context state, and DFA state. Calling `for_prefix(...)`
warms the messages reachable from that prefix; later prefixes reuse any
overlapping entries. This avoids rebuilding graph/constraint/backward objects
when an external project repeatedly asks for continuations under the same model,
horizon, and constraints.

`prepare_until_order_stack(...)` composes the caller's `ConstraintSet` with
first-hit positional masks for each candidate length: positions before the
final one must not satisfy `stop`, and the final position must satisfy `stop`.
Conflicting caller constraints simply make that length infeasible. The prepared
backend exposes `sample(...)`, `sample_with_orders(...)`,
`sample_with_trace(...)`, `sample_many(...)`, `diagnostics`, and
`feasible_lengths`. Feasible lengths are weighted by the sum of positive
start-order masses reported by their fixed-length backend. Logarithmic masses
preserve feasible lengths when ordinary float masses underflow; `length_weights`
then contains proportional rescaled weights. With `constraints=None`, the
per-length backends share one backward table through suffix views. Additional
constraints, including an explicit empty `ConstraintSet`, use the general
per-length path.

Learned START/END sentinels remain forbidden in ordinary unconstrained
fixed-length generation. First-hit generation allows a forbidden stop symbol
only at the explicit final stop position, so
`prepare_until_end_order_stack(...)` can emit END without changing the default
fixed-length behavior.

## Rolling generation and forced cycles

For ongoing generation, bind a regular plan, draw one symbol with
`result.sample_next(rng=rng)`, advance the DFA and history once, then bind
the plan again. The DFA state passed to `for_prefix` already accounts for
any primer you want constrained.

Use `prepared = prepare_stream_constraints(model, dfa, prefix=history)`
for structural diagnosis. Add `prevent_forced_cycles=True` to exclude
entrances to forced regions. `prepared.prepare_plan(length=6)` binds the
effective DFA and start state. Call `analyze_policy_cycles(plan, prefix=history)`
separately to inspect the plan's rolling support. For an explicit labelled
graph, use `analyze_stream_support(edges)` directly. The
[stream API reference](stream_cycles.md#public-api) covers reports, errors
and limits. The [example](stream_cycles.md#use) shows the complete loop.

## Source Compression

Exact source minimization is optional and semantics-preserving. Use it when you
want a read-only quotient of the source graph:

```python
from vo_regular_bp import exact_context_graph_quotient_stats, minimize_context_graph

stats = exact_context_graph_quotient_stats(graph)
minimized = minimize_context_graph(graph)
```

For order-stack backends, pass `minimize_source_graphs=True` to preparation
functions. This minimizes the fixed-order source graphs before BP while keeping
the training/count model unchanged. BP remains exact with respect to the same
source model.

Approximate source-state merging is experimental and explicit:

```python
from vo_regular_bp.experimental import alergia_merge, alergia_metadata

merged = alergia_merge(
    graph,
    alpha=0.01,
    min_support=10,
    recursive=True,
    transition_projection=lambda state, symbol, edge: (
        symbol - state[-1]
        if state and isinstance(state[-1], int) and isinstance(symbol, int)
        else symbol
    ),
)
metadata = alergia_metadata(merged)
```

This ALERGIA-like merge compares continuation distributions with a Hoeffding
compatibility test and recursively checks successor states when requested. It
changes the source model, but the returned object is a normal `ContextGraph`, so
regular BP remains exact for the merged model. Approximate merging is not a
constrained-product quotient and is never enabled by default.

By default, compatibility compares raw symbols. Pass `symbol_projection` when a
client wants to compare emitted symbols through a feature map. Pass
`transition_projection(state, symbol, edge)` when similarity depends on the
source context and transition, such as relative motion. If both are supplied,
`transition_projection` takes precedence. The merged graph still emits concrete
symbols; projections only control the compatibility test and recursive
successor matching.

Within one `alergia_merge(...)` call, projected continuation counts, dominant
projected successor labels, and recursive pair-compatibility decisions are
cached. Active merge classes and their members are tracked incrementally instead
of being reconstructed by scanning all source states during every candidate
comparison. This is most useful when ALERGIA considers many candidate classes,
whether because a projection makes states compatible enough to require
recursive checks or because many pairs are rejected cheaply. It preserves the
same merge criterion and metadata as the uncached implementation.

For quick compression diagnostics, use:

```bash
python scripts/diagnose_source_merging.py data/bach_prelude_c_major_pitches.txt \
  --max-order 6 \
  --projection interval \
  --alpha 0.01 \
  --min-support 10
```

The script reports raw source size, exact-minimized size, ALERGIA-merged size,
edge counts, compression ratios, projection kind, and optional held-out average
log probability.

For Continuator-style order stacks, use the experimental wrapper before calling
the normal backend:

```python
from vo_regular_bp import ConstraintSet, prepare_constrained_order_stack
from vo_regular_bp.experimental import (
    alergia_merge_order_stack_model,
    alergia_metadata,
)

abstract_model = alergia_merge_order_stack_model(
    model,
    alpha=0.01,
    min_support=10,
    recursive=True,
    transition_projection=lambda state, symbol, edge: (
        symbol - state[-1]
        if state and isinstance(state[-1], int) and isinstance(symbol, int)
        else symbol
    ),
)

backend = prepare_constrained_order_stack(
    abstract_model,
    ConstraintSet(positional={7: final_symbols}),
    length=8,
    prefix=prefix,
)
metadata = alergia_metadata(abstract_model)
```

`alergia_merge_order_stack_model(...)` materializes and merges each fixed-order
source graph independently. It returns a model-like wrapper that exposes
`compile_graph(order)`, so existing positional and regular order-stack
preparation functions can use it without a special sampling path. Prefix
aliases from original contexts are preserved, which means ordinary prefixes
still resolve to the merged representative state. Trace objects and sampled
order labels keep their existing shape, but they describe the merged source
model rather than the literal training model.

For lower-level experiments, `alergia_merge_fixed_order_graph(...)` applies the
same operation to one materialized fixed-order graph. Supplying
`continuation_counts` is recommended when `min_support` should reflect training
support rather than normalized probabilities; `alergia_merge_order_stack_model`
does this automatically for ordinary `OrderStackModel` instances.

The per-order metadata reports raw and merged state/edge counts, class members,
destination conflicts, edge-order conflicts, projection kind, and merge time.
This is intended for abstraction experiments; it is not exact source
minimization and is not enabled by default.

## Exactness Notes

`run_bp(...)` samples exactly from one probabilistic context graph conditioned
on the supplied regular language.

The general order-stack backend defaults to a sequential generation policy over
separate fixed-order graphs. It computes exact feasible future mass for each
order and samples exactly from the distribution induced by the chosen
`OrderPolicy`. It should not be described as conditioning one single stochastic
source unless the caller has explicitly made that modeling choice.

The [shared backoff policies](shared_backoff.md) use a single suffix state.
Fixed mode conditions the learned singleton and escape decisions on acceptance.
The two Continuator helpers default to this mode. Local mode
also uses the constraint to decide which rows are singletons and which are
unusable. Both expose posterior probabilities of sequences and order traces.

No high-level backend uses beam search, heuristic pruning, or approximate
filtering.

## Examples

- [`examples/stream_cycles.py`](../examples/stream_cycles.py) compares
  structural and policy cycles, preserves a finite tail and rolls a shared plan.
- `examples/most_probable_sequence.py`: optimize and sample one fixed-horizon
  context graph with the same positional acceptor.
- `examples/online_learning_backend.py`: immutable phrase additions, fresh
  constrained inference, and first-hit END generation.
- `examples/symbolic_order_stack_backend.py`: plain symbolic sequence backend
  with final pitch-class and MAXORDER constraints.
- `examples/until_order_stack_backend.py`: variable-length first-hit
  continuation, including learned END/sentinel generation.
- `examples/event_order_stack_backend.py`: rich event objects encoded through
  `EventCodec`, with pitch-class and meter constraints.
- `examples/continuator_style_backend.py`: Continuator-shaped facade with final
  pitch class, total duration, and meter-cycle constraints.
- `examples/duration_total_order_stack_backend.py`: note events encoded as
  `(pitch, duration)` symbols with exact total generated duration.
- `examples/padded_duration_order_stack_backend.py`: variable musical length
  in a fixed horizon using zero-duration absorbing PAD symbols.

The accompanying paper was **accepted to the NeurIPS 2026 main track**; see the
[paper and citation](../README.md#paper). Its experiments are kept separately
under [`paper/variable_order_regular_bp/`](../paper/variable_order_regular_bp/).
Compatibility wrappers remain under `scripts/` for the existing evaluation
commands.
