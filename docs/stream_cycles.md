# Forced cycles in rolling generation

An application may keep drawing one symbol with a fixed lookahead. Two
questions matter. Does the model with its hard constraint leave a way to
avoid eventual repetition? Does the chosen order policy still offer that
way out? A finite BP request advances time on each edge. To answer these
questions we need stationary graphs across requests.

## Public API

Import these names from `vo_regular_bp`. Each analysis runs only on request.

| Call | Result |
|---|---|
| `analyze_stream_support(edges)` | A `StreamSupport` snapshot of all vertices in a labelled graph. |
| `prepare_stream_constraints(model, acceptor, *, prefix, start_acceptor_state=…, prevent_forced_cycles=False, max_states=None)` | `StreamConstraints` with the original structural `analysis` and effective BP binding. |
| `prepared.prepare_plan(*, length, policy=None, minimize_source_graphs=False)` | A fresh `RegularOrderStackBPPlan` using the prepared model, acceptor and starting state. |
| `analyze_policy_cycles(plan, *, prefix, start_acceptor_state=…, max_states=None)` | A `PolicyCycleReport` with both graphs, next-symbol probabilities and shortest witnesses. |
| `plan.for_prefix(history, start_acceptor_state=q).sample_next(*, rng=None)` | One symbol drawn at the full lookahead. The caller advances history and DFA state. |

`StreamState` is a pair of model context and DFA state. Both reports expose
`initial_state` and `initial_classification`. For any vertex in a graph,
`analysis.classification(vertex)` returns `"keep"`, `"forced"` or
`"finite_only"`. The graph method `analysis.without_forced()` returns a new
dictionary of retained rows, including finite tails.

Prevention raises `StreamInfeasibleError` when the initial state has no
nonperiodic future. Inspect `exc.reason` for `"forced"` or `"finite_only"`.
An invalid binding or exceeded graph limit raises `ValueError`. No partial
report is returned. See [scope and cost](#scope-and-cost) for supported inputs.

## Use

Run `python examples/stream_cycles.py` for a synthetic comparison with
separate timings for structural preparation, policy analysis and sampling.

```python
import random
import vo_regular_bp as bp

rows = ["sa", "ax", "xy", "yx", "sb", "bb", "bc", "cb", "sd", "de"]
model = bp.OrderStackModel.from_sequences(rows, max_order=1)
dfa = bp.true_acceptor()
history = ("s",)
q = dfa.next_state(dfa.start_state, history[0])
assert q is not None

prepared = bp.prepare_stream_constraints(
    model, dfa, prefix=history, start_acceptor_state=q,
    prevent_forced_cycles=True,  # omit for diagnosis alone
)
print(prepared.initial_classification, prepared.analysis.entrances)
plan = prepared.prepare_plan(length=3, policy=bp.SingletonAvoidingBackoffPolicy())
q = plan.start_acceptor_state
report = bp.analyze_policy_cycles(plan, prefix=history)
print(report.initial_classification, report.first_probabilities)
for state in report.structurally_escapable:
    print(state, report.witness(state))

rng = random.Random(7)
for _ in range(20):
    result = plan.for_prefix(history, start_acceptor_state=q)
    symbol = result.sample_next(rng=rng)
    q = prepared.acceptor.next_state(q, symbol)
    assert q is not None
    history = (history + (symbol,))[-model.max_order:]
    print(symbol)
```

The prefix supplies model context. To constrain the primer too, advance
the original DFA over it exactly once, checking for rejection after each
symbol. To constrain only new output, use `dfa.start_state`. A supplied
state is authoritative even when the model truncates a longer primer.
The structural helper defaults to the DFA start. The policy helper defaults
to the plan's start. Both reject an explicit `None` from a failed transition.

A protected DFA starts directly at the effective product state. Use the
returned state with the returned acceptor and the same model snapshot.
Advance it for each committed symbol. Binding checks the last model symbol
and the identity of the protected state. The caller owns the preceding
history. Calling `sample()` instead draws the entire suffix with decreasing
remaining horizons. Only `sample_next()` consumes exactly one decision's
random draws. Rebinding the same plan restores the original horizon.

## Reading the graphs

* **Structural graph G** has vertices `((last_symbol,), q)`. For ordinary
  counts, every positive higher-order continuation also occurs at order one.
  The reachable product uses the unminimized order-one graph, ignores
  forbidden START and END emissions, and follows legal DFA transitions.
  Counts still include forbidden emissions in the original denominators.
* **Policy graph P** has vertices `(history[-K:], q)` with the actual shorter
  history when needed. K is the model's maximum order. Each edge represents
  a positive next decision at position zero of the same horizon H. Dropping
  all but the last symbol projects P onto the corresponding part of G.
  The policy report's `analysis` describes P, and `structural` describes G
  for that plan's effective constraint.

The standalone `analyze_stream_support({state: {label: destination}})`
takes all supplied vertices, including explicit empty rows for sinks.
The adapters supply only reachable vertices. Every `StreamSupport` exposes
the labelled `edges`, strongly connected `components` (SCCs), and these sets.

* `live` can reach a cyclic SCC, including a self-loop. The complement
  `finite_only` has no infinite continuation.
* A member of `branching_components` has a vertex with at least two internal
  labels. Two labels count even when they lead to the same destination.
  Duplicate observations of one label only add mass. `keep` can reach
  a branching component, including by a path of length zero.
* `forced` is Live minus Keep. Every infinite continuation there becomes
  periodic. `forced_cycles` gives the deterministic bottom SCCs after
  ignoring exits to finite-only states. Each set's size is its cycle length.
  The remaining `feeders` include forks between traps and loops with an
  exit to another forced cycle. `entrances` contains labelled triples
  `(source, label, destination)` from Keep to forced.

Check `initial_classification` even with no entrances. An initial state can
already be `"forced"` or `"finite_only"`. The policy report identifies the
`policy`, `horizon`, and one-step `probabilities` at each vertex.
`structurally_escapable` lists forced policy vertices projecting into
structural Keep. A shortest suffix from `witness(vertex)` demonstrates
reachability. Computing the probability of ever entering a trap would also
require accounting for all other paths and repeated visits.

**Why Keep is exact.** On an infinite path in a finite graph, the SCC
eventually stops changing. With no internal branching, staying there forces
a deterministic cycle. In a branching SCC take two walks from a branching
vertex back to itself starting with different labels. Any infinite binary
sequence can choose successive walks. At the first differing choice the
emitted labels differ. These streams are uncountable, while eventually
periodic streams over a finite alphabet are countable. Prepending a finite
path to this vertex proves that Keep is exactly the set admitting at least
one future that is not eventually periodic. This support property places
no bound on waiting time or on the quality of a sample.

## What prevention changes

The structural report always describes the original binding. Diagnosis alone
returns the original acceptor and state. Prevention from Keep with no
reachable forced region does the same, preserving finite probabilities,
traces and seeded draws. Otherwise it removes forced vertices and incident
edges **before** computing backward messages. The regular plan uses the
original source probabilities without renormalizing rows. A forced or
finite-only start raises `StreamInfeasibleError` with `reason` equal to the
classification. Ordinary finite BP remains available.

In the example, `s → a` is the sole entrance to the feeder of `x ↔ y`.
Any finite number of repetitions of `b` remains possible. The path
`s → d → e` also survives. Order-one backward masses from `s` are available
as `dict(result.start_order_masses())[1]`.

| H | Original mass | Protected mass | Protected next probabilities |
|---|---:|---:|---|
| 1 or 2 | 1 | 2/3 | b and d each 1/2 |
| 3 or 7 | 2/3 | 1/3 | b with probability 1 |

Keeping only Keep would incorrectly give mass 1/3 at H = 2. A short
lookahead can still choose a finite path and fail on rebinding. For
indefinite viability, separately require every reachable rolling state
to be live. One option is an additional hard constraint excluding
finite-only successors, followed by rebuilding BP and checking P again.
This changes finite-horizon probabilities and is never applied implicitly.

## When does the policy preserve an escape?

**Proposition.** If the order-one BP row contains at least two distinct
positive labels at one decision, the default `SingletonAvoidingBackoffPolicy()`
gives at least two labels positive probability.

**Proof.** At each eligible order h ≥ 2 a singleton is accepted with
probability 1/(h+1). Follow the branch declining every encountered singleton.
Each decline has positive probability and there are finitely many orders.
The skipped symbol can be suppressed at the next eligible rows. Empty
filtered rows preserve the skip. If any surviving row has two or more
choices, each has positive probability. Otherwise the branch reaches
order one, where suppression and singleton avoidance are disabled. The two
positive choices are available regardless of their relative counts. This
says nothing about retaining a particular exit or its likelihood.

**Conditional corollary.** Assume finite deterministic labelled graphs and
stationary rolling decisions. Every move of P must project to a legal move
of G with the same label. Every live structural successor must have
positive order-one BP weight, and the initial and all reachable policy
states must have infinite continuations. A finite horizon alone does not
establish these hypotheses.

In a closed deterministic cycle of P each vertex then has one output,
since no reachable finite-only branch exists. The proposition excludes
two distinct live structural labels at its projection. The cycle supplies
at least one. Following these unique successors projects the cycle onto
an already forced structural cycle, possibly of shorter period. If
structural prevention removes all reachable forced regions and the
hypotheses hold after rebuilding BP, no reachable forced region remains
in P. Any such region would lead to a deterministic bottom component.

Three examples show the limits. Use separate training strings, K = 2,
no boundary markers and an unrestricted DFA.

* **Hidden safe choice.** With `["axuuuuuu", "axvvvvvv", "xb", "bb", "bc", "cb"]`,
  the default at `ax` selects `u` or `v` equally at order two. Both lead
  to old self-loops. The structural escape via `b` is hidden, so the feeder
  sets differ. Removing the entrances and rebuilding BP makes order one
  active and exposes `b` at both H = 1 and H = 6.
* **Finite exit.** With `["xyxy", "xz", "yz", "zx", "zy", "xyd", "yxd"]`,
  H = 1 gives the default two choices at `xy`, namely `x` and dead-end
  `d`. Only alternation lasts indefinitely. At H = 2 or 6 the dead exit
  has zero future mass. Declining the singleton makes `z` available.
* **Longest feasible.** Remove the last two training strings. At H = 6
  longest feasible forces `xy ↔ yx`, while the default singleton rule
  gives `x` and `z` probabilities 2/3 and 1/3 at `xy`. From `z`, forbidding
  `zxy` and `zyx` with an extra hard DFA, consuming the primer once and
  rebuilding BP removes both entrances. The example verifies the new P.
  Starting inside the old cycle leaves no nonperiodic future under that
  unchanged policy support, even though G is escapable.

## Scope and cost

Use immutable count-based `OrderStackModel` snapshots and stationary,
prefix-closed hard constraints. Supported inputs include `true_acceptor()`,
sparse MAXORDER, sparse and dense forbidden substrings, and explicit
`DFA` tables. For a custom deterministic constraint, supply a finite table
with rejecting transitions omitted. Arbitrary callbacks, custom weights
(including zero), positional masks, terminal requirements, first-hit
generation and padding semantics are outside this adapter. A padding
symbol in plain counts is indistinguishable from an ordinary symbol.
Policy diagnosis supports `LongestFeasiblePolicy()` and default
`SingletonAvoidingBackoffPolicy()` with H > 0. The regular plan defaults
to longest feasible. Request singleton avoidance explicitly.

Structural preparation checks count support, compiles or reuses the
order-one graph and scans outgoing source edges per reachable pair,
including DFA lookup costs. Policy diagnosis recomputes G, shares the
plan's compiled graphs and uses private backward tables shared across
probes. It costs one position-zero BP query per reachable policy vertex,
plus candidate processing and history updates of up to K symbols per
edge. P can be much larger than G. The optional `max_states` limit
applies separately to each explored graph and raises `ValueError` on
overflow. It does not bound the internal BP tables.

For each explicit graph the iterative SCC and reverse-reachability passes
take O(|V| + |E|) time and space under ordinary hash-table assumptions.
No analysis runs automatically during sampling. Recompute after
`with_sequences`, a constraint change or a new binding outside the
prepared product. Rebuild the plan and recheck P after changing support,
policy or horizon. Removing a choice may activate another order.
