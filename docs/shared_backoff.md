# Shared backoff under regular constraints

Use the high-level fixed-horizon order-stack entry points with an ordinary
`OrderStackModel` trained at orders 1 through K. Existing policies still use
the original independent graphs. Both new modes keep a common suffix state,
so emitting via a short row can immediately lead to a long prediction.

```python
import vo_regular_bp as bp

model = bp.OrderStackModel.from_sequences(["ABCDXY", "ABJDEFG", "QQDEFG"], max_order=2)
spec = bp.ConstraintSet(positional={2: {"E"}}, forbidden_substrings=["XX"])
plan = bp.prepare_constrained_order_stack_plan(
    model, spec, length=5, policy=bp.SharedBackoffPolicy("local"),
)
backend = plan.for_prefix("AB")
sequence, trace = backend.sample_with_trace(rng=1)
assert trace[2].symbol == "E"
posterior = backend.result.conditional_probability(sequence)
joint = backend.result.conditional_probability(sequence, orders=[s.order for s in trace])
assert 0 < joint <= posterior
```

## Choosing the rule

| Policy | How it decides to back off | Interpretation |
|---|---|---|
| `SingletonAvoidingBackoffPolicy()` | At each cutoff, look ahead within that graph, then apply singleton skips during sampling | Existing sequential policy |
| `SharedBackoffPolicy("fixed")` | Count learned successors before masks, acceptor and horizon | Condition one fixed stochastic generator on acceptance |
| `SharedBackoffPolicy("local")` | Count successors with a positive shared future, bypass empty rows for free | Normalize a constraint-dependent joint distribution over symbols and order choices |

## Continuator API

`prepare_continuation_backend` and `prepare_continuation_plan` accept
`policy=None` or an explicit policy. With graph minimization off, omitting
the policy selects the immutable `bp.DEFAULT_CONTINUATOR_POLICY`, equal to
`bp.SharedBackoffPolicy("fixed", escape_probability=0.02)`. This changes
seeded outputs. To reproduce earlier runs, pass
`policy=bp.SingletonAvoidingBackoffPolicy()`. The lower-level order-stack
and event entry points retain their previous defaults.

```python
import vo_regular_bp as bp

plan = bp.prepare_continuation_plan(
    ["ABC", "ABJ", "QBE"], max_order=2, horizon=1,
    constraints=bp.ConstraintSet(positional={0: {"E"}}),
)
events = plan.for_prefix("AB")
assert events.sample_events(rng=0) == ("E",)
symbols, trace = events.backend.sample_with_trace(rng=0)
assert trace[0].escaped_orders == (2,)
assert trace[0].skipped_orders == ()
assert abs(events.backend.result.partition_function - 0.02 / 3) < 1e-12
```

The reusable plan encodes the supplied event history in `for_prefix`.
The one-shot helper accepts the same options plus `prefix=`. Both require
a nonempty history. The wrapper's `backend` exposes the underlying symbol
sampler. Its diagnostics identify the policy and constraint family, for
example `shared_fixed_positional` or `shared_fixed_regular`.

Graph minimization requires the independent stack. With
`minimize_source_graphs=True` and no explicit policy the helpers retain
the previous singleton stack. An explicit shared policy with that flag
raises `ValueError`. For an already trained `OrderStackModel`, pass
`policy=bp.DEFAULT_CONTINUATOR_POLICY` directly to
`prepare_constrained_order_stack_plan`. Include the policy and its escape
probability in cache keys. Changing policy requires a new plan, while the
training counts can be reused.

### Alternative singleton priors

The singleton prior is configurable. For deterministic longest feasible
selection on the shared graph, use

```python
longest = bp.SharedBackoffPolicy(
    "local", singleton=bp.SingletonAvoidingBackoffPolicy(acceptance_probability=1.0),
)
```

With the default zero escape probability, setting the same prior to one in
fixed mode always accepts the longest learned row. A fixed source can have
zero accepting mass even when a lower-order path exists. For instance,
if a learned row offers X and Y, neither singleton
avoidance nor conditioning can give that row a transition to Z. Local mode can
skip the row when only Z permits completion.

### Optional escape from multi-successor rows

```python
fixed = bp.SharedBackoffPolicy("fixed", escape_probability=0.02)
```

In fixed mode, each visited row above order one with at least two distinct
successors after singleton suppression can pass probability ε to the next
shorter row. It emits from its own distribution with probability 1−ε.
Escaping consumes no symbol, adds no suppression and preserves an earlier
singleton block. Several successive escapes are possible. Order one is
terminal. ε must lie in [0, 1], with zero preserving the previous rule.
Only fixed mode supports a nonzero ε.

For example, train on `ABC`, `ABJ` and `QBE`. From `AB`, order two
assigns equal probability to C and J. Order one assigns 1/3 to each of
C, J and E. Then P(E) = ε/3 and P(C) = P(J) = (1−ε)/2 + ε/3. With E
compulsory and ε positive, the posterior escape probability is one. With
the default singleton rule, any path supported by order one has positive
source mass for ε > 0. Constraints and boundaries still apply.

## Recurrence and trace semantics

At time `i` use the retained context `h` and DFA state `q`. For each legal
symbol `x` compute its continuation weight

```text
u(x) = DFA_weight(q,x) * Z[i+1, canon(h+x), next(q,x)]
Z[n,h,q] = 1 if q accepts, else 0
```

A rejected label, a masked symbol or a forbidden boundary contributes zero.
The state update keeps the longest represented suffix after appending the
symbol to the full retained context. A skip consumes no time and leaves the
DFA and history unchanged.

Scan rows from longest to shortest. A decision consists of zero or more
declines followed by an emission. After a declined singleton, suppress its
label at eligible intermediate orders if configured. Declining a second
singleton replaces the skipped label. Empty rows leave it unchanged.
The final order-one fallback
keeps all labels. Normalize counts after this source-level suppression and
before applying any constraint. Call the resulting distribution `r`.

In fixed mode count the labels with positive `r`. In local mode also require
positive `u`. Skip empty rows. Above order one, accept a multi-label row
with probability 1−ε in fixed mode or one in local mode. Accept an eligible
singleton with prior `a = 1/(k+1)` by default. Multiply
the probabilities of all decisions along a branch to obtain `p(branch)`.
Only declining continues to the next row.

```text
W(branch,x) = p(branch) * r(x) * u(x)
Z[i,h,q]   = sum W(branch,x) over branches and symbols
```

Sample the joint pair in proportion to W, once. A second singleton coin toss
would change the distribution. The ratios of successive Z values cancel over
the path, leaving the normalized product of branch, emission and constraint
weights. This also handles several orders emitting the same symbol. For
positive soft weights the normalizer is a weighted sum and can exceed one.

In the example, JD predicts E with probability one at order two and 2/3 at
order one. The two branches contribute 1/3 and 4/9, so the posterior chance
of order two at JD is 3/7. At CD the only learned order-two symbol is X.
Local mode bypasses it and assigns mass 2/3. Fixed mode must decline X first,
giving 4/9. Thus the initial probability of C is 6/13 locally and 4/11 under
fixed conditioning. Appending Z to the first training string gives the X
branch enough room to complete the horizon without the E mask and preserves
these constrained values.

## Diagnostics and limits

- `backend.result.success_mass` indicates feasibility. Check it before drawing.
  `partition_function` and `log_partition_function` give the shared normalizer.
  An ordinary floating-point mass can underflow even when the log mass is finite.
- For a nonempty horizon, `start_order_masses()` splits this normalizer over
  first selected orders. `conditional_probability` and
  `log_conditional_probability` marginalize order unless `orders=` is supplied.
- In traces, `candidate_orders` and `candidate_counts` report rows with viable
  symbols before the current skip scan. An order can be viable but receive
  zero selection probability. In fixed mode a declined learned singleton
  can itself be infeasible, so it may occur only in `skipped_orders`.
  `escaped_orders` lists the multi-successor rows passed over in that step.
- Positional plans precompute compact log tables for all prefixes. DFA plans
  expand reachable states on binding a prefix and reuse solved cells. Fixed
  positional plans sum the prior contributions for each symbol once per
  context. The posterior draw keeps separate contributions for each order.
  Runtime depends on the number of row entries scanned
  over time-indexed states. Broad lower orders can make the union graph larger
  than an individual cutoff graph.
- Use `prepare_constrained_order_stack`, its plan and sequence variants,
  `run_constrained_order_stack`, or the fixed-horizon event and Continuator
  facades. The specialized low-level per-order functions, rolling analysis,
  first-hit horizons, virtual or merged sources and fixed-graph minimization
  do not implement shared policies. Reserve order one as the fallback.
  Use deterministic masks and acceptors for the lifetime of a plan.

See [the comparison report](../reports/shared_backoff.md),
[escape experiments and timings](../reports/escape.md) and
[the rational enumeration tests](../tests/test_shared_backoff.py).
