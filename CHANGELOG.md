# Changelog

## Unreleased

- Changed the default of `prepare_continuation_backend` and
  `prepare_continuation_plan` to `DEFAULT_CONTINUATOR_POLICY` (fixed shared
  backoff with 2% escape). Pass `SingletonAvoidingBackoffPolicy()` for the
  previous behavior. Graph minimization keeps the independent stack.
  See the [migration example](docs/shared_backoff.md#continuator-api).
- Added opt-in [shared singleton backoff](docs/shared_backoff.md) for fixed
  horizons with positional and regular constraints. The existing independent
  order stack remains the default.
- Added `escape_probability` to fixed shared backoff. Multi-successor
  contexts can now back off before conditioning. The default is zero.
  Traces record these decisions in `escaped_orders`.
- Added [forced-cycle analysis and prevention](docs/stream_cycles.md) for
  rolling order-stack generation. `prepare_stream_constraints` can exclude
  forced regions before BP while preserving finite tails. Use
  `analyze_policy_cycles` to check a plan's rolling choices and
  `sample_next` to draw a single decision.
- Added exact integer counting, uniform sampling, and deterministic enumeration
  for fixed-length DFA languages, plus exact weighted product BP with integers
  and fractions. These APIs are currently available in Python only.
