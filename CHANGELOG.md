# Changelog

## Unreleased

- Added [forced-cycle analysis and prevention](docs/stream_cycles.md) for
  rolling order-stack generation. `prepare_stream_constraints` can exclude
  forced regions before BP while preserving finite tails. Use
  `analyze_policy_cycles` to check a plan's rolling choices and
  `sample_next` to draw a single decision.
- Added exact integer counting, uniform sampling, and deterministic enumeration
  for fixed-length DFA languages, plus exact weighted product BP with integers
  and fractions. These APIs are currently available in Python only.
