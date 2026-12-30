# Shared backoff on Bach and the Continuator

**Use local backoff for the 32-bar inpainting task.** It restored order 4 on
about 96% of free positions and 86% of free note attacks. The existing
independent stack never reached order 4 there. Local draws needed more retries
to pass the external checks. The fixed source succeeded on Bach but assigned
zero mass to both full inpainting requests.

Both implementations are opt-in. The old policy remains available unchanged.
See the [model definitions](../docs/shared_backoff.md), [Bach results](shared_backoff/bach.csv)
and [Continuator results](shared_backoff/continuator.csv).

## What the two modes sample

Fixed mode counts learned successors before conditioning. It preserves one
source across different constraints. Local mode counts successors that can
still finish the sequence. It samples a joint distribution over symbols and
orders specific to the request. Both use a shared suffix update, a singleton
prior of 1/(k+1), skipped-label suppression at intermediate orders and an
unconditional order-one fallback. The prior enters the backward sum. The
forward draw uses the posterior over orders and symbols.

On the AB example with E compulsory, the probability of CDEFG is 4/11 under
fixed conditioning and 6/13 under local selection. Given JD and the compulsory
E, both put 3/7 on order two. Independent enumeration checks the complete
order traces, including branches that emit identical symbols.

## Bach Prelude

The paper workload uses 592 training pitches, the first six pitches as
primer, 32 generated pitches, a final C pitch class and a ban on every
training 5-gram in the generated suffix. The original paper benchmark ran
with one warmup, five repeats, 100 samples and seed 0. Its mean order at
K=6 was 2.028. The comparison below uses 100 draws for each of seeds 0–4
per cell. All 15,000 draws passed the independent validation acceptor.
Every draw had a longest copied span of four pitches. Each cell produced
498–500 distinct sequences.

### Mean selected order across the 32 generated positions

| Policy | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 |
|---|---:|---:|---:|---:|---:|---:|
| Original stack, longest (paper) | 1 | 2 | 2.028 | 2.028 | 2.028 | 2.028 |
| Original stack, singleton | 1 | 1.651 | 1.663 | 1.663 | 1.663 | 1.663 |
| Fixed singleton | 1 | 1.768 | 2.037 | 2.068 | 2.133 | 2.193 |
| Local longest | 1 | 1.844 | 2.279 | 2.402 | 2.527 | 2.652 |
| Local singleton | 1 | 1.690 | 1.936 | 2.000 | 2.056 | 2.111 |

**The primer matters.** Once four generated pitches precede the current
position, any emission at order 4 or above would complete a forbidden
5-gram. Higher K can raise the overall mean through the first four positions.
The effect of shared backoff persists beyond them. At K=6 the share of order 3
over positions 5–32 grew from 1.2% with the original singleton policy to
25.1% locally and 26.9% under the fixed model.

| K=6 | Mean order, positions 5–32 | Order 3 there | Prepare, ms | Draw, ms | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Original longest | 2.032 | 3.2% | 33.7 | 0.121 | 2.86 |
| Original singleton | 1.630 | 1.2% | 33.9 | 0.379 | 2.86 |
| Fixed singleton | 1.909 | 26.9% | 48.3 | 0.104 | 3.45 |
| Local longest | 2.174 | 41.4% | 50.5 | 0.098 | 4.03 |
| Local singleton | 1.844 | 25.1% | 58.9 | 0.113 | 4.65 |

Timings are medians on Python 3.13.11 with training counts and the acceptor
already built. Preparation includes binding and initial mass evaluation.
The original model can reuse cached cutoff graphs. Each shared plan builds
its suffix graph. Some work in the lazy regular backend occurs at sampling.
Peak Python allocation during preparation was measured separately with
tracemalloc. Timings describe this machine and workload.

## Continuator, 32 bars

The archived Continuator trained on 757 compositions with 84,563 attacks
and 6,902 contexts. The model maximum is 4. Every request starts at START
and covers 512 sixteenths plus END. The ordinary task fixes bars 1–2 and
32. The structural task also fixes transformed material at bars 9–10 and
25–26 and reserves two release slots in bar 27. This leaves 464 and 398 free
positions respectively. Both tasks use the same anchors for all policies.

For each feasible setting we used seeds 432840–432859, taking the first
passing draw per seed within the archived limit of 128 attempts. Every
sampled sequence was checked against all positional masks, the ending,
the trace, learned counts and fixed attacks. A separate filter tests
training overlap, silence, repetition and any specified structural links.
The results distinguish each seed's first draw from its first passing draw.
The latter distribution includes the external selection step.

### Ordinary task

| Policy | First draws passing | Total draws for 20 passes | Raw order 4 | Accepted order 4 | At accepted attacks | Mean free attacks |
|---|---:|---:|---:|---:|---:|---:|
| Original singleton | 18/20 | 22 | 0% | 0% | 0% | 87.65 |
| Experimental forward-only skips | 11/20 | 41 | 91.4% | 94.1% | 82.1% | 99.50 |
| Local longest | 15/20 | 26 | 99.96% | 99.96% | 99.8% | 83.50 |
| Local singleton | 12/20 | 32 | 95.6% | 95.9% | 86.4% | 90.65 |
| Fixed singleton | Zero mass | — | — | — | — | — |

### Structural task

| Policy | First draws passing | Total draws for 20 passes | Raw order 4 | Accepted order 4 | At accepted attacks | Mean free attacks |
|---|---:|---:|---:|---:|---:|---:|
| Original singleton | 19/20 | 21 | 0% | 0% | 0% | 77.75 |
| Experimental forward-only skips | 11/20 | 39 | 92.9% | 93.8% | 81.4% | 88.25 |
| Local longest | 14/20 | 28 | 99.94% | 99.96% | 99.9% | 76.35 |
| Local singleton | 13/20 | 28 | 95.3% | 95.6% | 85.5% | 81.20 |
| Fixed singleton | Zero mass | — | — | — | — | — |

The first-seed forward-only control reproduced the archived figures of
441/464 and 378/398. With the new local singleton posterior, those counts
were 440/464 and 368/398. Pooled over accepted draws the local totals were
8,902/9,280 and 7,609/7,960. At free attacks they were 1,566/1,813 and
1,389/1,624. Slot statistics include sustained notes and rests. The attack
statistics measure a different aspect of effective context use.

Across the two tasks, 16 local singleton draws failed overlap checks and
four failed the silence check, compared with three overlap failures for the
original singleton stack. The forward-only control had 39 overlap failures
and one silence failure. The overlap guard checks seven successive joint
time/pitch intervals or nine successive pitch intervals against the training
material. Accepted local draws still averaged 3.15 and 2.85 empty bars per
piece, versus 0.95 and 0.75 with the original stack. The results describe
these anchors and seeds and do not establish a musical quality improvement.

### Why fixed conditioning failed

A scan of the learned rows, independent of BP, found two unsupported
emissions in the opening. The first is bar 1, sixteenth 11. No order-4 row
exists there. Order 3 has two successors, neither the required symbol.
The fixed generator always takes a multi-successor row, so the order-1
transition is unreachable. The two transformed fragments add eight such
blocks each. These counts cover only positions with known preceding history.
No retries or relaxation were used on a zero-mass request.

As a separate control, we supplied the 32 opening slots as the primer and
generated the remaining 480 slots plus END. Fixed mode then completed the
ordinary task for 20 seeds in 29 draws with 97.2% order 4 on accepted free
positions and 90.0% at attacks. The structural task still had zero mass.
This isolates the effect of scoring the opening. Adding positive escape
probability at multi-successor rows would define a different source.

### Operational costs

| Policy | First call in seconds, ordinary / structural | Subsequent calls in ms | Peak process MiB |
|---|---:|---:|---:|
| Original singleton | 3.30 / 3.06 | 10.7 / 8.6 | 214 / 208 |
| Local singleton | 6.81 / 7.15 | 7.3 / 5.8 | 161 / 163 |
| Fixed singleton | 6.13 / 3.29 | — | 139 / 137 |

Each process prepared the positional plan once. The first call includes BP
and the draw or infeasibility check. Subsequent timings average cached draws,
including retries. Peak resident memory includes the private experiment and
training data. The forward-only NumPy control uses a different implementation.
These measurements came from Python 3.12.9 on macOS and should be repeated
for production capacity planning.

## Reproduction and scope

The library suite passed 359 tests on each of Python 3.11, 3.12 and 3.13
(318 before this change). The isolated Continuator suite passed all 84 tests
on Python 3.12 with the optional sibling frontend adapter available.

Run from the library checkout for the public experiments.

```sh
python -m pytest -q
python scripts/eval_bach_scalability.py --source-policy policy_stack --warmups 1 --repeats 5 --output outputs/shared_backoff/bach_reference.csv
python scripts/compare_shared_backoff.py
```

The [Continuator driver](../scripts/compare_continuator_backoff.py) requires
a trusted isolated copy of the private 32-bar experiment, including the
archived pair, learned-material inputs, old anchors and Continuator
(`94ea687`). Set the import path to the staged directory and its library
directory and run from there. Use the branch implementation for `stack`,
`longest`, `local` and `fixed`. Only `forward` uses the private experimental
copy based on `5e85264`. The branch comparison starts from `49e5975`.
The driver emits aggregate measurements per seed. The CSV pools order counts
over slots or attacks and sums exclusions. It contains no musical material.

```sh
python3.12 -B -S "$REPO/scripts/compare_continuator_backoff.py" local baseline --output local_baseline.json
python3.12 -B -S "$REPO/scripts/compare_continuator_backoff.py" local search --output local_search.json
```

Repeat with the other modes. For the fixed prefix control add
`--opening-prefix`. The direct support check assumes the default singleton
probabilities and suppression rule. The original stack and forward control
have no comparable single-source partition function.

### Implications for the paper

The [preprint's Algorithm 2](https://arxiv.org/pdf/2605.07839#page=11)
uses a separate continuation calculation inside each cutoff graph. Clarify
this when describing its highest feasible order. [Proposition 2](https://arxiv.org/pdf/2605.07839#page=13)
still applies to a specified fixed source. Local singleton backoff needs its
own joint target because its order decisions depend on the constraint.
Keep the published workload labelled with its original policy and present
the new comparison separately.
