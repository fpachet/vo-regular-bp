# Escaping multi-successor contexts in the fixed source

**Try 2% for the Continuator and keep zero as the API default.** Even
0.1% made both 32-bar tasks feasible. It retained the highest share of order-4 attacks.
At 2% the sampler needed 269 draws for 200 accepted results across both tasks,
the fewest among the fixed rates tested. At 5% it needed 272 and used order 4
less often. These differences are descriptive. A single pair of requests and
100 seeds per request cannot establish a universal best rate or musical quality.

## What changes in the model

```python
policy = bp.SharedBackoffPolicy("fixed", escape_probability=0.02)
```

Above order one, a learned row with multiple successors after singleton
suppression emits with probability 1−ε or passes ε to the next shorter row.
Each such decision enters the source **before** applying the constraint.
Escaping keeps the history and any previous singleton suppression. The
singleton prior stays at 1/(k+1). The [shared recurrence](../docs/shared_backoff.md)
then conditions this source on the entire request, including the end state.
This preserves exact conditional sampling for the specified source in exact
arithmetic. The implementation uses floating-point log masses.

With the default singleton rule and positive ε, a path through order one
always retains positive prior mass if supported by the learned order-one
rows. This explains why even a tiny ε can fix an otherwise impossible
request. The prior can be very different from the posterior. With ε = 0.1%,
the structural first draws averaged **21.52 escape decisions**, only **0.39**
of them at free positions. The rest were in constrained positions including
the ending. A single position can require multiple escapes.

## Continuator

The archived model has 757 training charts, 84,563 attacks and 6,902
contexts, with maximum order 4. Both requests span 512 sixteenths plus END.
The ordinary task fixes bars 1–2 and 32. The structural task adds transformed
material in bars 9–10 and 25–26 and two silence slots in bar 27. The two
requests have 464 and 398 free positions respectively. At zero escape, a
separate support scan found 2 and 18 blocked positions respectively.

Each pair below gives **ordinary / structural** results. Every feasible cell
reached 100 accepted results with seeds 432840–432939. First-pass counts are
out of 100. The draws column counts all attempts needed for those 100 passes.
Order shares pool the first accepted result for each seed. Free positions
include rests and sustains. Free attacks count only onsets.

| Policy | First passes | Draws | Order 4 on free positions | Order 4 on free attacks |
|---|---:|---:|---:|---:|
| Original singleton stack | 94 / 98 | 106 / 102 | 0% / 0% | 0% / 0% |
| Local singleton | 64 / 69 | 155 / 140 | 96.4% / 96.1% | 87.4% / 86.8% |
| Fixed 0% | Zero mass | — | — | — |
| Fixed 0.1% | 62 / 68 | 145 / 135 | 97.7% / 96.8% | 91.9% / 88.6% |
| Fixed 0.5% | 71 / 65 | 140 / 153 | 97.1% / 96.1% | 90.9% / 87.4% |
| Fixed 1% | 69 / 71 | 144 / 142 | 96.8% / 95.8% | 91.1% / 87.9% |
| **Fixed 2%** | **78 / 76** | **134 / 135** | **95.7% / 95.0%** | **90.0% / 87.1%** |
| Fixed 5% | 79 / 72 | 128 / 144 | 92.8% / 92.0% | 86.9% / 83.9% |
| Fixed 10% | 78 / 62 | 128 / 159 | 87.8% / 87.4% | 82.0% / 79.8% |

Each draw passed the hard constraints, fixed-material and trace checks.
Separate overlap, silence, repetition and structural checks select the first
passing draw within 128 attempts. At 2%, raw order-4 attack shares were
89.3% / 86.3%. Of the 69 rejections, 59 were for training overlap and 10
for silence.
The accepted results averaged 3.10 / 2.42 empty bars, versus 0.93 / 0.60
for the original stack. The [full counts](escape/continuator.csv) separate
raw and accepted results. The fixed-source BP guarantee concerns raw draws.

### Continuator speed

Each full request used a fresh process and one plan build. Training measures
learning the encoded sequences and materializing counts, excluding input
extraction and building the overlap index. The policy never enters this step.
Every fresh model reproduced the same training counts. Preparation measures
only BP plan construction. Cached times are medians over 100 additional calls
to the Continuator adapter with tracing, excluding validation and filters.
The last column estimates sampling time per pass using the cached mean times
the observed draws per pass, excluding plan construction and filter runtime.

| Policy | Training, s | BP preparation, s | Cached draw, ms | Estimated sampling per pass, ms |
|---|---:|---:|---:|---:|
| Original singleton stack | 0.77 / 0.79 | 3.26 / 3.08 | 10.88 / 9.22 | 12.33 / 9.94 |
| Local singleton | 0.77 / 0.79 | 6.94 / 7.30 | 6.41 / 6.02 | 10.16 / 8.49 |
| Fixed 0% | 0.76 / 0.82 | 3.69 / 2.88 | — | — |
| Fixed 0.1% | 0.75 / 0.80 | 5.18 / 5.48 | 8.27 / 8.31 | 12.11 / 11.26 |
| Fixed 0.5% | 0.77 / 0.83 | 5.75 / 5.34 | 9.27 / 8.37 | 13.00 / 12.80 |
| Fixed 1% | 0.76 / 0.79 | 5.27 / 5.39 | 8.22 / 8.05 | 11.98 / 11.64 |
| **Fixed 2%** | **0.76 / 0.77** | **5.51 / 5.29** | **8.81 / 8.36** | **12.51 / 11.34** |
| Fixed 5% | 0.77 / 0.80 | 5.42 / 5.29 | 8.68 / 8.31 | 11.18 / 11.96 |
| Fixed 10% | 0.77 / 0.79 | 5.42 / 5.42 | 8.74 / 7.93 | 11.25 / 12.76 |

At positive ε the algorithm must consider all reachable shorter rows at
each multi-successor context. Their number is the same at 0.1% and 10%.
For positional constraints, the new implementation sums the contributions
from orders emitting the same symbol once per context, then reuses that sum
in every backward layer. Sampling still distinguishes the orders.

### Cost of switching escape on

The full requests have no zero-escape draws for a timing comparison. For
this control we supplied the 32 opening slots as the prefix and generated
the same remaining 480 slots plus END on the ordinary task. These are
[medians over three fresh processes](escape/prefix_timing.csv) at each rate.
Each process timed 100 cached draws.

| Fixed source | Train | Prepare | Cached draw |
|---|---:|---:|---:|
| 0% | 0.788 s | 3.79 s | 5.88 ms |
| 2% | 0.787 s | 5.43 s | 8.64 ms |
| Change | −0.2% | +43% | +47% |

Training was essentially unchanged. Enabling escape cost about 1.65 seconds
once and 2.77 milliseconds per draw on this task. For the full requests,
fixed 2% prepared faster than local backoff, while local backoff gave faster
cached draws. The original singleton stack prepared fastest among feasible
policies and had the fewest retries.

## Bach Prelude

The paper workload uses 592 training pitches, six primer pitches and 32
generated pitches with final C pitch class and no training 5-gram in the
generated suffix. We ran K = 1 through 6 for eleven policies or rates,
with 100 draws for each of seeds 0–4. All **33,000 draws** passed the
independent validation acceptor. Every draw had a longest copied span of
four pitches and each cell had 498–500 distinct sequences.

At K = 6, 2% escape reduced mean order from 2.193 to 2.176. After the first
four positions, order 3 is the highest possible under the 5-gram ban, and
its share fell by 0.6 percentage points. At K = 1 escape has no effect.

| Policy, K = 6 | Mean order | Order 3, positions 5–32 | Training, ms | BP preparation, ms | Draw, ms |
|---|---:|---:|---:|---:|---:|
| Original longest (paper) | 2.028 | 3.2% | 1.55 | 41.0 | 0.119 |
| Original singleton stack | 1.663 | 1.2% | 1.55 | 40.5 | 0.367 |
| Local longest | 2.652 | 41.4% | 1.56 | 50.3 | 0.096 |
| Local singleton | 2.111 | 25.1% | 1.58 | 57.6 | 0.110 |
| Fixed 0% | 2.193 | 26.9% | 1.63 | 48.3 | 0.100 |
| Fixed 0.1% | 2.192 | 26.9% | 1.57 | 56.5 | 0.128 |
| Fixed 0.5% | 2.191 | 26.8% | 1.62 | 57.8 | 0.135 |
| Fixed 1% | 2.187 | 26.7% | 1.56 | 58.1 | 0.140 |
| **Fixed 2%** | **2.176** | **26.3%** | **1.69** | **57.9** | **0.136** |
| Fixed 5% | 2.158 | 25.7% | 1.56 | 58.3 | 0.132 |
| Fixed 10% | 2.124 | 23.9% | 1.57 | 57.5 | 0.136 |

The [full results](escape/bach.csv) include all six orders. At K = 6, moving
from zero to 2% costs about 20% in preparation and 35% per draw, or 36 μs
extra per sequence. Each repeat trained fresh counts and built a fresh BP
plan, including prefix binding and initial mass evaluation. The acceptor was
already built. Training and preparation are medians over five repeats. Draw
times are medians of batch times divided by 100. Python allocation peaks
were measured separately. The [earlier comparison](shared_backoff.md)
allowed the original stack to reuse compiled graphs between repeats.

## Reproduction

All 397 library tests passed on Python 3.11.11, 3.12.9 and 3.13.11.
The isolated Continuator suite passed all 84 tests on Python 3.12.9.
The public comparison used Python 3.13.11. Timings are local to this
machine and depend on the interpreter and workload.

```sh
python -m pytest -q
python scripts/compare_shared_backoff.py --escapes 0.001 0.005 0.01 0.02 0.05 0.1 --output outputs/escape/bach.csv
```

For the private comparison, use the [isolated Continuator setup](shared_backoff.md#reproduction-and-scope)
with Python 3.12.9 and this branch. Set `REPO` to the library checkout and
`OUT` to a new directory. Run from the isolated experiment directory.

```sh
export PYTHONPATH="$PWD:$PWD/lib" PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
driver="$REPO/scripts/compare_continuator_backoff.py"
mkdir -p "$OUT"
for task in baseline search
do
  for rate in 0 0.001 0.005 0.01 0.02 0.05 0.1
  do
    python3.12 -B -S "$driver" fixed "$task" --escape "$rate" --seeds 100 --timing-draws 100 --output "$OUT/fixed_${rate}_$task.json"
  done
  for policy in stack local
  do
    python3.12 -B -S "$driver" "$policy" "$task" --seeds 100 --timing-draws 100 --output "$OUT/${policy}_$task.json"
  done
done
for rate in 0 0.01 0.02
do
  python3.12 -B -S "$driver" fixed baseline --escape "$rate" --seeds 100 --timing-draws 100 --opening-prefix --output "$OUT/prefix_$rate.json"
done
python3.12 -B -S "$REPO/scripts/summarize_continuator_backoff.py" "$OUT"/*.json --output "$OUT/continuator.csv"
```

Repeat the prefix timing runs twice for rates 0 and 0.02 with `--seeds 1`
and separate output files. This keeps 100 cached timing draws per process.
Each timing repeat still runs the archived checks on its single quality seed.
The 100 extra timing draws are separate from that check.
