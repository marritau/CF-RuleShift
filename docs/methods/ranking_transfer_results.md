# Ranking transfer results

Status: **complete for the fixed single-seed protocol**  
Run date: 2026-12-01  
Seed: 42

The experiment compares two prespecified variants on the identical baseline
rule matrix. Ranking without a teacher uses 32 uniformly sampled negatives and
unit pair weights. Teacher-guided Ranking uses 16 teacher-hard plus 16 random
negatives and weights 1/0.25 according to whether the teacher agrees with the
label-defined positive-above-negative direction. Both use fixed `beta=0.2`.
Saved Probability-run teacher predictions are reused; TabPFN runtime in the
current Ranking run is zero.

## Identity test metrics

| Dataset | Variant | AUROC | AP | Log loss | Brier |
|---|---|---:|---:|---:|---:|
| Online Shoppers | Baseline | 0.938273 | 0.789008 | 0.221299 | 0.065041 |
|  | Ranking, no teacher | 0.940571 | 0.789474 | 0.217753 | 0.064735 |
|  | Teacher-guided Ranking | 0.937719 | 0.757872 | 0.225135 | 0.067090 |
| Hotel Booking | Baseline | 0.823302 | 0.724488 | 0.521914 | 0.180240 |
|  | Ranking, no teacher | 0.825439 | 0.727120 | 0.494081 | 0.169754 |
|  | Teacher-guided Ranking | 0.825345 | 0.728108 | 0.495146 | 0.170153 |
| IEEE-CIS 30k | Baseline | 0.830868 | 0.316614 | 0.120940 | 0.029309 |
|  | Ranking, no teacher | 0.829603 | 0.339424 | 0.116798 | 0.027998 |
|  | Teacher-guided Ranking | 0.822574 | 0.306870 | 0.119972 | 0.028933 |

Platt and isotonic results are also saved and reported in parallel; no
calibration winner is selected. The identity table shows that adding pairwise
training without a teacher helps several metrics, whereas the fixed
teacher-guided policy is not consistently better and is materially worse on
Online Shoppers AP and IEEE-CIS discrimination. Thus the current results do not
support a general benefit from teacher-guided Ranking.

## Runtime and verification

| Dataset | Current Ranking runtime | Teacher recomputed |
|---|---:|---|
| Online Shoppers | 10.6 s | No |
| Hotel Booking | 128.9 s | No |
| IEEE-CIS 30k | 153.3 s | No |

- Both variants use the fixed baseline splits and complete candidate pool.
- Direction is always defined by labels; the teacher never reverses it.
- Pair counts, hard/random membership, and 1/0.25 weights are recorded and
  unit-tested.
- Both variants satisfy at most 64 active rules and at most three conditions
  per active rule, and publish identity, Platt, and isotonic results.
- The supervisor comments do not fix the analytic pair-loss family. The
  current documented default is mean weighted logistic pair loss; this remains
  an explicit open methodological detail rather than a tuned choice.
