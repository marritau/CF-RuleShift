# Structural Transfer results

Status: **complete for the fixed single-seed protocol**  
Run date: 2026-12-01  
Seed: 42

The primary variant merges the baseline label-derived rules with auxiliary
rules generated from leakage-controlled teacher probabilities, then fits the
same label-supervised sparse student. The required capacity-matched control
uses the baseline candidate count and rule-length histogram, so a change cannot
be attributed only to a larger dictionary. Saved Probability-run teacher
predictions are reused; TabPFN runtime in this run is zero.

## Identity test metrics

| Dataset | Variant | AUROC | AP | Log loss | Brier |
|---|---|---:|---:|---:|---:|
| Online Shoppers | Baseline | 0.938273 | 0.789008 | 0.221299 | 0.065041 |
|  | Capacity-matched control | 0.934672 | 0.799646 | 0.221418 | 0.063880 |
|  | Structural Transfer | 0.938116 | 0.784091 | 0.226703 | 0.066367 |
| Hotel Booking | Baseline | 0.823302 | 0.724488 | 0.521914 | 0.180240 |
|  | Capacity-matched control | 0.830663 | 0.737475 | 0.487077 | 0.166705 |
|  | Structural Transfer | 0.826679 | 0.719512 | 0.528780 | 0.183811 |
| IEEE-CIS 30k | Baseline | 0.830868 | 0.316614 | 0.120940 | 0.029309 |
|  | Capacity-matched control | 0.820618 | 0.309524 | 0.120418 | 0.028933 |
|  | Structural Transfer | 0.832914 | 0.317582 | 0.120650 | 0.029246 |

Platt and isotonic results are saved and reported in parallel; no calibration
winner is selected. The primary merged pool is nearly neutral on Online,
improves AUROC but reduces AP on Hotel, and gives small improvements on IEEE.
The capacity-matched control is itself strong on Hotel and Online AP, showing
that rule-pool composition and capacity must be separated. These single-seed
results do not establish a uniform teacher benefit.

## Pool size and runtime

| Dataset | Baseline candidates | Primary candidates | Current runtime | Teacher recomputed |
|---|---:|---:|---:|---|
| Online Shoppers | 1,261 | 2,580 | 41.5 s | No |
| Hotel Booking | 1,065 | 1,655 | 278.2 s | No |
| IEEE-CIS 30k | 1,273 | 1,888 | 2,020.8 s | No |

- Primary and capacity-matched students satisfy at most 64 active rules and at
  most three conditions per active rule.
- The capacity-matched pool exactly reproduces the baseline candidate count
  and rule-length histogram on every dataset.
- The fixed baseline regularisation, splits, calibration protocol and test rows
  are unchanged.
- Selecting teacher-derived rules first inside each length quota is a recorded
  working default for the capacity-matched control, not a supervisor-fixed
  methodological decision.
