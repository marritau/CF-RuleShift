# Probability transfer: corrected-protocol results

Status: **complete for the fixed single-seed protocol**  
Run date: 2026-11-30 to 2026-12-01  
Seed: 42

## Protocol

- The pipeline reuses the baseline splits, train-fitted preprocessing,
  candidate-rule dictionary, binary matrices, regularisation, and 64/3 budget.
- TabPFN-3.5-Fast (`tabpfn==10.3.0`) supplies leakage-controlled teacher
  probabilities. Three-fold cross-fitting produces one out-of-fold probability
  for every training row.
- Deterministic teacher context caps are 1,000 / 5,000 / 5,000 rows for Online
  Shoppers / Hotel Booking / IEEE-CIS. These are computational defaults, not
  tuned hyperparameters.
- The student minimises
  `L_sup + 0.5 L_prob + 0.0025 sum_j sqrt(length_j)|beta_j| + 0.5e-4 ||beta||_2^2`
  at temperature 1. The top-64 budget is applied after optimisation.
- Identity, Platt, and isotonic probabilities are reported in parallel. No
  calibration winner is selected.
- The teacher is absent from the saved deployment bundle.

## Test metrics

### Identity probabilities

| Dataset | Model | AUROC | AP | Log loss | Brier |
|---|---|---:|---:|---:|---:|
| Online Shoppers | Baseline | 0.938273 | 0.789008 | 0.221299 | 0.065041 |
|  | Probability transfer | 0.939813 | 0.792056 | 0.221802 | 0.065066 |
|  | Delta | +0.001540 | +0.003048 | +0.000503 | +0.000025 |
| Hotel Booking | Baseline | 0.823302 | 0.724488 | 0.521914 | 0.180240 |
|  | Probability transfer | 0.824819 | 0.724218 | 0.502194 | 0.172979 |
|  | Delta | +0.001517 | -0.000270 | -0.019719 | -0.007261 |
| IEEE-CIS 30k | Baseline | 0.830868 | 0.316614 | 0.120940 | 0.029309 |
|  | Probability transfer | 0.830093 | 0.335854 | 0.118202 | 0.028385 |
|  | Delta | -0.000775 | +0.019239 | -0.002738 | -0.000924 |

Lower values are better for log loss and Brier score; higher values are better
for AUROC and AP. The effect is dataset- and metric-dependent. The method gives
small AUROC/AP gains on Online Shoppers, better probability errors but nearly
unchanged AP on Hotel Booking, and a clear AP/probability-quality gain with a
small AUROC loss on IEEE-CIS. These single-seed results do not support a claim
of uniform improvement.

### Parallel calibration variants

| Dataset | Variant | AUROC | AP | Log loss | Brier |
|---|---|---:|---:|---:|---:|
| Online Shoppers | Identity | 0.939813 | 0.792056 | 0.221802 | 0.065066 |
|  | Platt | 0.939813 | 0.792056 | 0.214977 | 0.064249 |
|  | Isotonic | 0.939061 | 0.772306 | 0.212204 | 0.064136 |
| Hotel Booking | Identity | 0.824819 | 0.724218 | 0.502194 | 0.172979 |
|  | Platt | 0.824819 | 0.724218 | 0.480109 | 0.164005 |
|  | Isotonic | 0.826322 | 0.700425 | 0.468670 | 0.160684 |
| IEEE-CIS 30k | Identity | 0.830093 | 0.335854 | 0.118202 | 0.028385 |
|  | Platt | 0.830093 | 0.335854 | 0.121980 | 0.030093 |
|  | Isotonic | 0.820678 | 0.295504 | 0.134542 | 0.030341 |

The table is descriptive: the protocol does not select one calibration method.

## Teacher, complexity, and runtime

| Dataset | Teacher test AUROC | Teacher test AP | Candidates | Non-zero before top-k | Active | D_select AUROC drop | Total runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| Online Shoppers | 0.934733 | 0.780251 | 1,261 | 108 | 64 | 0.000084 | 104 s |
| Hotel Booking | 0.818747 | 0.729181 | 1,065 | 123 | 64 | 0.003336 | 3,804 s |
| IEEE-CIS 30k | 0.832430 | 0.390381 | 1,273 | 62 | 62 | 0.000000 | 8,053 s |

All active rules have at most three conditions. IEEE-CIS is not padded to 64
because only 62 coefficients are non-zero. The 0.002 `D_select` threshold is a
diagnostic only: Hotel Booking exceeds it, but the fixed budget is neither
rejected nor retuned. Teacher inference dominates runtime.

## Verification and limitations

- All three runs use exactly the baseline split indices and rule-pool
  fingerprints.
- Every training row has one finite out-of-fold teacher probability, and query
  folds are excluded from their teacher contexts.
- All optimisers converged; saved predictions are finite; saved students run
  without TabPFN.
- Results are one seed and one fixed transfer weight. Context caps and CPU
  execution are protocol choices awaiting sensitivity analysis, not claims of
  optimality.
