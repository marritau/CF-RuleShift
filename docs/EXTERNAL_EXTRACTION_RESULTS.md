# Extraction and rule-mining checks, 2026-12-10

Stage 4 is incomplete. Completed native BA-Trees runs are reported below;
TabProbe matched-Fast runs and source blockers are listed separately.

## BA-Trees: native teacher and extracted tree

All original rows/splits/features are retained. The native teacher is ten
depth-3 RF trees with hard leaf-class voting, ties to zero. This is a fixed
native reference configuration, not TabPFN distillation or a tuned forest.

| Dataset | Status | Tree accuracy | Balanced accuracy | F1 positive | Teacher agreement | Leaves | Max path length |
|---|---|---:|---:|---:|---:|---:|---:|
| online_shoppers | complete | 0.8436 | 0.5000 | 0.0000 | 1.0000 | 83 | 15 |
| hotel_booking | complete | 0.6347 | 0.5172 | 0.0665 | 1.0000 | 40421 | 34 |
| ieee_cis | incomplete_native_extraction_timeout | — | — | — | — | — | — |

The observed teacher and student class predictions agree on every retained
partition in the two completed runs. The Online Shoppers teacher predicts
only the negative class; Hotel also has low positive recall. Faithful extraction
therefore does not establish a useful classifier. The extracted trees exceed
CF-RuleShift's 64/3 budget; they are native external references, not compact
capacity-matched competitors. Heuristic execution without CPLEX does not
certify global faithfulness or optimality. Native text thresholds are rounded.

Native BA-Trees predicts classes only. No identity probability, raw AUROC,
log loss or Brier is fabricated from class labels. Platt/isotonic applied to
these two-valued scores are additional calibrated variants fitted only on
D_calibration:

| Dataset | Calibration | AUROC | AP | Log loss | Brier |
|---|---|---:|---:|---:|---:|
| online_shoppers | platt | 0.5000 | 0.1564 | 0.4337 | 0.1320 |
| online_shoppers | isotonic | 0.5000 | 0.1564 | 0.4337 | 0.1320 |
| hotel_booking | platt | 0.5172 | 0.3997 | 0.6570 | 0.2332 |
| hotel_booking | isotonic | 0.5172 | 0.3997 | 0.6569 | 0.2332 |

IEEE-CIS extraction reached the configured 300-second timeout; no result
is reported and no data, feature or teacher reduction was used to force completion.

## TabProbe matched Fast

The approved adaptation uses V3.5 Fast, estimators 1/1/2 and context caps
1000/5000/5000. All original train rows fit discretisation and CBA; outer
splits remain unchanged. Single/pair query populations are 2673, 25409
and 2675588. IEEE-CIS's native pair of dense float64 matrices would require
93.73 GiB. Streaming avoids that allocation and retains the complete query set.

Per-feature reconstruction is essential: cached binary teacher probabilities
cannot replace it. The streaming queries, rule extraction thresholds and
class-rule filtering are checked against the pinned source implementation.

| Dataset | Status | Identity AUROC / AP | Identity LL / Brier | Platt LL / Brier | Isotonic LL / Brier | Rules / max conditions |
|---|---|---:|---:|---:|---:|---:|
| online_shoppers | complete | 0.8712 / 0.5246 | 0.3893 / 0.1232 | 0.2837 / 0.0852 | 0.3074 / 0.0851 | 13 / 2 |
| hotel_booking | pilot_complete_partial_reconstruction | — | — | — | — | — |
| ieee_cis | not_started | — | — | — | — | — |

Online Shoppers: the 13-rule TabProbe CBA student is smaller than the
64-rule CF-RuleShift baseline, but has lower AUROC/AP (0.8712/0.5246 versus
0.9383/0.7890). Calibration improves its probability losses without closing
the ranking-quality gap. This fixed, matched-Fast adaptation is not a claim
about the paper's best configuration. Reconstruction took about 293 seconds
on CPU with one thread; this is not an end-to-end inference benchmark.

## Remaining source blockers

STruGMA head aef24b4b9d0c7337c19d1502593b1213240e8374 imports local modules
read_dataset_for_constraint, utils and truncated_normal that are absent at that
revision. Some utilities exist in earlier history; restoring a consistent runnable
version remains unresolved. No licence file was found at the pinned head.

Bastani's author implementation was not located in the audited paper/project
sources. No ordinary surrogate tree is presented under that method's name.

Audit: all completed BA metrics recalculated from saved full-partition
predictions, split indices and test labels checked, output-tree hashes checked.
Completed TabProbe bundles are independently reloaded and replayed on the
full original test split; all three probability variants and metrics must match.
