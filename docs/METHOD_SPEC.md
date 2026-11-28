# CF-RuleShift implementation decisions

Updated: 2026-11-28

This file records implementation decisions that must remain stable across the
baseline and the three transfer branches.

## Fixed decisions

| ID | Decision | Origin |
|---|---|---|
| D-001 | The baseline is label-only; it receives no teacher probabilities, ranking pairs, pair weights, or teacher-generated rules. | User correction 2026-11-28 |
| D-002 | The binary rule matrix is built for the complete filtered candidate dictionary before applying the 64-rule budget. | User correction 2026-11-28 |
| D-003 | The label-only objective uses length-weighted group-lasso with weight `sqrt(rule_length)` and ridge, with `lambda=0.0025` and `rho=1e-4`. | User correction 2026-11-28 |
| D-004 | The rule budget is applied after optimisation by retaining up to 64 rules with the largest coefficient norm. No unregularised refit is performed. | User correction 2026-11-28 |
| D-005 | Probability calibration compares identity, Platt, and isotonic using three-fold out-of-fold evaluation. | User correction 2026-11-28 |
| D-006 | The reference candidate-pool range 1016–1275 is diagnostic and must not be enforced by positional truncation. Counts are recorded by source and processing stage. | User correction 2026-11-28 |
| D-007 | `alpha=0.5` and `tau=1` belong to probability transfer; `beta=0.2` and the 16 hard + 16 random negative policy belong to ranking transfer. They are not baseline parameters. | User correction 2026-11-28 |
| D-008 | The active-rule budget means **at most** 64 rules. If the penalised model has fewer than 64 non-zero coefficients, all non-zero rules are retained and the model is not padded with zero-coefficient rules. | User decision 2026-11-28 |

## Cross-method invariants

- All variants use the same data partitions and preprocessing.
- Probability and ranking variants reuse the baseline candidate-rule matrix.
- Structural transfer may change rule-pool construction or prioritisation.
- Test data is used once for final evaluation only.
- The rule-length limit of three and active-rule budget of 64 are current
  experimental settings, not proven optima.

## Open items

| ID | Item | Current implementation default |
|---|---|---|
| O-002 | Exact role of `D_select` once regularisation parameters are fixed. | Report full-versus-top-64 AUROC and the 0.002 equivalence diagnostic; never relax the fixed budget. |
| O-003 | Metric for calibration-method selection was not explicitly stated. | Three-fold out-of-fold log loss, because calibration concerns probability quality. |
| O-004 | Whether calibration CV for temporal datasets must preserve chronology. | Stratified three-fold CV inside the calibration partition. |

## Planned branch sequence

1. Complete and verify the baseline, regenerate metrics, and merge it into main.
2. Implement probability, ranking, and structural transfer in separate branches
   with method-specific loss code isolated from shared pipeline code.
3. Record metrics in each method README or clearly separated README section.
4. Update the Overleaf methodology and limited intermediate results.
5. Update the presentation diagrams and explanations.

## Shared pipeline boundary

- `pipelines/common.py` owns dataset loading, fixed splits, train-fitted
  preprocessing, the label-derived candidate-rule pool, and the corresponding
  matrices for train, `D_select`, calibration, and test.
- `pipelines/train_baseline.py` owns only baseline student fitting, calibration,
  evaluation, and baseline-specific artifacts.
- Probability and ranking branches must call `prepare_experiment()` and
  `build_baseline_rule_matrices()` unchanged so that they receive the same rule
  representation as the baseline.
- Structural transfer may replace the rule-pool builder but must reuse the same
  prepared data partitions and downstream budget/evaluation protocol.
