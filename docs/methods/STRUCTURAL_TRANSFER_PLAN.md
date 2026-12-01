# Structural Transfer

Status: implemented, tested, and run under the current protocol on all three
datasets in `method/structural-transfer`.

## Primary comparison

Structural Transfer changes only the candidate rule dictionary. It reuses the
baseline data partitions, train-fitted preprocessing, label-derived pool,
sparse logistic student, fixed regularisation, post-training top-64 budget and
three parallel calibration variants.

The already saved three-fold out-of-fold TabPFN probabilities are reused from
Probability Transfer. They are not recomputed in this branch. Shallow
ExtraTrees and XGBoost regressors fit these probabilities on the training rows;
their paths become teacher-derived rules. These rules are merged with the
label-derived rules and jointly filtered. The complete resulting binary matrix
is built before student fitting.

The student coefficients are still fitted only from ground-truth labels:

`L = mean_BCE + 0.0025 sum_j sqrt(length_j)|beta_j| + 0.5e-4 ||beta||^2`.

After optimisation, at most 64 non-zero rules with the largest coefficient
norms are retained. No unregularised refit is performed. Identity, Platt and
isotonic probabilities are fitted and reported in parallel. The teacher is not
needed at inference.

## Capacity-matched control

The primary merged dictionary can be larger than the baseline dictionary.
Therefore a required control has exactly the baseline candidate count and the
same rule-length histogram. Teacher-derived candidates are retained first
inside each length quota and remaining places are filled with label-derived
rules. The primary comparison and this control are both reported; otherwise an
improvement could be caused only by a larger search space.

## Deferred ablations

ExtraTrees-only, XGBoost-only and their union are additional source ablations
requested for the wider experiment matrix. They are deliberately not mixed
into this first primary Structural run. Sensitivity to multiple rule budgets,
labelled-data sizes and teacher context sizes is also deferred.

## Invariants checked by code

- baseline, teacher artifacts and Structural use identical split indices;
- saved teacher rows, labels, folds and configuration match the current run;
- every candidate and active rule has at most three conditions;
- the compact model has at most 64 active rules;
- the `0.002` validation AUROC difference is diagnostic only;
- full penalised and post-budget metrics are both stored;
- deployment artifacts contain no teacher model.
