# Probability Transfer: implementation plan

Status: **IMPLEMENTED; CORRECTED PROTOCOL RUN ON ALL THREE DATASETS**
Branch: `method/probability-transfer`  
Baseline commit: `5948dea`  
Updated: 2026-12-01

## 1. Objective

Implement the first CF-RuleShift variant in which the compact rule student is
trained from both ground-truth labels and leakage-controlled probabilities of a
tabular foundation-model teacher.

The experiment must isolate one change relative to the label-only baseline:
the student training objective receives an additional probability-transfer
signal. Data partitions, preprocessing, the candidate-rule dictionary, the
binary rule matrices, the student architecture, and the rule budget remain
unchanged. Under the corrected calibration protocol, identity, Platt, and
isotonic are reported in parallel rather than selecting a winner. The baseline
must later adopt the same reporting protocol before final like-for-like metric
comparisons are produced.

The resulting student must remain independently deployable. The teacher is
used during training only and is not called at inference time.

## 2. Fixed method contract

The following requirements are already fixed for this branch:

1. Use the same train, `D_select`, calibration, and test rows as the baseline.
2. Reuse `prepare_experiment()` and `build_baseline_rule_matrices()` from
   `pipelines/common.py` without changing their behaviour.
3. Fit common preprocessing on the complete training partition only. Teacher
   cross-fitting excludes rows and labels from the teacher context; it does not
   repeatedly refit the unsupervised preprocessing for every teacher fold.
4. Use TabPFN-3.5-Fast as the initial teacher implementation behind a teacher interface
   that can later support TabICL or TabDPT.
5. Produce one out-of-fold teacher probability for every training row using
   three-fold cross-fitting. For each fold, its rows and labels are excluded
   from the context used to predict that fold.
6. Draw teacher context only from the training partition. The provisional local
   TabPFN-3.5-Fast protocol applies a deterministic stratified cap after
   excluding the queried fold: 1,000 rows for Online Shoppers and 5,000 rows
   for Hotel Booking and IEEE-CIS. These dataset-specific computational settings
   must remain identical across transfer methods on the same dataset. They are
   explicit in configuration and run metadata, are not claimed to be optimal,
   and remain open for supervisor review and sensitivity analysis. No
   student-training row is removed from OOF prediction.
   Use one estimator where it covers every prepared feature. IEEE-CIS uses two
   estimators because one V3.5-Fast estimator covers at most 768 of its 1,170
   prepared features.
7. Keep `alpha=0.5` and `tau=1` fixed. They are not selected on validation.
8. Keep the baseline regularisation fixed: `lambda=0.0025` and `rho=1e-4`.
9. Build the student matrix over the complete filtered baseline rule pool and
   apply the active-rule budget only after optimisation.
10. Retain at most 64 non-zero rules by coefficient norm. Do not pad a model
    that has fewer than 64 non-zero coefficients.
11. Report identity, Platt, and isotonic calibration as parallel prespecified
    variants after post-selection. Platt and isotonic are fitted once on the
    complete calibration partition; identity requires no fit. No winner is
    selected by cross-validation or after observing test metrics.
12. Use test once for final baseline-versus-transfer evaluation.

## 3. Data flow

```text
fixed data partitions
        |
        +--> shared train-fitted preprocessing
        |          |
        |          +--> shared baseline candidate-rule pool
        |          |          |
        |          |          +--> R_train, R_select, R_cal, R_test
        |          |
        |          +--> teacher-compatible training features
        |                     |
        |                     +--> 3-fold teacher cross-fitting
        |                              |
        |                              +--> p_teacher_oof for every train row
        |
ground-truth y_train ------------------+
                                       |
                                       v
                         probability-transfer objective
                                       |
                              sparse coefficients
                                       |
                            post-training top-64
                                       |
                         calibration on calibration split
                                       |
                          independently deployable student
```

For training observation `i`:

- `y_i` is its ground-truth binary label;
- `p_i^T` is the out-of-fold probability produced by the teacher without the
  row or its label in the teacher context;
- `p_i^S` is the probability produced by the compact rule student.

At `tau=1`, the proposed soft-target loss is binary cross-entropy with a soft
teacher target:

```text
L_prob = -mean_i [p_i^T log(p_i^S) + (1-p_i^T) log(1-p_i^S)].
```

The probability term changes coefficient estimation but does not add teacher
features or teacher rules to the final model.

## 4. Objective convention

The proposal writes the predictive terms additively and gives the probability
term its own component weight. The implemented working convention is therefore:

```text
L_sup + alpha * L_prob,
```

The baseline regularisation is added after the predictive part in both cases:

```text
+ lambda * sum_j sqrt(rule_length_j) * abs(beta_j)
+ 0.5 * rho * ||beta||_2^2.
```

with fixed `alpha=0.5` and `tau=1`. The configuration records
`loss_combination: additive`; the alternative convex blend remains available as
an explicit code path but is not used in the reported experiment.

## 5. File boundaries

The branch should add method-specific files instead of editing baseline files:

```text
src/cf_ruleshift/
  teachers/
    protocol.py                 teacher fit/predict contract
    cross_fitting.py            leakage-controlled OOF prediction orchestration
    tabpfn.py                   TabPFN adapter only
  models/
    probability_transfer.py     probability objective and optimiser
  pipelines/
    train_probability_transfer.py  thin probability-transfer orchestration

configs/
  online_shoppers_probability_transfer.yaml
  hotel_booking_probability_transfer.yaml
  ieee_cis_probability_transfer.yaml

tests/
  test_teacher_cross_fitting.py
  test_probability_transfer.py
  test_probability_pipeline_smoke.py

docs/methods/
  probability_transfer_results.md
```

`pipelines/common.py`, `models/baseline.py`, and
`pipelines/train_baseline.py` form the baseline comparison contract. They should
not be modified in this branch unless a verified shared bug makes the change
unavoidable. Any such change must be committed separately so it can be
cherry-picked into the other method branches before merging.

## 6. Implementation stages

### Stage P1. Teacher contract and cross-fitting

- Define a small teacher interface accepting context features, context labels,
  and query features and returning positive-class probabilities.
- Implement deterministic three-fold assignment from the project seed.
- For each fold, use the other two folds as labelled context and predict the
  held-out fold.
- Restore predictions to original training-row order.
- Validate that every row receives exactly one finite probability in `[0, 1]`.
- Record fold membership and teacher predictions as reproducibility artifacts.

Output:

- `teacher_oof_train.csv`;
- `teacher_predictions_select.csv`;
- `teacher_predictions_calibration.csv`;
- `teacher_predictions_test.csv`;
- teacher discrimination and probability-quality metrics.

### Stage P2. TabPFN adapter

- Keep TabPFN imports inside the adapter so baseline installation and tests do
  not require the teacher dependency.
- Convert the shared preprocessed representation into the teacher's supported
  input format without changing row membership.
- Keep the CPU context cap explicit and deterministic; record both received and
  used context sizes for every cross-fitting fold and the final teacher fit.
- Pin the installed teacher package version in the run manifest.

No fallback teacher may be substituted in a real experiment. A deterministic
fake teacher is allowed only in unit and smoke tests.

### Stage P3. Probability-transfer student

- Reuse the baseline binary matrices and rule lengths.
- Add the soft-target loss and its gradient to the existing smooth predictive
  objective.
- Retain the same length-weighted sparsity proximal step and ridge gradient.
- Keep the intercept unregularised, matching the baseline.
- Select at most 64 rules by coefficient norm after optimisation.
- Do not refit the truncated model.

### Stage P4. Calibration and evaluation

- Fit Platt and isotonic calibration on the complete calibration partition and
  retain identity as the unmodified sigmoid probability after top-64 selection.
- Save raw scores and probabilities for all three calibration variants.
- Compare probability transfer against the baseline using identical test rows.
- Report AUROC, Average Precision, log loss, Brier score, active-rule count,
  total conditions, runtime, and all reported calibration methods.
- Report teacher metrics separately; teacher performance is context for
  interpreting transfer and is not a replacement for the baseline comparison.

### Stage P5. Dataset runs and results

- Run Online Shoppers first as the integration experiment.
- Run Hotel Booking and the fixed IEEE-CIS subset only after the Online
  Shoppers artifacts and leakage checks pass.
- Write method results to
  `outputs/<dataset>/probability_transfer/`.
- Record the final metrics in
  `docs/methods/probability_transfer_results.md` without editing the main
  README until the method branch is ready to merge.

## 7. Required tests

1. **Cross-fitting exclusion:** a spy teacher verifies that no query row or its
   label appears in the context used for that row.
2. **OOF coverage:** every training row is predicted exactly once and output
   order matches the fixed split indices.
3. **Probability bounds:** all teacher probabilities are finite and within
   `[0, 1]`.
4. **Soft-loss value:** a hand-calculated toy example matches the implemented
   `L_prob`.
5. **Gradient check:** analytical smooth gradients match finite differences on
   a small matrix.
6. **Shared representation:** the probability pipeline receives the same rule
   texts, order, lengths, and matrix-column count as the baseline for the same
   configuration and seed.
7. **Budget:** the final model contains at most 64 non-zero rules and every rule
   contains at most three conditions.
8. **Reconstruction:** intercept plus active-rule contributions reconstructs
   the pre-calibration score exactly.
9. **Teacher-free inference:** prediction succeeds from the saved student,
   preprocessor, rule transformer, and all three calibrators without loading
   TabPFN.
10. **No test leakage:** test is absent from teacher contexts, optimisation,
    rule filtering, top-k selection, and calibration.
11. **Pipeline smoke test:** a fake teacher exercises the complete pipeline
    without downloading a foundation model.
12. **TabPFN integration test:** an explicitly marked optional test verifies the
    real adapter when the pinned teacher dependency is installed.

## 8. Run artifacts

Each probability-transfer run should save:

- resolved configuration and seed;
- fixed split indices;
- teacher package/version and teacher configuration;
- cross-fitting fold assignments;
- teacher OOF and held-out predictions;
- teacher metrics;
- student raw and calibrated metrics;
- baseline comparison on the same test indices;
- active rules and coefficients;
- candidate-pool and rule-matrix fingerprint;
- optimisation convergence information;
- timings;
- serialized student deployment bundle without the teacher.

The fingerprint must be identical to the baseline fingerprint for probability
transfer. A mismatch is a failed invariant, not a dataset-specific adaptation.

## 9. Merge strategy

To keep the later merge into `main` conflict-free:

1. Add new teacher, model, pipeline, configuration, test, and result files.
2. Avoid edits to baseline implementation files.
3. Keep method metrics in the method-specific results document during
   development.
4. Use small commits in this order: teacher contract, cross-fitting, TabPFN
   adapter, probability objective, pipeline, tests, real metrics, documentation.
5. Merge the completed branch into `main` before starting combined-method work.
6. Add only a short summary and link to the main README during the final merge.

## 10. Completion criteria

The probability-transfer branch is complete only when:

- the additive loss-combination convention for `alpha` has been recorded;
- all required unit and smoke tests pass;
- teacher cross-fitting leakage checks pass;
- the candidate representation matches the baseline exactly;
- all three dataset runs complete under the fixed protocol, or a documented
  teacher limit blocks a dataset;
- final student models satisfy the 64/3 budget;
- saved students run without the teacher;
- method-specific metrics and limitations are documented;
- the branch contains no unrelated baseline changes.
