# Ranking transfer: implementation protocol

Status: implemented and run under the current protocol on all three datasets in
`method/ranking-transfer`.

## Controlled change relative to baseline

The method reuses the baseline splits, train-fitted preprocessing, complete
candidate-rule dictionary, binary rule matrices, regularisation, post-training
top-64 budget, and three parallel calibration variants. Only the training loss
receives an additional pairwise signal.

For every training positive `i`, labels fix the desired direction against a
selected negative `l`:

`y_i=1, y_l=0 => z_s(x_i) > z_s(x_l)`.

The teacher does not define or reverse this direction and the student does not
copy the teacher's complete ordering. Using leakage-controlled out-of-fold
teacher probabilities, the fixed pair policy adds:

- the 16 negatives with the largest teacher positive-class probability;
- 16 random negatives from the remaining negative rows.

The pair weight is 1 when `p_T(i) > p_T(l)` and 0.25 otherwise. The objective is

`L_sup + 0.2 L_rank + 0.0025 sum_j sqrt(length_j)|beta_j| + 0.5e-4 ||beta||^2`,

where `L_rank` is the mean teacher-weighted logistic pair loss. The numerical
constants and pair policy are fixed, not selected on validation. `D_select`
only reports the AUROC cost of top-64 truncation.

The supervisor comments fix the pairs, direction, weights, and `beta`, but do
not explicitly state the analytic pair-loss family or its denominator. The
current implementation uses the standard mean logistic pair loss
`mean(w_il * log(1 + exp(-(z_i-z_l))))`. This is the only Ranking-specific
method detail still requiring confirmation against the supervisor's reference
implementation; it is not tuned on validation.

The required no-teacher ranking control is run on the same rule matrix with the
same fixed beta and the same number of pairs per positive. Its negatives are
sampled uniformly and all pair weights are one. This separates the benefit of
adding a pairwise loss from the benefit of teacher-guided negative selection
and weighting. Both variants receive the same complete validation/test,
complexity, calibration, prediction, active-rule, and top-64 diagnostic outputs
under `teacher_guided/` and `no_teacher/` respectively.

Both the full penalised model and the post-training top-64 model are reported.
Any earlier exploratory metrics predate this symmetric two-variant protocol
and must not be presented as its results; a new full run is required.

Identity, Platt, and isotonic calibration are fitted/reported independently;
there is no winning calibration method. At inference, the compact rule student
uses only its retained rules, coefficients, intercept, and selected calibrator;
TabPFN is not loaded.

For real runs, Ranking does not recompute TabPFN predictions. It loads the
saved OOF and held-out prediction tables from the corresponding Probability
run. The loader requires identical split indices, row indices, labels, fold
IDs, and teacher configuration. This implements the supervisor requirement to
compare transfer mechanisms with the same concrete teacher signal, not merely
the same nominal context cap. A fake injected teacher remains available only
for isolated tests.

## Verification

- exact pair directions, hard-negative membership, disjoint random negatives,
  and 1/0.25 weights are unit-tested;
- the analytic ranking gradient is checked against finite differences;
- setting ranking beta to zero reproduces the label-only optimiser;
- the integration test verifies artifacts, the rule budget, parallel
  calibration, and teacher-free deployment.

## Decision provenance

- Pair direction, 16 hard plus 16 random negatives, weights 1/0.25, and fixed
  `beta=0.2` are supervisor corrections relayed by the user on 2026-11-28/29.
- The no-teacher Ranking control is required by the agreed unified protocol
  (`docs/METHOD_SPEC.md`, decisions D-010 and D-011).
- Split equality, complete symmetric reporting, fail-fast configuration checks,
  exact teacher-artifact reuse, and explicit pair-index validation are
  engineering safeguards implementing those decisions; they are not
  additional research variants.
