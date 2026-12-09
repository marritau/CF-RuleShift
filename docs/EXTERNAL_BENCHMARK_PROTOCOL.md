# External reference protocol

Version `external-2026-12-09-v1`; branch `experiments`; prepared 2026-12-09.

## Direct comparability

The primary benchmark uses exactly the existing Label-only, Probability,
Ranking and Structural data populations, raw feature information and ordered
train/select/calibration/test rows. No further subsampling, few-shot conversion,
feature selection, replacement OpenML dataset or smaller teacher context is
allowed as an undocumented shortcut. The existing IEEE-CIS 30,000-row
temporal-uniform working population is preserved; it is not the full original
590,540-row dataset. Online Shoppers has 12,205 rows after the same deduplication;
Hotel Booking has 119,390 rows.

Full-data artifact verification on 2026-12-09 passed:

| Data | Train | Select | Calibration | Test |
|---|---:|---:|---:|---:|
| Online Shoppers | 7,322 | 2,441 | 1,221 | 1,221 |
| Hotel Booking | 71,912 | 23,660 | 11,903 | 11,915 |
| IEEE-CIS | 18,000 | 6,000 | 3,000 | 3,000 |

The checks cover the four saved split manifests, all six student test prediction
tables (including ranking and structural controls), all train/held-out teacher
tables, teacher configuration and exact teacher probabilities across methods,
data summaries, and equality of the current preprocessing transform to the
saved Label-only transformer. They fit preprocessing only, never a new predictor.
Current raw file SHA256 values and artifact hashes are saved in ignored
`outputs/benchmarks/preparation-2026-12-09-final/*/preflight.json`.
Historical runs did not record raw hashes: this verification cannot certify an
unknown past raw-file checksum. It does establish the listed consistency checks.

## Initial external configuration

`configs/benchmarks/protocol.yaml` contains explicit, provisional fixed reference
settings, with no search and seed 42. These are engineering defaults for the
initial comparison, not tuned performance champions or paper settings. The
existing CF-RuleShift lambdas, pair policy, alpha and context caps stay unchanged.

- LR: C=1, lbfgs, maximum 5,000 iterations. StandardScaler is fitted only inside
  its train pipeline; sparse inputs are not centered.
- ExtraTrees: 300 unrestricted-depth trees, minimum one row per leaf.
- XGBoost: 300 trees, depth 6, learning rate 0.05, no row/column subsampling.
- Compact tree: depth 3, minimum five rows per leaf; at most eight leaves.
  This is a simple reference tree, not a purported 64-leaf capacity match.
- RuleFit: original linear terms retained; 100 trees, tree_size=4, alpha=0.01
  and internal CV disabled. Runtime source inspection established that explicit
  alpha makes the library ignore max_rules, so max_rules is explicitly null.
  This native reference has no 64-rule cap; actual rule/linear-term counts are
  reported. Revision ec61b9331e863896ab4b764d67789d273094cc40 was installed as
  imodels 3.0.4 with mlxtend 0.25.0 in an ignored dependency directory; the API
  check passed. The native probability mapping is preserved without modification.

One CPU thread is specified for the ensemble references. Native external
methods will use their documented architectures. Fixed settings allow an
initial comparison but do not establish superiority over tuned external models.
Any later tuned panel needs a separately fixed budget and selection metric.

## Calibration and artifact contract

The evaluation helper preserves native probabilities exactly as identity,
including endpoints 0 and 1. Platt and isotonic fit on D_calibration only, with
finite clipped probability logits as calibration inputs. All three are reported;
none is chosen from test quality. AUROC, AP, log loss and Brier have the same
definitions as in the existing pipelines. Models with only hard labels require
a separately documented score definition before probability metrics can be
reported. Calibrated AUROC/AP are saved as well, since isotonic can create ties.

Every future full run must save resolved configuration, protocol version, seed,
source revisions, package versions, raw/source artifact hashes, splits, native
and calibrated predictions, calibrators, fitted preprocessor and model. Report
whether the working tree is dirty; a base commit alone does not identify
uncommitted source. Before reuse, validate stored hashes against current files.
Do not overwrite a completed run directory. Repeated inference timing, device
and batch sizes must be shared; prior single-shot timings remain preliminary.

## Preparation command

From the experiments worktree, use the existing environment with this worktree's
`src` at the front of PYTHONPATH. No editable reinstall of another branch is
needed. Example (choose a new output directory for each audit):

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
& '..\CF-RuleShift\.venv\Scripts\python.exe' -m cf_ruleshift.benchmarks.prepare --workspace '..' --output 'outputs/benchmarks/preparation-next' --dataset all
```

The command has no row-cap or split override. A mismatch fails rather than
falling back to a newly sampled dataset. Dependencies and generated files stay
outside tracked source. Tiny fixtures in unit tests verify contracts and are
never benchmark results.

## Remaining external compatibility work

The shared protocol, alignment checks, classical reference adapters and
evaluation contract are implemented. Runtime integration of individual external
papers is not complete. `configs/benchmarks/sources.yaml` records exact source
locks and unresolved prerequisites. These methods remain in scope:

- RuleFit installation and runtime API check passed on 2026-12-09; its native
  fixed-alpha configuration is used in the stage-3 full-data comparison.
- BAT needs a tree teacher; STruGMA needs co-training. Their native teacher is
  disclosed rather than falsely described as the same frozen TabPFN.
- Interaction TabDistill and TabProbe need new conditional/interaction queries;
  they cannot be reduced to the cached class probabilities.
- Neural TabDistill code and Efficient TFM Distillation repository availability
  remain unresolved. No substitute is labelled an official reproduction.
- Neural TabDistill's native few-shot regime is not the primary comparison:
  do not reduce our dataset to make it run. If it cannot support the primary
  population, record the incompatibility. An additional matched few-shot panel
  would require a separately agreed experiment for all relevant comparators.

Stages 4 and 5 resolve these per-method prerequisites. No method is excluded
and no full result is claimed until it passes the common comparability gate.

## TabProbe matched-teacher adaptation

Decision EX-TP-01 (2026-12-10): use TabPFN V3.5 Fast, initially one estimator and
context caps 1000 / 5000 / 5000 for Online Shoppers / Hotel / IEEE-CIS.
Keep the original outer partitions, all training data for discretisation and
CBA fitting, and the complete single/pair query enumeration. This is a
matched-teacher adaptation, not an exact reproduction of the upstream
eight-estimator experiment. Context capping does not reduce the evaluation
population. The native context selection takes the first training rows;
this is retained within the approved caps, rather than silently claiming the
same binary-class sampling used by CF-RuleShift's teacher adapter.

Decision EX-TP-02 (2026-12-10), superseding the IEEE-CIS ensemble size in
EX-TP-01: use two estimators for IEEE-CIS and one each for Online Shoppers and
Hotel. This matches the saved original teacher metadata. No cached teacher
predictions or earlier results are changed. All three use V3.5 Fast and the
context caps fixed in EX-TP-01.

Queries may be generated in batches. For classification, only class-consequent
rules enter native CBA. Keeping antecedent-pass flags and class reconstruction
probabilities instead of the full reconstruction matrix preserves those rules;
equivalence must be checked against the pinned native extractor. Cached binary
teacher predictions cannot replace per-feature reconstruction queries.
For reconstructed features with more than ten categories, the upstream
ManyClassClassifier output-coding wrapper is retained (tabpfn-extensions
0.4.1). Each base Fast classifier uses the dataset's fixed ensemble size; the wrapper may
need multiple encoded classification models. No categories are discarded.

Completed TabProbe classification uses the original CBA M2 rule-selection
algorithm. Native CAR confidence is a percentage, default confidence a
fraction; both are converted to confidence in the predicted class, then
complemented for class 0 to obtain P(y=1). Native class predictions are
preserved separately. Quantile bins are fitted on full train and frozen;
out-of-range held-out values enter the nearest outer training bin. The
native classifier and exported standalone predictor are compared on the
full calibration/test partitions with dummy target values.

Per-feature checkpoints retain the complete query enumeration. Source,
configuration, data and package lineage must match on resume. A change
confined to CBA postprocessing can reuse a reconstruction checkpoint only
after the saved source hash and identical reconstruction AST are verified;
the change is recorded explicitly. No FM inference is repeated for that case.

Optional runtime dependencies: `.[extraction]` (TabPFN 10.3.0,
tabpfn-extensions 0.4.1, psutil 7.1.3). The native BA-Trees executable was
built from its locked source using isolated ziglang 0.13.0, C++11/O3, without
CPLEX. Downloaded source and toolchain stay under ignored `outputs/benchmarks/`.

TabProbe execution (full original population; omit the last argument to finish
all reconstructed features, or resume a saved pilot):

```powershell
& '..\CF-RuleShift\.venv\Scripts\python.exe' -u -m cf_ruleshift.benchmarks.run_tabprobe --workspace '..' --output 'outputs/benchmarks/tabprobe-fast-2026-12-10/hotel_booking' --dataset hotel_booking --stop-after-features 1
```

This command requires the same PYTHONPATH setup used below. Pilot outputs
are explicitly incomplete and never enter a classification result table.

## Stage 3 execution and result verification

Completed 2026-12-09: six external references on each of the three datasets,
18 complete result records. All real-data predictors fit only train. Three
standalone teacher evaluations reuse cached probabilities without new TabPFN
queries. Platt/isotonic use calibration only, and the original native probabilities
are preserved. Test data did not select parameters or trigger model tuning.

Run location: `outputs/benchmarks/stage3-2026-12-09/`. Each dataset includes
preparation lineage and split checks; each model includes probabilities,
metrics, timings, warning records, configuration and saved predictors (teacher
has saved calibrators and cache provenance rather than a new FM bundle).
The audit recalculates metrics for all 36 rows of the combined tables, checks
test identity/labels, and reloads the 15 new trained bundles for prediction
reconstruction on 32 real test rows per model. The checked subset is a serialization
test only; all published metrics use the full test partition.

CSV audit uses `float_precision="round_trip"`. The default pandas parser can
merge adjacent floating-point probabilities and thereby change AUROC ties.
This post-run reader correction requires no model retraining. The run's stored
source hashes describe the source at execution, before the audit correction;
preparation checks for a future run must be refreshed when source hashes change.

Run command (after installing the pinned optional RuleFit dependencies):

```powershell
$env:PYTHONPATH = "$(Resolve-Path .\src);$(Resolve-Path .\outputs\benchmarks\dependencies)"
& '..\CF-RuleShift\.venv\Scripts\python.exe' -u -m cf_ruleshift.benchmarks.run --workspace '..' --output 'outputs/benchmarks/stage3-next' --dataset all
```

Recheck and rebuild tables without training:

```powershell
& '..\CF-RuleShift\.venv\Scripts\python.exe' -m cf_ruleshift.benchmarks.summarize --workspace '..' --root 'outputs/benchmarks/stage3-2026-12-09' --report 'docs/EXTERNAL_BENCHMARK_RESULTS.md'
```

The 18 records have no convergence warnings. Native imodels emits compatibility
warnings about scikit-learn's deprecated penalty parameter; these are saved
without patching the upstream algorithm. Table 1's remaining external papers,
multi-seed comparisons and stronger/tuned FM configurations are not completed
by this initial reference-model slice.
