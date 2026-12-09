# External benchmark: scope and implementation audit

Audit date: 2026-12-09. Branch: `experiments`. Base: main `5726b01`.

## Scope and status

The benchmark adds the standalone foundation model, classical predictors and
the methods represented in Table 1 of the status report to the existing
CF-RuleShift comparisons. The requested scope was confirmed on 2026-12-09.
This document records the source audit and the shared stage-2 preparation.
The data/alignment checks have been executed on the full existing comparison
populations. Stage 3 is complete for the standalone cached FM, four classical
references and RuleFit on all three datasets. Other external paper methods
remain at source-audit status. Full results:
[`EXTERNAL_BENCHMARK_RESULTS.md`](EXTERNAL_BENCHMARK_RESULTS.md).
The stage-2 implementation and evidence are in
[`EXTERNAL_BENCHMARK_PROTOCOL.md`](EXTERNAL_BENCHMARK_PROTOCOL.md).

Existing experiments remain valid preliminary internal comparisons; this is
the previously missing external comparison block. The current method branches
are not merged into this worktree. Their results must be imported by verified
artifact references rather than rerunning or overwriting them implicitly.

## Candidate matrix

| ID | Method / report reference | Implementation source | Initial action | Main constraint |
|---|---|---|---|---|
| FM | TabPFN V3.5 Fast | Existing teacher adapter and saved Probability outputs | Validate saved held-out predictions, indices and metadata; evaluate standalone teacher | Results describe the existing capped-context teacher, not unrestricted full-train TabPFN |
| ML-LR | Logistic regression | scikit-learn | Add label-only predictor | Proposed classical baseline; fix scaling and regularisation before test |
| ML-ET | ExtraTrees | scikit-learn | Evaluate a standalone label-trained ensemble | Rule-generator settings are not automatically a strong tuned baseline |
| ML-XGB | XGBoost | XGBoost | Evaluate a standalone label-trained ensemble | Fix a fair search/default policy before test |
| TREE | Compact decision tree | scikit-learn | Add a label-trained tree | Depth/leaf budget still to be specified; 64 leaves and depth 3 are different constraints |
| RFIT | RuleFit [3] | https://github.com/csinva/imodels | Use RuleFitClassifier as a third-party implementation | Standard RuleFit includes linear terms; do not silently remove them or relabel our baseline as RuleFit |
| EXTRACT | Bastani et al. [8], arXiv:1705.08504 | Paper: https://arxiv.org/abs/1705.08504 | Locate an author-linked implementation or establish a paper-based reproduction specification | Active sampling creates new oracle queries; an ordinary tree fitted on saved probabilities is not this algorithm. Official code not located in this audit |
| BAT | Born-Again Tree Ensembles [9] | https://github.com/vidalt/BA-Trees | Compile official example; then adapt forest serialization | Requires a tree-ensemble teacher, not direct TabPFN access; C++ compiler required |
| STRUGMA | Co-learning with STruGMA [10] | https://github.com/gerald4/Co-learning_with_STruGMA | Audit dependencies, licence and differentiable co-training example | Jointly changes black-box and explanation; frozen TabPFN output imitation is not the original method |
| TD-NN | TabDistill [15], arXiv:2511.05704v2 | https://arxiv.org/html/2511.05704v2 | Resolve code availability and intermediate-representation access | Generates neural-network weights from transformer representations and fine-tunes the transformer; not ordinary soft-label MLP distillation. Public author code not located in this audit |
| TD-GAM | Interaction TabDistill [16], arXiv:2604.13332v1 | https://github.com/Clouddelta/tab-distill | Inspect interaction-search and downstream EBM pipelines | New teacher interaction queries; repository supports v2/v2.5/v2.6/v3, not an already verified V3.5 Fast adapter |
| TFM-KD | Efficient TFM distillation [17], arXiv:2610.01435v1 | Paper-listed https://github.com/nums-ai/TFM_Distillation | Resolve unavailable repository before implementing | GitHub returned Repository not found on 2026-12-09; this does not establish permanent absence. Paper recipe uses full-context observed and synthetic queries |
| PROBE | TabProbe [18] | https://github.com/DiTEC-project/tabprobe | Inspect rule miner plus CBA/CORELS downstream classification | Numeric discretisation and per-feature conditional reconstruction require fresh FM queries; binary class predictions cannot replace them |
| CFR | CF-RuleShift | main plus Probability, Ranking and Structural branches | Reuse existing six-variant results after artifact checks | Keep current fixed internal protocol unchanged |

All rows remain in scope. A blocker is not an approved exclusion. ML model
choices above are proposed concrete representatives, not separately prescribed
models. The extraction family [8–10] has been expanded into three distinct
methods rather than treated as one interchangeable surrogate tree.

## Verified source revisions

These are HEAD observations from `git ls-remote <URL> HEAD` on 2026-12-09,
not installed versions or claims of paper-version equivalence.

| Repository | Revision | Availability / licence evidence |
|---|---|---|
| csinva/imodels | ec61b9331e863896ab4b764d67789d273094cc40 | Public source; inspect LICENSE at this revision before reuse |
| vidalt/BA-Trees | 39cd89130d7d950791fc6b1ae802debadd91a300 | Public source; README states MIT |
| gerald4/Co-learning_with_STruGMA | aef24b4b9d0c7337c19d1502593b1213240e8374 | Public source; README identifies official implementation; reuse licence unresolved |
| Clouddelta/tab-distill | 64214da0edf7eef6e8bf645332471d78b30345e8 | Public source; licence must be checked; author attribution in README matches [16] |
| DiTEC-project/tabprobe | 28827bf05726aac884c1ae63777bdd5ccba5fac7 | Public source; repository lists MIT |
| nums-ai/TFM_Distillation | No revision obtained | Paper link verified; repository unavailable during audit |

To reproduce a source checkout, clone the listed URL into a separate ignored
dependency directory and checkout the exact revision in this table. Never copy
an external repository into tracked project files without resolving licensing.

## Method-specific feasibility findings

- RuleFit: documented `RuleFitClassifier` provides probability prediction and
  includes original linear features by default. Its native fitting/selection
  policy must be explicitly configured; it must not inherit hidden CV simply
  because the library defaults enable it. API evidence:
  https://csinva.io/imodels/rule_set/rule_fit.html .
- BA-Trees: README describes g++/make and a Windows build with MinGW or Visual
  Studio. CPLEX is optional, but the README warns that its heuristic
  faithfulness certification is disabled without CPLEX. Report that distinction.
  Native outputs reproduce ensemble decisions; check whether meaningful
  probabilities exist before promising log loss, Brier or Platt calibration.
- STruGMA: official code contains `STGMA_fast.py`, `co_training/` and neural
  architectures. The paper jointly constrains the black-box and explanation:
  https://proceedings.mlr.press/v161/nanfack21a.html . Native co-training and
  a fixed-teacher adaptation would be different experiments.
- Neural TabDistill: paper section 2 targets very small labelled samples and
  representation-to-parameter projection. A compatible transformer checkpoint,
  intermediate activations and gradient access must be established. Native
  few-shot regime is not a reason to shrink the primary benchmark. Applicability
  to the existing full comparison population must be established first.
- Interaction TabDistill: observed README pins Python >=3.12 (3.13 recommended),
  TabPFN 8.2.0 and PyTorch 2.9.1; recommends CUDA for interaction search.
  `uv.lock` is the environment source; isolate it from the existing project venv.
  Preserve the paper version when reproducing; a V3.5 Fast port is a separately
  labelled adaptation. Runtime compatibility is not yet tested.
- Efficient TFM distillation: paper abstract describes teacher-only targets on
  observed and synthetic queries with full labelled training context. Existing
  OOF targets cannot silently substitute for that recipe. The target row may
  occur in training context; distinguish this training-target choice from any
  use of held-out labels, which remains prohibited.
- TabProbe: README exposes a pandas wrapper and CBA/CORELS classification
  experiments; numerical data require discretisation. Fit bins and mining on
  training data only, then freeze them. Check native class-score availability,
  platform requirements for CORELS/pyARC, and treatment of the target column.
  GPU recommendations in upstream scripts are not measured project requirements.

## Stage 2: protocol and adapter preparation

1. Validate cached teacher predictions and existing run lineage without training.
   Align by row identifiers; verify splits, preprocessing and context configuration.
2. Freeze external defaults or an equal documented tuning budget on D_select.
   Existing CF-RuleShift parameters stay fixed. Do not select from test results.
3. Use the same raw feature information and outer partitions. Permit documented
   train-fitted method-specific transforms where required by native algorithms.
4. Define two views: native external methods and, where meaningful, a separately
   labelled complexity-matched variant. Neural students do not inherit a rule cap.
5. Add isolated adapters under `src/cf_ruleshift/benchmarks/`, configurations
   under `configs/benchmarks/`, method tests and one artifact contract. Keep
   downloads, environments, generated queries and predictions outside tracked files.
6. Resolve code/licence blockers and native probability support before declaring
   all methods ready. No unapproved substitutions or exclusions.

## Subsequent execution order and acceptance

| Stage | Work | Completion criterion |
|---|---|---|
| 1 | Source audit and candidate matrix | Every Table 1 family mapped to concrete sources or explicit unresolved blockers; complete in this document |
| 2 | Shared protocol and adapters | Shared protocol, fixed initial reference configurations, source locks and real-data alignment implemented and checked; per-paper runtime prerequisites remain explicit gates for stages 4/5 |
| 3 | FM / ML / tree / RuleFit | COMPLETE 2026-12-09: 18 external results, three datasets, native/Platt/isotonic predictions, repeated CPU inference, saved bundles and independent prediction/metric checks |
| 4 | Extraction and rule-mining methods | Native smoke examples pass; adaptations documented; full results or concrete blockers |
| 5 | External FM distillation | Same checks for TD-NN, TD-GAM and TFM-KD; GPU use based on measured pilot cost |
| 6 | Critical result review | Leakage, probability semantics, complexity, cost and lineage checked; repeated-run design fixed |
| 7 | Consolidation | README/result tables, report and presentation reflect actual experiments and limitations |

For all probability-producing models publish native probabilities and separate
Platt/isotonic variants fitted on D_calibration, with AUROC, AP, log loss and
Brier. For label-only outputs explicitly report unavailable probability metrics
instead of inventing scores. Inference measurements use the same device, batch
sizes and repeated timing protocol. Similarity to a teacher is meaningful only
with the relevant teacher identified; rules/conditions/features and activations
apply only where the representation supports them.

## Open decisions before full runs

Stage-4 update (2026-12-10): native BA-Trees completed Online Shoppers and Hotel;
IEEE-CIS extraction reached the 300-second timeout, with no reduced substitute.
See `EXTERNAL_EXTRACTION_RESULTS.md` for audited metrics and source blockers.
TabProbe matched Fast / estimators 1/1/2 / caps 1000/5000/5000 is approved under
EX-TP-01 and EX-TP-02 in `EXTERNAL_BENCHMARK_PROTOCOL.md`. Full-query streaming and native
CBA integration are implemented; execution remains in progress. Stage 4 is
not closed by the two completed BA runs or by resource profiles alone.

Kaggle preparation (2026-12-10, requested): implement only the available,
relevant remaining methods and independent teacher comparisons. Portable
audited inputs, TabProbe CUDA entry point, standalone TabICLv2 / TabDPT v1.3,
native SPEX/FBII-to-EBM integration and a paired EBM control are prepared in
`experiments`. Model/code versions are pinned. The two-GPU notebook starts
with pilots and retains the original outer data/splits. CPU-only validation
does not close the pending CUDA/full-data execution stages. See
`KAGGLE_EXPERIMENTS.md` for exact adaptations, gates and unsupported sources.

- Initial external references use explicit fixed settings without search; a tuned panel and its budget remain separate future decisions.
- Compact tree uses depth 3; an additional capacity-matched RuleFit configuration is not part of the current primary panel.
- Resolution of missing TD-NN / TFM-KD code and Bastani author implementation.
- Whether native BAT and co-learning STruGMA comparisons need an additional
  TabPFN adaptation; native results remain separately identifiable.
- TD-NN applicability to the unchanged full comparison data population; any additional few-shot panel needs separate agreement.
- Exact GPU availability, query budgets and timeout policy, informed by pilots.
- Licensing and class-probability interfaces not yet verified by runtime tests.

The existing internal protocol is not silently replaced by any of these open
decisions. No training, dependency installation, commit or push occurred in stage 1.
