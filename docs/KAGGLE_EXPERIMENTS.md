# Missing comparisons on Kaggle

Branch: `experiments`. Preparation date: 2026-12-10. No new method families
are introduced: the launch set comes from the report's literature review and
the requested independent-FM / classical / distillation comparisons.

## Launch set

| Method | Missing datasets | Implementation and role |
|---|---|---|
| TabProbe, Fast adaptation | Hotel, IEEE-CIS | Pinned native class-rule extraction and CBA M2; complete single/pair query enumeration; public source plus licensed local TabPFN weights |
| TabICL | All three | Independent pretrained FM; pinned current TabICLv2 checkpoint and code, labelled as v2 rather than an exact ICML-2025 reproduction |
| TabDPT | All three | Independent pretrained FM; pinned current v1.3 weights/code, native retrieval and projection documented below |
| Interaction TabDistill | All three | Pinned native SPEX/FBII interaction search, adapted to the current datasets and Fast teacher, followed by EBM |
| EBM control | Alongside Interaction TabDistill | Same EBM settings and requested interaction count; native label-based automatic interaction selection instead of FM-selected interactions; not an unrelated additional benchmark family |
| BA-Trees | IEEE-CIS, optional CPU retry | Official C++ heuristic, no CPLEX; separate command, excluded from GPU queue because the previous 300-second timeout is already known |

Existing six internal variants, standalone cached TabPFN, LR, ExtraTrees,
XGBoost, compact tree and RuleFit are not rerun by this notebook. Completed
Online Shoppers TabProbe is also excluded from the missing-job queue.

## Exact input population

### Separate sequential TabICL retry

`notebooks/kaggle_tabicl_retry.ipynb` runs only the two failed standalone
TabICL experiments: Hotel Booking, then IEEE-CIS. It uses one GPU worker,
the same frozen inputs and unchanged `gpu.yaml` settings. There is no pilot
truncation or additional sampling. The separate output directory is
`/kaggle/working/cf-tabicl-retry-results`; the downloadable archive is
`cf_tabicl_retry_results.zip`. Child failures do not prevent the final cell
from archiving available results and logs. Sequential execution reduces
concurrent memory demand but does not establish the cause of the earlier
exit code -9 or guarantee that each job fits. No TabPFN token is required.
The original notebook can continue separately if Kaggle permits concurrent
GPU sessions within the account quota.

The private input archive contains 12,205 / 119,390 / 30,000 observations,
partitioned exactly as the published project runs. IEEE-CIS remains the
original 30k working population, not a new reduced subset. The archive is
about 10 MB compressed; the original large CSVs need not be downloaded again
in Kaggle. Export verifies all four original worktrees before saving:

- Raw partition tables in Parquet, including original row identifiers/dtypes.
- The already train-fitted shared feature matrices in CSR/NPZ, with real zeros
  preserved; no new imputation or encoding fit is needed for standalone FMs.
- Binary labels, feature names, split indices and original baseline test IDs/labels.
- Data/artifact lineage from the original audit, and per-file hashes.

`configs/benchmarks/kaggle_input_lock.json` anchors the accepted export in Git.
Loading checks this lock, every file hash, labels, feature counts and split
identity. Merely providing another dataset of the same size is not sufficient.
No project model pickle or credential file is included in the input archive.

Export again only when deliberately updating the accepted input lock:

```powershell
$env:PYTHONPATH = "$PWD/src;$PWD/outputs/benchmarks/dependencies"
& '..\CF-RuleShift\.venv\Scripts\python.exe' -m cf_ruleshift.benchmarks.bundle --workspace '..' --output 'outputs/benchmarks/kaggle-export-next'
```

The current verified archive is
`outputs/benchmarks/kaggle-export-2026-12-10/cf_ruleshift_inputs.zip`.
Upload it as a private Kaggle input, separately from the Git repository.

## Notebook and execution

Open `notebooks/kaggle_missing_comparisons.ipynb` in Kaggle after the branch
has been committed/pushed. Enable Internet and two available CUDA GPUs. The
notebook clones `experiments`, displays the actual commit and creates an
isolated environment reusing the GPU image's PyTorch/CUDA build. Fixed model
dependencies and source revisions are in `kaggle-requirements.txt` and
`sources.yaml`. GPU availability is checked; no silent CPU fallback occurs.

Setup fix 2026-12-10: the Kaggle Python 3.13 image failed in the standard
`venv` ensurepip step, before dependencies or training started. The notebook
now calls `scripts/kaggle_setup.py`: it creates the environment with
`--without-pip --system-site-packages` and uses host pip >=22.3 with `--python`
to install into that isolated interpreter. System ensurepip is never invoked.
An existing partial environment is repaired without deleting directories;
the provided host CUDA/PyTorch installation remains outside the target.
See [pip's interpreter-management documentation](https://pip.pypa.io/en/stable/topics/python-option/).
The setup and local target-only installation are regression-tested; this is
not a claim that the full Kaggle GPU workflow has already passed.

After updating the repository, re-import the updated notebook into Kaggle:
an already imported notebook copy does not update its setup cell automatically.
An existing clean project checkout is refreshed with a fast-forward merge;
local source changes are preserved by stopping rather than overwriting them.
The data archive, input lock, Secrets and experiment settings are unchanged.

Provide `TABPFN_TOKEN` through Kaggle Secrets for TabProbe and Interaction
TabDistill. The account must have accepted the corresponding model licence.
`HF_TOKEN` is optional for public checkpoint downloads; `GH_TOKEN` is optional
if the project repository is private. Tokens are never embedded in commands,
notebook outputs or result archives. Authentication/weights caches are outside
the archived result directory.

Two worker processes each receive one GPU through CUDA_VISIBLE_DEVICES. Jobs
are independent; VRAM is not pooled and no two-times speedup is promised.
Public source clones are prepared before workers start to avoid clone races.

Default `PHASE='pilot'`:

- Standalone FM jobs produce full calibration/test results.
- TabProbe processes one complete reconstructed feature, with all queries.
- Interaction TabDistill explains one train observation using the full fixed
  per-observation query budget; it produces no student metrics in pilot mode.

Inspect pilot time, memory/errors and logs. Set `PHASE='full'` to resume the
same output directory. Finished FMs are skipped; incomplete search/mining
continues from atomic checkpoints. No toy-data result enters the tables.
This setting changes execution length, not the configured final population.

The queue has eleven missing method/dataset jobs. Results, logs and checkpoints
are saved under OUTPUT; `jobs_status.json` separates complete, pilot-only and
failed jobs. Failed runs never receive fabricated metrics. Source, input,
package or GPU-runtime changes require a fresh output directory. An interrupted
single standalone-FM forward is retried in a fresh directory; partial TabProbe
features are recomputed while completed features remain saved.

After a Kaggle session, Save Version or download the notebook's results ZIP.
To continue in a later session, attach the saved outputs, copy them back to
OUTPUT and keep the same inputs/code/runtime. Re-cloning the branch alone does
not restore ignored checkpoints.

## Fixed model settings and methodological distinctions

`configs/benchmarks/gpu.yaml` fixes reference settings before test evaluation.
There is no hyperparameter search on D_select or test, and no selection of one
calibration winner. Identity, Platt and isotonic are reported separately.
Probability-output adapters share `evaluate_probabilities`: identity stays
exact, while Platt/isotonic fit on clipped native logits using D_calibration
only. The earlier CPU TabProbe calibration was aligned to this convention
without any new FM inference; raw predictions/AUROC/AP stayed unchanged.

- TabICL uses eight ensemble views, one ensemble member per inference batch,
  the pinned v2 checkpoint, full train and native memory offloading. Query
  batching does not remove any evaluation rows.
- TabDPT uses its native eight-view ensemble, retains full train in its fitted
  reference/retrieval index and retrieves up to 2048 train examples per query.
  This is native retrieval, not a new sampled training dataset. Its native PCA
  projection uses all input columns if wider than the checkpoint's feature
  width; first-N-column truncation is not used. Compilation and FlashAttention
  are disabled for portability to devices such as T4; all settings are recorded.
- TabProbe uses Fast with estimators 1/1/2 and context caps 1000/5000/5000.
  Native first-training-rows context selection is retained. The final CBA fit
  uses all train rows. GPU query batches are 256, with the complete query set.
- Interaction TabDistill is an explicit Fast adaptation of the paper pipeline,
  not a claim of exact paper-number reproduction. Original raw feature columns
  are SPEX players. Its native train-fitted ordinal encoding is used instead of
  treating one-hot dummy columns as independent original features. Means/modes
  for masking are estimated on train only. The Fast teacher uses the existing
  dataset's ensemble size and context cap, with categorical indices declared.
  Teacher-generation settings match, but its fitted representation is not the
  identical one-hot teacher used for the internal CF-RuleShift methods.
- SPEX uses native FBII, recovery order 5, a requested budget of 1000 masks per
  explained observation raised to the sampler's mathematical minimum when
  necessary, and the native 1000-observation explanation budget. Top ten local
  interactions of orders 2–4 are aggregated by occurrence count; ten global
  interactions are fixed before evaluation. This budget limits interaction
  estimation, not the train/calibration/test population. EBM fits full train.
  Native EBM internal validation/early stopping stays within train; it never
  consumes D_select, D_calibration or test for interaction/parameter selection.
- The EBM control requests the same number of automatically selected terms.
  It is an architecture/control comparison, not a guarantee of matching every
  interaction order or the CF-RuleShift 64/3 budget.

Public external predictors keep native capacity and report it separately.
They do not inherit our student's rule cap. Current updated FM checkpoints
remain labelled with their actual versions, even though the review introduces
the original method papers.

## Methods not queued and concrete reasons

| Method | Current obstacle |
|---|---|
| STruGMA | Pinned official head imports absent local modules; a consistent complete implementation has not been recovered |
| Bastani extraction | Author-linked implementation not located in the audited sources; ordinary surrogate-tree fitting is not substituted |
| Neural TabDistill | No author code located; requires representation-to-MLP parameter generation and transformer fine-tuning, not a generic soft-label MLP |
| Efficient TFM Distillation | Anonymous git ls-remote recheck on 2026-12-10 returned Repository not found; no substitute is labelled an official reproduction |

These are unresolved comparisons, not evidence that the paper methods fail or
an assertion that their source can never become available. They remain visible
in the benchmark plan; the executable queue contains only prepared methods.

Optional BA-Trees CPU retry (set timeout deliberately, not as model selection):

```bash
python -m cf_ruleshift.benchmarks.run_born_again --bundle /kaggle/working/cf-inputs --output /kaggle/working/ba-ieee-retry --timeout 3600
```

No CPLEX means no claimed global-faithfulness/optimality certificate. Timeout
means no completed student result, not a zero metric.

## Verification completed locally

All three real input bundles pass Parquet/CSR round trips and identity checks.
Official TabICL/TabDPT imports and their adapter API signatures were inspected.
Pinned public weight files returned HTTP 200, were downloaded and loaded.
Both models performed CPU forward on two real held-out observations with the
full 7,322-row Online Shoppers train. These API smoke checks used one ensemble
view, computed no benchmark metrics and do not replace the configured
eight-view/full-test GPU comparisons. A dependency-resolution dry run passed
without installing into the original three-method environment.
A real Online Shoppers SPEX/FBII pilot ran through the Fast teacher. Native EBM
fit and full-test saved-predictor replay passed on the actual original Online
Shoppers partitions; this does not complete the 1000-row interaction search.
Notebook JSON/Python cells, queue construction and integrity checks are tested.

CUDA kernels, peak GPU memory, Kaggle dependency installation and full FM
predictions have not been verified on this CPU-only computer. Pilot mode is
the first GPU acceptance check; this document does not claim GPU results exist.
