# Baseline-Grounded Evaluation of Next-Recorded-Interval Traffic Count-Proxy Prediction

Research code and archived evidence for **IDEA HCI 2027, Paper ID 1571390478**.
The target is a weighted-count proxy at the next recorded interval, not physical
traffic density or necessarily a five-minute forecast.

Repository: https://github.com/Lwrance13/idea-hci-1571390478-reproducibility  
Versioned release: https://github.com/Lwrance13/idea-hci-1571390478-reproducibility/releases/tag/v1.0

This is a scoped research archive, **not a claim of full reproducibility**.
Publication preparation does not repeat training, tuning, or any experiment.
The three conference documents are delivered separately; the release provides
code and the `WEIGHT_SENSITIVITY_REPRODUCTION.zip` asset.

## What is available, verified, and not rerun

| Component | Available evidence | Verification and limits |
|---|---|---|
| Preprocessing, features, labels, splits | Original Notebook 0 builder; Phase 2-5 tables | Source/input availability; raw-to-split pipeline not rerun for this release |
| Original model comparison | Notebook B builder; per-seed Kaggle tables; seed-42 RF checkpoint | Archived results retained; original GPU/neural training not rerun |
| Baselines, ablations, robustness | Original analysis scripts and archived CSVs | Source-to-output mapping below; not all historical stdout was archived |
| SHAP | Notebook C builder, summary JSON, composite-figure source | Raw per-instance SHAP arrays and executed Notebook C are not included; exact scatter-point replay remains unverified |
| Post-review CPU checks | Recorded runner/builder, predictions, metrics, validation search, selections and 30 saved neural checkpoints | Runner/builder match recorded execution hashes; these are not replacement Kaggle results |
| Weight sensitivity | Eight scenarios, five RF seeds, saved predictions and audit | Saved-result audit recomputes labels, thresholds, metrics and hashes without fitting RF |
| Prototype | Backend/checkpoint and committed Flutter application sources | Source snapshot only; no participant study or fresh deployment/build validation |

[SOURCE_INVENTORY.json](SOURCE_INVENTORY.json) records selected original file
hashes and origins. No replacement model/training implementation is presented
as the original experiment. Historical comments and metadata are retained:
in particular, generic scaler metadata does **not** mean RF inputs should be
scaled. The RF uses raw **float32** features; scaling is for neural models.

## Layout

```text
build_notebook_explore.py          Notebook 0: parsing through frozen labels
build_notebook_B.py                Notebook B: RF and three neural models
build_notebook_C.py                Notebook C: RF SHAP
run_reviewer_checks.py             recorded CPU experiment runner
build_notebook_reviewer_checks.py  recorded CPU experiment engine
summarize_reviewer_checks.py       original CPU result verifier
weight_sensitivity.py             original W0-gated sensitivity execution
verify_weight_sensitivity.py       portable, training-free saved-result audit
artifacts/                        selected original tables and JSON results
  reviewer_checks_cpu_20261215/    post-review predictions and selections
  weight_sensitivity_20261218/     all eight scenarios and audit/provenance
backend/                          API source, schema, RF checkpoint, test input
prototype/flutter/                application source and dependency lockfile
```

Raw strips, raw label files, credentials, APKs, environments and caches are
excluded. Original Kaggle neural checkpoints are not supplied; the post-review
CPU checkpoints are included. Model deserialization uses Python/joblib: load only
the trusted checkpoint from a verified release, never untrusted pickle files.

## Environment and audit first

The recorded sensitivity environment is Python **3.11.15**, NumPy **2.0.2**,
pandas **2.2.3**, scikit-learn **1.6.1**, SciPy **1.17.1**, joblib **1.4.2** and
threadpoolctl **3.6.0**. Exact pins are in
[requirements-weight-sensitivity.txt](requirements-weight-sensitivity.txt).
Run from the repository root, or from the extracted sensitivity asset:

```bash
python -m venv .venv
# Activate .venv using the command appropriate to your OS.
python -m pip install -r requirements-weight-sensitivity.txt
python -m unittest test_verify_weight_sensitivity
python verify_weight_sensitivity.py --output artifacts/weight_sensitivity_20261218
```

From the complete repository, `python audit_publication.py` additionally
checks every history/observation/target identity, the five W0 prediction vectors
against their original archive, and publication source hashes. This packaging
audit is new; it is not presented as original experiment code.

On Windows PowerShell the activation command is `.\.venv\Scripts\Activate.ps1`;
on POSIX shells it is `source .venv/bin/activate`. If activation is unavailable,
invoke the environment's Python executable directly.

The audit checks **12,816 prediction rows**, **288 metric rows**, **48 class
distribution rows** and **18,592 interval labels**, as well as input/code hashes.
It resolves the original Windows separators under POSIX path semantics; native
Linux execution is not claimed merely from passing separator regression tests.
Do not edit a recorded manifest or input to make an audit pass.
`.gitattributes` disables checkout newline conversion so archived byte hashes
remain valid on Windows and POSIX systems.

| Scenario | RF macro-F1, mean +/- sample SD | Persistence | RF minus persistence |
|---|---:|---:|---:|
| W0, original weights | 0.7223 +/- 0.0075 | 0.7122 | +0.0101 |
| W1, truck -20% | 0.7100 | 0.7122 | -0.0022 |
| W2, truck +20% | 0.7260 | 0.7304 | -0.0044 |
| W7, unit weights | 0.6766 +/- 0.0061 | 0.6544 | +0.0222 |

All W0-W7 rows, including motorcycle and scooter perturbations, are retained in
`artifacts/weight_sensitivity_20261218/summary.csv`. The smaller table above is
not a substitute for the complete results. Thresholds use training intervals
only, then remain frozen for validation/test. Each scenario retains the same
six-input history and next-recorded target identities. W0 thresholds are
**2.5/12.0**. These experiments do **not** establish local PCE calibration,
physical density, statistical significance, or stability of RF-versus-neural
rankings under changed weights.

## Obtaining inputs and running the pipeline

See [DATA_PROVENANCE.md](DATA_PROVENANCE.md) for attribution, licensing and
download checksums. The included derived inputs allow sensitivity auditing
without downloading camera imagery.

1. **Raw input / Notebook 0.** Obtain `Data.zip` and `Labels.zip` from Zenodo
   record 6274296. Extract paired NumPy strips/annotations, preserving matching
   stems. The verified local label filenames remove `#` characters from the
   official archive names; apply the same normalization to both members of
   each pair if reproducing that local layout. Generate the notebook with
   `python build_notebook_explore.py`; set its input directories to the
   mounted Kaggle dataset and run cells sequentially on Kaggle. Inspect paths
   and pairing before execution, rather than treating a Kaggle dataset slug
   as a publicly available dependency.
2. **Preprocessing contract.** Notebook 0 parses filename metadata, aggregates
   five-minute bins, adopts a 60-minute episode gap, retains duration/length
   eligible episodes, splits at episode boundaries, builds episode-local
   features, and fits training-only label thresholds. Check volumes:
   17,470 pairs -> 14,236 records -> 2,490 intervals -> 35 retained episodes /
   2,324 intervals -> 1,866/144/314 train/validation/test intervals.
   The coverage-based sweep and final span-based retention have different
   duration conventions; do not substitute the sweep's 38 episodes for 35.
3. **Original Kaggle training.** Generate with `python build_notebook_B.py`.
   Mount the Phase 5 outputs, configure the notebook paths, retain
   `TARGET_MODE='next_interval'`, length six and stride one. Eligible sequences
   are 1,734/114/267. Original experiments used Kaggle/Tesla T4 and Python 3.12,
   TensorFlow/Keras. A complete original GPU environment lock is unavailable;
   the CPU requirements below are **not** an exact Kaggle environment lock.
   Notebook execution trains models and is optional, not part of auditing.
4. **Attribution.** Generate `python build_notebook_C.py`, attach Phase 5 inputs
   and Phase 6 model/schema/metadata, and set its Kaggle paths. This runs
   TreeExplainer on RF, not DeepSHAP on a neural network. It needs SHAP,
   matplotlib, NumPy, pandas, scikit-learn and joblib. Original exact SHAP
   dependency versions and raw contribution arrays were not fully archived.
5. **CPU reviewer checks.** These use Python 3.11.15, TensorFlow 2.18.1 and Keras
   3.15.1, with the pins in `requirements-reviewer-cpu.txt` plus the common
   numerical requirements above. `python run_reviewer_checks.py --output
   artifacts/reviewer_NEW --threads 2` starts training in a new directory.
   The original `summarize_reviewer_checks.py artifacts/reviewer_NEW` audits
   that new run. For the historical run, its original verifier reads absolute
   execution paths from `input_manifest.json`. The publication copy adds an
   optional path override without changing the training code or manifest:
   `python summarize_reviewer_checks.py artifacts/reviewer_checks_cpu_20261215 --root .`.
6. **Weight sensitivity.** `python weight_sensitivity.py --output
   artifacts/weight_NEW` performs 40 RF fits only after W0 reproduces frozen
   results. It refuses existing output directories. This command is provided
   for optional future reproduction and was **not run for publication**.

Several historical analysis scripts execute fitting at module import/top level.
Do **not** import or execute them merely to inspect results. Use the saved CSVs.
For new CPU fits install the common numerical dependencies and, for neural
scripts, the recorded reviewer CPU environment. Rendering scripts additionally
need matplotlib, Pillow and (for the workflow drawing) PyMuPDF; some use local
Arial font paths and are not claimed to render pixel-identically on Linux.

## Paper-to-code/output map

| Paper / supplementary evidence | Original source | Archived output or limitation |
|---|---|---|
| II-A/II-B, S1/S2/S12; split and feature definitions | `build_notebook_explore.py` | `artifacts/phase2_*`, `phase3_*`, `phase4_*`, `phase5_*`; schema in `backend/phase6_best_model/` |
| Table I, S6: delivery contract | `backend/main.py`, `prototype/flutter/lib/main.dart` | Historical technical demonstration; not an evaluated HCI intervention |
| Table II, S3/S5: Kaggle models and temporal ablations | `build_notebook_B.py`, `rf_ablation.py` | `phase6_multiseed_results.csv`, `rf_ablation_multiseed.csv`; RF is raw float32 |
| Table III: seed-42 metrics | `build_notebook_B.py` | `backend/phase6_best_model/metadata.json` |
| Table IV, S8(a): primary locations | `rf_ablation.py` | `rf_per_location_seed42.csv`; not leave-location-out retraining |
| Table V, S7/S8(b): six evaluation checks | `naive_baselines.py`, `extra_experiments.py`, `deep_local_experiments.py`, `block_bootstrap.py`, `exclusion_bias.py`, `aggregation_sensitivity.py` | `baseline_comparison.csv`, `experiment_*.csv`, `deep_*.csv`, `block_bootstrap.csv`, `exclusion_bias.csv`; aggregation script prints results, a complete original stdout archive is not supplied |
| Historical statistical/filter support | `bootstrap_ci.py`, `mcnemar_tests.py`, `filter_sensitivity.py` | `mcnemar_seed42.csv`; other historical stdout is incomplete; availability is not new verification |
| Table VI, S9-S11 | `build_notebook_reviewer_checks.py`, `run_reviewer_checks.py` | `reviewer_checks_cpu_20261215/`: predictions, subgroups, validation search, locked selections |
| S14 / S12(a)-(d), II-B / III-C / IV | `weight_sensitivity.py`, `verify_weight_sensitivity.py` | `weight_sensitivity_20261218/`: every scenario, label, seed, subgroup and manifest |
| Fig. 1 | `draw_figure1_stageflow.py` | Workflow illustration; rendering is not an experiment |
| Fig. 2 | `draw_figure3_comparison.py` | Reads archived per-seed and robustness tables; historical filename differs from final figure number |
| Fig. 3, Fig. S1 | `build_notebook_C.py`, `draw_shap_composite.py` | `phase7_shap_summary.json`; composite source available |
| Fig. 4, Fig. S2 | `build_notebook_C.py`, `draw_shap_composite.py` | Dependence plot source available; original raw arrays, caption/text patches and final pixel-exact figure reconstruction are not fully reproduced by this code archive |

## Prototype scope

The backend snapshot is from `Lwrance13/avdl-backend` commit
`093991deed769835dc92f2d146744570bb92fbb7`; Flutter application source comes from
`Lwrance13/avdl-dashboard` commit `7d4ad7de324e90e8780cc0b2741ea2dc3de4ca2b`.
Uncommitted local Flutter edits are not included or overwritten.

For a local API, install `backend/requirements.txt` in a **separate** environment
(its NumPy pin differs from the sensitivity environment), provide your own
`API_KEY` environment variable, then run `python -m uvicorn main:app` from
`backend`. Never apply the archived scaler to the RF. `/predict` evaluates the
next target, not the observed row's class. This release supplies no working
credential, live-service guarantee, or APK.

Flutter's `pubspec.yaml` requires Dart `^3.12.2`; `pubspec.lock` records packages.
Only application source/configuration is copied, not a complete platform build
tree. Generate a new Flutter scaffold in a separate directory and copy these
application files into it, then run `flutter pub get` and `flutter analyze lib`.
Build with your own endpoint/key only; keys passed through `--dart-define` are
embedded in binaries. Never publish a credential-bearing APK.

## Remaining limits and rights

- Archived-data audits are not independent raw-data/GPU experiment reruns.
- Six effective test episodes, four usable test locations, limited validation
  support and overlapping windows constrain generalization.
- No external-dataset or participant-based HCI validation is supplied.
- Exact original GPU/SHAP environments and raw SHAP contribution arrays remain
  incomplete; original stdout-only analyses are not all independently replayed.
- Dataset-derived tables follow the source attribution/license notice.
  **No software license is assigned here on the authors' behalf.** Public
  availability does not by itself grant an open-source license or remove
  third-party rights. An author-approved software license remains a separate
  decision.
- Conference acceptance of code supplied only through an external release link
  has not been established. Retain the ZIP as a submission backup and check the
  organizer's instructions. This repository does not submit any conference paper.
