# CN versus MCI classification from eye-tracking features: baseline protocol

This note describes the baseline in `src/baseline`: binary classification of cognitively normal
(CN) participants versus participants with mild cognitive impairment (MCI) from a fixed set of 125
eye-tracking features. Six model families are compared under one nested cross-validation design:
logistic regression, a support vector machine, a random forest, k-nearest neighbours, a
KMeans-based classifier and a feed-forward neural network. Only early fusion is used; late fusion,
single-task variants and formal model contrasts are outside the protocol, and results are
exploratory internal estimates, not clinical validation.

## Objective and cohort

The positive class is MCI (code 1); CN is code 0. The source table
`dataset/CN_MCI_features/participant_features.csv` contains 203 sessions. Rows are retained when
`group_code` is 0 or 1, so 17 sessions with Alzheimer's disease (code 2) are excluded. The
`used_in_analysis` flag is not a filter: seven retained sessions are flagged false and remain in
the cohort.

The analysis cohort contains 186 sessions from 144 subjects: 129 CN and 57 MCI sessions. Sessions
are the unit of prediction; subject grouping keeps a subject's sessions on one side of every
split. The retained matrix has 143 missing cells; NaNs are allowed and imputed inside the
pipelines, and no session is dropped.

## Feature set

The 125 features are 20 features for each of six tasks, 6 x 20 = 120 task-specific columns, plus
five common columns. The tasks are `KD_demo`, `KD_1`, `KD_2`, `KD_3`, `lukeminen_harj` and
`lukeminen_1`; task columns carry a `__<task>` suffix. The metadata columns `session_id`,
`subject_id`, `visit`, `group`, `group_code` and `used_in_analysis` are excluded; every other
column is a feature. The loader requires the feature columns to equal the `name` column of
`feature_dictionary.csv` in name and order (125 columns) and rejects infinite values; missing
values are allowed.

Every pipeline applies median imputation and removal of constant columns, fitted on the training
rows of the split being evaluated. Standardisation is applied for logistic regression, SVM, KNN,
KMeans and the neural network; the random forest is unscaled.

## Cross-validation design

Folds use seed 42, four outer folds and four inner folds, generated with
`StratifiedGroupKFold(shuffle=True, random_state=42)` and subject identifiers as groups. They are
stored in `dataset/fold/`:

- `outer_folds_seed42.csv` (`session_id, subject_id, y, outer_fold`, 186 rows in cohort order)
  assigns each session to the outer fold in which it is tested; the outer-training set for fold
  k contains every session with `outer_fold != k`.
- `inner_folds_seed42.csv` (`session_id, subject_id, y, outer_fold, inner_fold`, 558 rows) has
  one row per session of each outer-training set; `inner_fold` names the inner fold in which the
  session is tested, and the other inner folds form the inner-training set.

Inner folds are built separately inside each outer-training set with the same splitter and seed.
`baseline.data.make_folds(y, groups, n_outer=4, n_inner=4, seed=42)` is the generator of these
splits and reproduces them in memory from the cohort labels and subject codes; `load_folds`
reads the CSVs and requires the outer file to follow cohort session order.

Hyperparameter and threshold selection use only the outer-training data. For every model, seed
and outer fold:

1. `GridSearchCV(..., scoring="roc_auc", refit=False)` tunes on the outer-training rows with the
   four inner splits; subject codes are passed to the group-aware models (SVM and FNN).
2. The selected configuration is refitted on each inner-training split to produce inner
   out-of-fold probabilities for every outer-training row.
3. Both threshold variants are selected from those inner out-of-fold probabilities.
4. The final pipeline is fitted on the outer-training set and predicts the outer-test rows once.

Outer-test rows are never used for tuning or threshold choice. Models without a grid report the
mean inner-split AUC as their validation AUC.

## Models and preprocessing

| Model | Pipeline and fixed settings | Hyperparameter grid |
|---|---|---|
| Logistic regression | Imputation, constant-column removal, standardisation, balanced class weights, `liblinear`, 2000 iterations | `C` in 0.01, 0.1, 1, 10; `l1_ratio` 0.0 (L2) or 1.0 (L1) |
| SVM | Imputation, constant-column removal, standardisation and an SVC with balanced class weights, inside sigmoid Platt calibration | RBF: `C` in 0.1, 1, 10 and `gamma` in scale, 0.01, 0.001; linear: `C` in 0.01, 0.1, 1 |
| Random forest | Imputation and constant-column removal; no scaling; 125 trees, balanced weights, minimum leaf size 3 | `max_depth` in 3, unlimited; `max_features` in square root, 0.3 |
| K-nearest neighbours | Imputation, constant-column removal, standardisation | `n_neighbors` in 3, 5, 7, 11, 15; weights uniform or distance |
| KMeans classifier | Imputation, constant-column removal, standardisation, KMeans with 10 initialisations | `n_clusters` in 2, 3, 4, 6, 8 |
| Feed-forward network | Imputation, constant-column removal and standardisation inside the estimator; ReLU MLP with dropout | Hidden layers 16, or 32 then 16; dropout 0.2 or 0.5; weight decay 0.0001 or 0.01; learning rate 0.001 |

The model seed is passed as `random_state` to every randomized estimator.

The SVM wrapper (`GroupCalibratedSVM`) performs Platt calibration with
`CalibratedClassifierCV(method="sigmoid", ensemble=True)` over at most four subject-grouped
`StratifiedGroupKFold` splits of its training data, capped by the number of subjects per class;
each calibration model refits preprocessing and the SVC on its calibration-training part. It
exposes calibrated probabilities rather than a decision function.

The KMeans classifier fits KMeans on the training features and maps each cluster to its
Laplace-smoothed MCI rate (alpha 1); a test session's P(MCI) is its cluster's rate.

The neural network is a small multilayer perceptron with ReLU activations and dropout, trained
with AdamW and binary cross-entropy with logits, with a positive-class weight equal to the
training negative-to-positive ratio and batch size 32. Early stopping uses a subject-grouped
holdout: with `val_frac` 0.2 the holdout is about one fifth of the training rows, both classes
must remain in the training part and the holdout, and preprocessing is fitted on the remaining
rows only. Training runs for at most 300 epochs. An epoch improves the best holdout loss only
when the new loss is lower by more than 1e-6; training stops after 20 consecutive non-improving
epochs and the best state is restored. Without a valid grouped holdout the network trains for a
fixed 100 epochs on all rows.

## Operating-point selection

A session is predicted positive when P(MCI) is at least the threshold. Two variants are computed
for every model, seed and outer fold from the same inner out-of-fold probabilities:

- **Youden** (`youden`). Candidates are all unique observed inner-OOF probabilities. The rule
  maximises Youden's J, sensitivity + specificity - 1. Ranking uses the exact integer numerator
  TP x n_neg - FP x n_pos, and ties go to the higher threshold. If the best J numerator is <= 0,
  the rule returns the all-negative threshold: the next float above the maximum probability.
- **Constrained Youden** (`constrained`, rule `youden_constrained`, primary). Candidates are all
  unique observed probabilities. A candidate is feasible only when inner-OOF sensitivity is at
  least 0.70 and inner-OOF specificity is at least 0.30. Floors are compared exactly as decimal
  fractions. Feasible candidates are ranked by the exact J numerator, then higher specificity,
  then higher threshold. If none meets both floors, the rule falls back to unconstrained Youden
  and the fold is recorded with `threshold_feasible = False`.

Thresholds can differ across folds and seeds. Feasible means the floors were met on the inner
OOF, not that they hold on the outer-test fold; a fallback fold can show test sensitivity below
the nominal floor.

## Metrics and statistical summaries

For each seed and variant, predictions from the four outer-test folds are pooled and each session
appears once; AUC, accuracy, sensitivity and specificity are computed on the pooled predictions,
with the selected threshold applied for the last three.

The reported mean is over seeds of the pooled per-seed metric. Its 95% confidence interval comes
from a subject-cluster bootstrap stratified into subjects who are CN in every session and
subjects with at least one MCI session. One set of draws (2,000 replicates, seed 20261202) is
made per experiment and reused for every model, variant and seed. Each replicate draws subjects
with replacement within each stratum, weights each session by its subject's draw count,
recomputes the metric per seed and averages over seeds; the interval spans the 2.5th to 97.5th
percentiles. Replicates in which any seed's metric is undefined are dropped. The bootstrap is
conditional on the fitted predictions and does not refit models or folds.

The fold-mean AUC is the mean over seeds of the mean within-outer-fold AUC, without a confidence
interval. The validation AUC is the inner score of the selected configuration for each seed and
fold; its summary is the mean, sample standard deviation and a two-sided nominal 95% t-interval
over the finite values. It describes the internal selection score, not expected test
performance. AUC rows are threshold-independent and repeat under both variants.

## Running

```bash
uv run --frozen python -m baseline.run [--config src/baseline/config.yaml] [--smoke] \
  [--models lr svm ...] [--seeds 777 17 ...] [--exp-name NAME]
```

| Option | Effect |
|---|---|
| `--config` | Config YAML (default `src/baseline/config.yaml`); a copy is written to the experiment |
| `--models` | Subset of the configured models, in config order; unknown names are an error. Without it, every model with `enabled: true` runs |
| `--seeds` | Replaces the `seeds` list |
| `--smoke` | First `smoke.seeds` seeds, first value of every grid parameter (first grid dict for list grids) and at most `smoke.bootstrap_n` bootstrap draws |
| `--exp-name` | Experiment directory name under `output_root`; default `experiment_<HHMM_DD_MM_YYYY>[_smoke]`. An existing directory is an error |

`begad-baseline` is the same command as a console script.

## Configuration keys (`src/baseline/config.yaml`)

Paths are relative to the repository root.

| Key | Meaning |
|---|---|
| `data_path`, `dictionary_path` | Participant feature table and feature dictionary |
| `output_root` | Parent of experiment directories (`outputs/baseline`) |
| `folds.outer`, `folds.inner` | Fold CSVs |
| `cohort.session_col`, `subject_col`, `group_col` | Identifier and label columns |
| `cohort.classes` | `{CN: 0, MCI: 1}`; other `group_code` values are dropped |
| `cohort.meta_cols` | Non-feature columns |
| `cohort.n_features` | Required feature count (125) |
| `seeds` | `[777, 17, 7, 5, 1]` |
| `threshold.primary` | Primary variant (`constrained`) |
| `threshold.variants` | Variant name -> `rule` (`youden` or `youden_constrained`) and, for the constrained rule, `sen_min` and `spec_min`; the order sets the summary row order |
| `bootstrap.n`, `bootstrap.seed` | Number of subject-cluster draws and their RNG seed |
| `n_jobs` | Default joblib workers for the grid search and inner refits |
| `save_models` | Write one joblib bundle per model, seed and outer fold |
| `smoke.seeds`, `smoke.bootstrap_n` | Smoke-mode seed count and draw cap |
| `models.<name>.enabled` | Run by default |
| `models.<name>.n_jobs` | Overrides the top-level `n_jobs` for this model |
| `models.<name>.params` | Fixed estimator parameters |
| `models.<name>.grid` | Grid over estimator parameters (no `clf__` prefix); a dict or a list of dicts |

To add a model, write a builder in `src/baseline/models.py` that returns a scikit-learn
`Pipeline` whose classifier step is named `clf`, register it in `BUILDERS`, and add a block under
`models:`. Add the name to `GROUP_AWARE` if its classifier takes `groups` in `fit`. Set
`enabled: false` to skip a model by default.

## Outputs

An experiment directory `outputs/baseline/<exp>/` contains:

| File | Contents |
|---|---|
| `config.yaml` | Copy of the config used |
| `bootstrap_draws.npz` | `subjects`, `ever_mci`, `counts` (draws x subjects, int16) and `rng_seed`, shared by every model |
| `summary_all.csv` | Concatenation of the per-model summaries |
| `<model>/predictions.csv` | `seed, outer_fold, threshold_variant, session_id, subject_id, y_true, prob, threshold, y_pred, threshold_feasible`: one row per outer-test session, seed and variant |
| `<model>/thresholds.csv` | `seed, outer_fold, threshold_variant, rule, sen_min, spec_min, threshold, oof_sen, oof_spec, oof_j, threshold_feasible, primary` |
| `<model>/best_params.csv` | `seed, outer_fold, params_json, val_auc` |
| `<model>/metrics_per_seed.csv` | `seed, threshold_variant, auc, acc, sen, spec` |
| `<model>/summary.csv` | `model, threshold_variant, metric, mean, ci_low, ci_high, ci_method, n_val_values, val_auc_sd, primary`: 12 rows, metrics `test_auc`, `test_acc`, `test_sen`, `test_spec` (`ci_method` `subject_cluster_bootstrap_seedmean_stratified`), `test_auc_foldmean` (`descriptive_no_ci`) and `val_auc` (`t_nominal_descriptive`) per variant |
| `<model>/models/<model>_seed<seed>_fold<k>.joblib` | Fitted bundle, when `save_models` is true |

A bundle is a dict with `model`, `seed`, `outer_fold`, `pipeline` (the fitted scikit-learn
pipeline), `feature_names`, `thresholds` (both variants), `primary_variant`,
`feasible_constrained`, `best_params` and `val_auc`. Each bundle belongs to one model, seed and
outer fold; probabilities are not averaged across folds or seeds. Bundles are joblib pickles;
load only trusted files in the locked environment.

## Inference

```bash
uv run --frozen python -m baseline.predict --artifact BUNDLE.joblib --input FEATURES.csv \
  [--output OUT.csv] [--variant constrained|youden] [--threshold T]
```

The input CSV must contain the bundle's `feature_names` columns; they are selected by name.
`session_id` and `subject_id` are copied when present. The output has `prob`, `threshold`,
`threshold_variant` and `y_pred = prob >= threshold`. The default threshold is the bundle's
primary variant; `--variant` selects the other stored threshold and `--threshold` applies an
explicit value labelled `custom`. Without `--output` the CSV goes to stdout. `begad-predict` is
the same command as a console script.

## Results

The committed run `outputs/baseline/full_5seeds/` uses the shipped config: seeds
`[777, 17, 7, 5, 1]` and 2,000 bootstrap draws on the 186-session, 144-subject cohort. The test
metrics for both threshold variants are in the results table of the
repository README; `summary_all.csv` also holds the fold-mean and validation AUC.

Constrained floors were met on 116 of 120 model x seed x outer-fold records: on all 20 for five
models, and on 16 of 20 for KMeans, which fell back to unconstrained Youden in the other four.
SVM had the highest pooled test AUC (0.737) and accuracy (0.674) under the primary rule, followed
by logistic regression (AUC 0.724). The AUC intervals are wide and overlap heavily, so the
ordering is descriptive. The constrained rule moves the operating point towards sensitivity
relative to unconstrained Youden for every model (for example 0.744 versus 0.677 for SVM), at the
cost of specificity and accuracy. Inner validation AUC is close to test AUC for SVM, logistic
regression and the random forest; KNN shows the largest gap (validation 0.665 versus test 0.608),
consistent with optimistic hyperparameter selection.

## Scope and limitations

The protocol excludes late fusion, single-task models, formal model contrasts, external
validation, calibration analysis beyond the SVM's internal Platt step, and decision-curve or
clinical utility assessment. The cohort has 186 sessions from 144 subjects; the confidence
intervals account for subject clustering, not for dataset shift or external validity.

Some cross-model differences are inherent to the estimators. The SVM fits calibration models on
subject-grouped subsets of the outer-training data, and the neural network reserves a
subject-grouped holdout for early stopping and fits preprocessing on the remainder. Logistic
regression, random forest, KNN and KMeans use all outer-training rows for their final fit.
