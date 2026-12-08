# BEGAD CN vs MCI: baseline

This repository classifies cognitively normal (CN) participants against participants with mild
cognitive impairment (MCI) from 125 eye-tracking features. The `baseline` pipeline trains six
early-fusion models (logistic regression, SVM, random forest, k-nearest neighbours, a KMeans
classifier and a feed-forward network) under nested cross-validation on subject-grouped folds,
with saved model bundles and an inference command.

The scientific protocol is in [`docs/baseline.md`](docs/baseline.md).

## Setup

Requires Python 3.14 (`.python-version`) and [uv](https://docs.astral.sh/uv/). PyTorch is the
CPU build, resolved from the index configured in `pyproject.toml`.

```bash
uv sync --frozen
```

Run every command from the repository root with `uv run --frozen`.

## Quick start

```bash
# Baseline: smoke (first 2 seeds, first grid value, 50 bootstrap draws), then full
uv run --frozen python -m baseline.run --smoke
uv run --frozen python -m baseline.run --exp-name full_5seeds
uv run --frozen python -m baseline.run --models lr svm --seeds 777 17 --exp-name lr_svm

# Baseline inference with one saved bundle (prints CSV to stdout unless --output is given)
uv run --frozen python -m baseline.predict \
  --artifact outputs/baseline/full_5seeds/svm/models/svm_seed777_fold0.joblib \
  --input dataset/CN_MCI_features/participant_features.csv --output preds.csv

# Tests
uv run --frozen pytest
```

`baseline.run` reads `src/baseline/config.yaml` unless `--config` is given. Without
`--exp-name`, the runner names the directory `experiment_<HHMM_DD_MM_YYYY>[_smoke]`. It
refuses to write into an existing experiment directory. The console scripts `begad-baseline`
and `begad-predict` are aliases for `baseline.run` and `baseline.predict`. Smoke runs are
end-to-end checks; their numbers are not results.

## Repository layout

```text
BEGAD_Working/
├── pyproject.toml, uv.lock, .python-version
├── docs/
│   └── baseline.md              # baseline protocol, config keys and outputs
├── dataset/
│   ├── CN_MCI_features/
│   │   ├── participant_features.csv   # 203 sessions: 6 metadata + 125 feature columns
│   │   └── feature_dictionary.csv     # feature names (order checked by the baseline)
│   └── fold/
│       ├── outer_folds_seed42.csv     # one row per session; outer_fold = tested fold
│       └── inner_folds_seed42.csv     # outer-train sessions; inner_fold = tested fold
├── src/baseline/                # config.yaml, data, models, fnn, cv, metrics, run, predict
├── tests/baseline/
└── outputs/
    └── baseline/full_5seeds/    # committed full run, including model bundles
```

## Cohort and cross-validation

- Rows with `group_code` 0 (CN) or 1 (MCI) are kept; AD (code 2, 17 sessions) is excluded.
  `used_in_analysis` is not a filter. The cohort has 186 sessions from 144 subjects: 129 CN
  and 57 MCI. Sessions are the unit of prediction; missing values (143 cells) are imputed
  inside each training split.
- The pipeline loads the folds from `dataset/fold/`: 4 outer x 4 inner folds from
  `StratifiedGroupKFold(shuffle=True, random_state=42)` with subjects as groups.
  `baseline.data.make_folds(y, groups)` (defaults 4, 4, seed 42) reproduces these splits in
  memory.
- Tuning, early stopping and threshold selection use only outer-training rows. Both threshold
  variants come from the same inner out-of-fold probabilities: plain Youden, and constrained
  Youden (primary) with sensitivity >= 0.70 and specificity >= 0.30. A session is positive when `prob >= threshold`.
- Each seed's four outer-test folds are pooled. Reported values are the mean over seeds
  `[777, 17, 7, 5, 1]` with a 95% subject-cluster bootstrap interval (2,000 draws, stratified
  by ever-MCI versus CN-only subjects).

## Outputs

Baseline (`outputs/baseline/<exp>/`): `config.yaml`, `bootstrap_draws.npz`,
`summary_all.csv`, and one directory per model with `predictions.csv`, `thresholds.csv`,
`best_params.csv`, `metrics_per_seed.csv`, `summary.csv` and
`models/<model>_seed<seed>_fold<k>.joblib`.

Column-level descriptions are in the protocol note.

## Results

Full run `outputs/baseline/full_5seeds/`, from `summary_all.csv`. Mean over 5 seeds with 95% bootstrap CI. These are exploratory internal
cross-validation estimates on one cohort, not a clinical validation. AUC does not depend on
the threshold, so it is the same under both variants.

| Model | Threshold | Test AUC | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|
| SVM | constrained | 0.737 (0.646–0.821) | 0.674 (0.612–0.736) | 0.744 (0.621–0.858) | 0.643 (0.569–0.717) |
| SVM | youden | 0.737 (0.646–0.821) | 0.712 (0.650–0.772) | 0.677 (0.551–0.793) | 0.727 (0.658–0.797) |
| Logistic regression | constrained | 0.724 (0.624–0.820) | 0.618 (0.551–0.691) | 0.737 (0.600–0.862) | 0.566 (0.485–0.650) |
| Logistic regression | youden | 0.724 (0.624–0.820) | 0.704 (0.636–0.775) | 0.649 (0.500–0.787) | 0.729 (0.648–0.806) |
| Feed-forward network | constrained | 0.682 (0.609–0.752) | 0.562 (0.508–0.614) | 0.726 (0.627–0.827) | 0.490 (0.426–0.556) |
| Feed-forward network | youden | 0.682 (0.609–0.752) | 0.660 (0.608–0.713) | 0.512 (0.417–0.610) | 0.726 (0.665–0.785) |
| Random forest | constrained | 0.672 (0.583–0.753) | 0.569 (0.500–0.636) | 0.709 (0.585–0.825) | 0.507 (0.422–0.593) |
| Random forest | youden | 0.672 (0.583–0.753) | 0.648 (0.588–0.707) | 0.533 (0.414–0.649) | 0.699 (0.626–0.771) |
| k-nearest neighbours | constrained | 0.608 (0.514–0.699) | 0.548 (0.473–0.619) | 0.614 (0.482–0.737) | 0.519 (0.432–0.608) |
| k-nearest neighbours | youden | 0.608 (0.514–0.699) | 0.613 (0.543–0.687) | 0.526 (0.397–0.660) | 0.651 (0.564–0.740) |
| KMeans classifier | constrained | 0.599 (0.513–0.681) | 0.558 (0.498–0.621) | 0.705 (0.600–0.800) | 0.493 (0.417–0.573) |
| KMeans classifier | youden | 0.599 (0.513–0.681) | 0.568 (0.510–0.626) | 0.677 (0.577–0.770) | 0.519 (0.448–0.594) |

The AUC intervals overlap widely and no formal model contrast is part of the protocol, so
the ordering is descriptive.

## Documentation

- [`docs/baseline.md`](docs/baseline.md): cohort, features, models and grids, threshold rules,
  bootstrap, config keys, output columns, inference and adding a model.
