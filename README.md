# NeuroTrace: EEG pain rating model

Analysis and training code for the model that predicts a subjective pain rating (NRS, 0–10) from single-trial EEG features of laser-evoked responses. The exported model is a plain scikit-learn pipeline used by the NeuroTrace application.

## Repository layout

| Path | Contents |
| --- | --- |
| `pain_regression.ipynb` | Full analysis: data loading and quality control, leakage audit, exploratory analysis, feature selection, model comparison, stimulus-intensity baselines, loss functions, missing-value handling, permutation importance, hyper-parameter search, nested cross-validation and final export |
| `src/config.py` | Paths, trial-to-rating join rules and rating scale |
| `src/data.py` | Indexes recordings, loads features, joins them with the ratings and caches the modelling table |
| `src/features.py` | Feature groups (recognised by column name), quality-control flags, unsupervised redundancy report and feature-list I/O |
| `src/modeling.py` | Model registry, pipelines, participant-wise cross-validation, search grids, metrics and export |
| `src/train.py` | Command-line training and export |
| `features/default.txt` | Reviewed list of the 93 features used by the model |
| `features/candidate.txt` | Proposal produced by the redundancy report, before review |

## Data

The recordings and single-trial pain ratings come from the public laser-evoked potential dataset described in:

> X. Zhao, J. Zhou, L. Zhang et al. *A comprehensive EEG dataset of laser-evoked potentials for pain research.* Scientific Data, 12, 1536, 2025. [doi:10.1038/s41597-025-05900-1](https://doi.org/10.1038/s41597-025-05900-1)

The raw data are available through OpenNeuro as described in that article. The event-level feature tables (`combined_features.csv`) are produced from the raw recordings by the preprocessing service of the NeuroTrace application (`services/preprocessing`).

Neither the recordings nor the derived features are included in this repository. The code expects:

```
data/
  processed/<experiment>/sub-XXX/<recording>/combined_features.csv
  supplement-data/participants_singletrial_<task>.csv
```

Three tasks are used: `26ByBiosemi`, `29ByANT` and `29ByBP` (82 participants, 8,679 trials). `data/`, `cache/`, `models/` and `reports/` are created locally and ignored by git.

## Setup

Python 3.14:

```
python -m venv venv
venv\Scripts\activate          # Windows; on Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run `pain_regression.ipynb` from top to bottom, or use the command line:

```
python -m src.features suggest                        # write features/candidate.txt for review
python -m src.train --model all --no-export           # compare models with default parameters
python -m src.train --model lgbm --search --nested    # tune, estimate with nested CV, export
```

Exported models are saved to `models/` as `.joblib` with a JSON sidecar (features, metrics, parameters, library versions). They need only scikit-learn and LightGBM to load:

```python
import joblib
pipe = joblib.load("models/lgbm_v3_<date>.joblib")
pred = pipe.predict(df[list(pipe.feature_names_in_)])   # rating on the 0–10 scale
```

## Validation

All cross-validation is participant-wise (`GroupKFold` on participant), so no participant appears in both training and test folds. The final LightGBM model reached RMSE 2.12, MAE 1.72 and R² 0.27 in nested cross-validation (5 outer folds, randomized search with 3 inner folds).
