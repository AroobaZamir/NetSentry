# NetSentry: Architecture and Plan

## Pipeline
```mermaid
flowchart TD
  A[UNSW-NB15 training CSV] --> B[Load and validate]
  B --> C[Split: train and validation]
  C --> D[Fit preprocessing on train only]
  D --> E[Train models]
  E --> F[Select model on validation]
  F --> H[Final evaluation]
  G[UNSW-NB15 testing CSV] --> H
  F --> I[Saved model]
  I --> J[Command-line prediction]
  I --> K[Streamlit dashboard]
```

## Components
| File | Responsibility |
|---|---|
| src/netsentry/config.py | Paths and settings |
| src/netsentry/data.py | Loading and validation |
| src/netsentry/preprocess.py | Encoding and scaling |
| src/netsentry/train.py | Model training |
| src/netsentry/evaluate.py | Metrics and reports |
| src/netsentry/predict.py | Predictions on new CSV files |
| app/dashboard.py | Streamlit interface |
| tests/ | Automated tests |

## Development Phases
| Phase | What happens | Output | Status |
|---|---|---|---|
| 1 | Inspect repository and plan | README, this document, .gitignore | Complete |
| 2 | Set up project and check data | Data loader, requirements.txt | Not started |
| 3 | Explore and prepare data | Notebook, preprocessing code | Not started |
| 4 | Train baseline and models | Training code, validation results | Not started |
| 5 | Evaluate on test data | Test metrics, feature checks | Not started |
| 6 | Classify attack types and explain | Multi-class model, explanations | Not started |
| 7 | Build prediction tools | CLI and dashboard | Not started |
| 8 | Test and finish | Tests, GitHub Actions, final docs | Not started |

## Models
Dummy classifier, logistic regression, random forest and
histogram gradient boosting.

## Evaluation Rules
- Choose models and thresholds using validation data only.
- Use the test set only for final evaluation.
- Remove `id`, `label` and `attack_cat` from input features.
- Report precision, recall, F1, false positive rate, PR-AUC,
  per-attack recall and a confusion matrix.
- Compare results with and without TTL features such as `sttl`,
  which may act as lab-specific shortcuts.
- Report only results produced by this code.

## Limitations
- The data comes from a 2015 lab environment, so results may not
  carry over to modern networks.
- The system reads prepared flow records, not live packets.
