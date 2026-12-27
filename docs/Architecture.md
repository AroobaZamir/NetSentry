# NetSentry: Architecture

## Pipeline
```mermaid
flowchart TD
  A[UNSW-NB15 training file] --> B[Load and validate]
  B --> C[Remove repeats and split]
  C --> D[Fit preprocessing on train]
  D --> E[Attack detector]
  D --> F[Attack type model]
  C --> G[Validation: choose model and threshold]
  H[UNSW-NB15 testing file] --> I[Final evaluation]
  E --> I
  F --> I
  E --> J[Streamlit dashboard]
  F --> J
  G --> J
```

## Components
| File | Responsibility |
|---|---|
| src/netsentry/config.py | Paths and dataset facts |
| src/netsentry/data.py | Loading and validation |
| src/netsentry/preprocess.py | Cleaning, splitting and encoding |
| src/netsentry/train.py | Model comparison |
| src/netsentry/evaluate.py | Metrics |
| src/netsentry/final_evaluation.py | Threshold and test-set checks |
| src/netsentry/attack_type.py | Attack types and feature importance |
| src/netsentry/predict.py | Model preparation and predictions |
| app/dashboard.py | Web interface |
| tests/ | Automated tests on made-up rows |
| .github/workflows/tests.yml | Runs the tests on GitHub |

## Development Phases
| Phase | Work | Status |
|---|---|---|
| 1 | Inspection, architecture, plan | Complete |
| 2 | Setup, data loading and validation | Complete |
| 3 | Preprocessing | Complete |
| 4 | Model training | Complete |
| 5 | Final evaluation | Complete |
| 6 | Attack types and feature importance | Complete |
| 7 | Streamlit dashboard | Complete |
| 8 | Automated tests and documentation | Complete |
