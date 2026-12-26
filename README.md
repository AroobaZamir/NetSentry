# NetSentry
Machine Learning-Based Network Intrusion Detection and Analysis System

# NetSentry

Machine Learning-Based Network Intrusion Detection and Analysis System

## Overview
NetSentry is a machine learning project that analyses network flow records
(one row summarizes one connection) and predicts whether each is normal
traffic or an attack. A later phase adds attack type classification.

## Objectives
- Build a reproducible pipeline from raw data to predictions.
- Compare several machine learning models fairly.
- Measure detection and false alarms, not only accuracy.
- Explain which features influence predictions.
- Use only free, open-source tools and public data.

## Features (planned)
- Data loading and validation
- Normal vs attack classification
- Attack type classification
- Model comparison and evaluation reports
- Command-line prediction on CSV files
- Streamlit dashboard for uploading and analysing CSV files

## Technology Stack
| Purpose | Tool |
|---|---|
| Language | Python |
| Data handling | pandas |
| Machine learning | scikit-learn |
| Charts | matplotlib |
| Dashboard | Streamlit |
| Testing | pytest |
| Notebooks | Google Colab |
| Automation | GitHub Actions |

## Dataset
[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset),
free for academic research. Commercial use needs the authors' agreement.
Data files are not stored in this repository.

Citation: N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for
network intrusion detection systems," MilCIS, 2015.

## Development Phases
1. Inspection, architecture and plan (complete)
2. Project setup, data loading and validation
3. Data exploration and preprocessing
4. Baseline and model training
5. Final evaluation and feature checks
6. Attack type classification and explainability
7. Prediction tool and dashboard
8. Tests, automation and final documentation

