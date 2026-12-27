# NetSentry

Machine Learning-Based Network Intrusion Detection and Analysis System

![Tests](https://github.com/AroobaZamir/NetSentry/actions/workflows/tests.yml/badge.svg)

**[Open the live app](https://netsentry-ihkqd7amkxookndpw23zmf.streamlit.app/)**

NetSentry reads network flow records (one row summarizes one connection),
flags likely attacks and suggests an attack type. It is a research project,
not a security product.

## Features
- Loads and validates the UNSW-NB15 dataset
- Compares four models for normal versus attack classification
- Suggests one of nine attack types, with a reliability label
- Reports which features each model relies on
- Streamlit dashboard: upload a CSV, review alerts, download results

## Results

### Attack detection on the test set
Histogram gradient boosting, threshold 0.6497, 82,332 records.

| Metric | Value |
|---|---|
| Recall (attacks caught) | 96.94% |
| Precision | 87.09% |
| F1 | 0.9175 |
| False positive rate | 17.60% |
| PR-AUC | 0.9892 |

The threshold targeted a 5% false positive rate on validation data. The test
rate was much higher, so the target did not carry over.

### Model comparison on validation data (threshold 0.5)

| Model | F1 | False positive rate | PR-AUC |
|---|---|---|---|
| Histogram gradient boosting | 0.9400 | 8.56% | 0.9873 |
| Random forest | 0.9381 | 9.18% | 0.9867 |
| Logistic regression | 0.9169 | 14.15% | 0.9726 |
| Dummy baseline | 0.6828 | 100% | 0.5184 |

### Attack type (test set, attack rows only)
Macro F1 is **0.53** and 73.4% of attack rows are named correctly.

| Reliability | Types (F1) |
|---|---|
| Good | Generic (0.99), Reconnaissance (0.85) |
| Moderate | Fuzzers (0.78), Exploits (0.68), Worms (0.58, only 44 rows) |
| Poor | Shellcode (0.41), DoS (0.23), Analysis (0.13), Backdoor (0.12) |

Full tables are in [reports](reports).

## Method
- Removed repeated training rows (175,341 to 107,740), then split 80/20.
- Fitted preprocessing on the training part only.
- Chose models and the threshold on validation data.
- Also measured test results without the 8,541 rows whose features appear in
  the training file (F1 0.9086).
- Retrained without TTL features (F1 0.9146).

## Limitations
- The data comes from a 2015 lab environment and may not represent real or
  modern networks.
- The false positive rate is too high for real use.
- The detector relies heavily on `sttl`, which may reflect the lab setup.
- 940 training rows have identical features but conflicting labels.
- It needs prepared flow records in the UNSW-NB15 format. It does not capture
  live packets.

## Run It
```bash
git clone https://github.com/AroobaZamir/NetSentry
cd NetSentry
pip install -r requirements.txt
pytest -q
streamlit run app/dashboard.py
```
The dashboard downloads the data and trains the models on first start.

To reproduce the results, place the two UNSW-NB15 CSV files in `data/raw/`
(the dashboard downloads them there) and run:

```bash
export PYTHONPATH=src
python -m netsentry.train
python -m netsentry.final_evaluation
python -m netsentry.attack_type
```

## Tools
Python, pandas, NumPy, scikit-learn, Streamlit, pytest, Google Colab and
GitHub Actions.

## Dataset
[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset), free for
academic research. Commercial use needs the authors' agreement. The code
downloads a [Hugging Face copy](https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15).

Citation: N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for
network intrusion detection systems," MilCIS, 2015.

## Documentation
- [Architecture](docs/Architecture.md)
