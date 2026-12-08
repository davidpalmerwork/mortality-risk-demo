# In-Hospital Mortality Risk Explorer (Educational Demo)

> **Synthetic Data — Not for Clinical Use.**  
> Built for a live healthcare AI class to demonstrate admission-time risk prediction, subgroup fairness auditing, and interactive model inspection.

## What Is Included
- `app.py`: Streamlit research dashboard with Plotly charts and an interactive single-admission predictor.
- `src/predict.py`: Input validation (rejects out-of-range values and unseen categories) and prediction helper.
- `artifacts/`: Pre-trained XGBoost model (`model.joblib`), pre-computed evaluation metrics (`metrics.json`), and fairness audit results (`fairness.json`).
- `requirements.txt`: Exact Python library versions (Python 3.11).

Raw patient CSVs are **never** included in this repository.

## Run Locally
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
