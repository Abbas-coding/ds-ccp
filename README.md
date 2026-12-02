# Telecom Customer Churn Analysis & Baseline Prediction (CSC-487 CCP)

Reproducible end-to-end data science workflow, exploratory data analysis, preprocessing comparison, and baseline churn classification (Logistic Regression & K-Nearest Neighbors) for **CSC-487: Introduction to Data Science** (BSCS Semester 6, Fall 2026).

## Dataset & Attribution

- **Dataset:** IBM Telco Customer Churn (`Telco-Customer-Churn.csv`)
- **Source:** IBM Sample Data Sets / [`IBM/telco-customer-churn-on-icp4d`](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)
- **License / Terms:** The official IBM repository is licensed under the **Apache License 2.0**; IBM provides sample datasets for educational and analytical demonstration purposes.
- **Unit of Observation:** Individual telecom customer account (`7,043` rows, `21` attributes, binary `Churn` target).

Raw data files are excluded from Git tracking and acquired reproducibly using the setup steps below.

## Project Structure

```text
.
├── data/
│   └── raw/                  # Local dataset storage (gitignored CSVs)
├── notebooks/
│   └── telco_churn_analysis.ipynb  # End-to-end executed analysis notebook (Run All)
├── outputs/
│   ├── figures/              # Saved EDA & model evaluation charts (300 DPI PNGs)
│   └── metrics/              # Saved audit, preprocessing, EDA & test evaluation tables
├── report/                   # Final PDF report & demo script (upcoming)
├── src/
│   ├── audit.py              # Data quality audit & data dictionary generator
│   ├── fetch_data.py         # Dataset download & SHA-256 verification script
│   └── preprocessing.py      # Leakage-safe split & preprocessing comparison pipeline
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup & Reproduction

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Acquire the dataset

Run the acquisition script to download the public CSV into `data/raw/telco_customer_churn.csv`:

```bash
python src/fetch_data.py
```

Alternatively, download [`Telco-Customer-Churn.csv`](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) manually and save it as `data/raw/telco_customer_churn.csv`.

### 3. Run the notebook (primary interactive deliverable)

Open and execute **[`notebooks/telco_churn_analysis.ipynb`](notebooks/telco_churn_analysis.ipynb)** top-to-bottom (`Run All`) using the `.venv` kernel, or execute it headlessly via Python:

```bash
python -m src.audit
python -m src.preprocessing
```

## Milestones

- [x] Milestone 1: Repository initialization & `.gitignore`
- [x] Milestone 2: Virtual environment, `requirements.txt`, dataset acquisition & `README.md`
- [x] Milestone 3: Data quality audit, train/test split & preprocessing comparison
- [x] Milestone 4: Exploratory data analysis & visual evidence
- [x] Milestone 5: Baseline modeling (Logistic Regression & KNN) & error analysis
- [ ] Milestone 6: Notebook polish, PDF report & narrated demo script
