# 3–5 Minute Narrated Demonstration Script (CSC-487 CCP)

**Target Duration:** ~4 minutes 15 seconds (comfortably inside the 3–5 minute requirement)
**Screen Setup:** Have VS Code / Jupyter open with `notebooks/telco_churn_analysis.ipynb` ready, terminal visible for `src/fetch_data.py`, and `report/CSC487_CCP_Telecom_Churn_Report.pdf` open in a second tab.

---

### [0:00 – 0:40] Introduction, Problem Framing & Reproducible Setup
- **On screen:** Show `README.md` and GitHub repo structure, then briefly show `src/fetch_data.py` and `requirements.txt`.
- **Narration:**
  > "Assalamu Alaikum / Hello everyone. This is my Complex Computing Problem solution for CSC-487: Introduction to Data Science. The business problem is telecom customer churn—identifying which subscribers are likely to leave using transparent, evidence-based methods rather than chasing raw accuracy.
  > I used the public IBM Telco Customer Churn dataset (7,043 accounts, 21 attributes, Apache-2.0 repository). Raw CSVs are excluded from Git; instead, `src/fetch_data.py` downloads and SHA-256-verifies the dataset reproducibly into `data/raw/`, and all dependencies are pinned in `requirements.txt`."

### [0:40 – 1:35] Data Quality Audit & Leakage-Safe Preprocessing Comparison
- **On screen:** Scroll through **Sections 1, 2, and 3** of `notebooks/telco_churn_analysis.ipynb`, pausing on the blank `TotalCharges` table and the 4-strategy CV comparison table.
- **Narration:**
  > "In Section 2 of the notebook, my Pandas audit uncovered four real defects. First, although there are zero explicit `NaN`s, `TotalCharges` contains 11 hidden whitespace strings, forcing a string datatype. Checking those 11 rows shows a 1-to-1 match with `tenure == 0` and `Churn == No`—so this is structural missingness, not random.
  > Second, there are zero exact or ID duplicates, and 22 identical non-ID tariff profiles representing legitimate customers on standard phone plans. Third, `SeniorCitizen` uses `0/1` instead of `No/Yes`, and seven service add-ons repeat `No internet/phone service` with zero mismatches—consolidating them removes 7 collinear columns.
  > In Section 3, I perform a stratified 80/20 train/test split *before* fitting any imputer, encoder, or scaler, keeping the 1,409-row test set completely untouched. Comparing four preprocessing strategies via 5-fold training CV proves why scaling matters: removing `StandardScaler` collapses KNN recall by 16.7 percentage points—from 56.6% down to 39.9%—and causes 4 out of 5 Logistic Regression folds to fail convergence. Strategy A—domain zero-fill, consolidated categories, and `StandardScaler`—wins cleanly."

### [1:35 – 2:25] Exploratory Data Analysis & Visual Evidence
- **On screen:** Scroll smoothly through **Figures 1 to 6** in Section 4 of the notebook.
- **Narration:**
  > "Moving to EDA in Section 4, Figure 1 highlights our 2.77-to-1 class imbalance: 73.5% retained vs. 26.5% churned, meaning a naive model predicting 'No' for everyone gets 73.5% accuracy with 0% churn recall.
  > Figure 2 reveals an interesting billing paradox: churners have much shorter median tenure—10 vs. 38 months—and pay higher monthly bills ($79.65 vs. $64.43), yet have lower total charges because they leave early. Figure 4 shows zero global IQR outliers, but 109 within-class high-spend churners who leave despite long loyalty.
  > Figures 3 and 6 show our strongest risk segments: Month-to-month contracts (42.7%), Electronic check billing (45.3%), and Fiber optic internet (41.9%). Importantly, Figure 6 shows Fiber optic churn stays higher than DSL across *every* contract length, peaking at 54.6% on Month-to-month—though I explicitly note these are observational associations, not proven causal effects."

### [2:25 – 3:30] Reproducible Execution (`Run All`), Modeling & Held-Out Metrics
- **On screen:** Briefly demonstrate `Run All` (or highlight the sequential execution counts `1..23` with zero errors), then show **Figure 7 (KNN K-selection)**, the **Held-Out Test Comparison Table**, **Figure 8 (Confusion Matrices)**, and **Figure 9 (ROC & Coefficients)**.
- **Narration:**
  > "Every cell in this notebook runs cleanly top-to-bottom with zero errors. In Section 5, I justify keeping all 19 cleaned features via training-only ablation, and select KNN's `K = 31` strictly via 5-fold training CV, where F1 peaks at 0.6001.
  > Evaluating once on the 1,409-row held-out test set, Logistic Regression beats KNN on ROC-AUC (0.8422 vs. 0.8327) and interpretability. Crucially, comparing default vs. `class_weight='balanced'` Logistic Regression demonstrates why the best model depends on business cost: Balanced Logistic Regression has only 74.0% accuracy—barely above the useless dummy baseline—yet cuts missed churners in half from 166 down to 80, reaching 78.6% recall and the highest F1-score of 0.6164. Default Logistic Regression is better when outreach is expensive, offering 65.8% precision."

### [3:30 – 4:15] Failure Case, Surprising Finding & Final Recommendation
- **On screen:** Scroll to **Section 6** (`outcome_summary` and `worst_fn` tables) and briefly show the final PDF report.
- **Narration:**
  > "Finally, inspecting minority-class errors uncovered a striking failure case: Default Logistic Regression predicts churn *only* on Month-to-month accounts, missing every multi-year churner. All three models simultaneously miss 80 churners—including a 72-month Two-year subscriber with $6,440 lifetime spend predicted at just 1% risk—because this static snapshot lacks temporal signals like outages, support tickets, or contract renewal dates.
  > I also documented a multicollinearity sign reversal: `TotalCharges` flips from negative correlation (-0.20) to a +0.52 log-odds weight while `MonthlyCharges` turns negative (-0.30).
  > My recommendation is to deploy Logistic Regression with business-tuned operating thresholds, audit Fiber optic quality, run A/B-tested contract-upgrade and autopay migration pilots rather than assuming causation, and log temporal CRM telemetry to close the long-tenure blind spot. Thank you."
