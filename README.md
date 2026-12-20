# Alzheimer's Disease Detection via Handwriting Kinematics (DARWIN)

**CIS-315 — Introduction to Artificial Intelligence (Final Project)**

An applied machine learning web application that screens for Alzheimer's disease using handwriting kinematics from the **UCI DARWIN** dataset. Built with Python, scikit-learn, Matplotlib, and Streamlit.

> **Disclaimer:** This is an academic coursework prototype for educational and research demonstration only. It is **not** a clinical diagnostic tool.

---

## Key Features

- **Leak-free ML Pipelines:** Compares three tuned scikit-learn classifiers — **Random Forest**, **Calibrated RBF SVM**, and **Logistic Regression** — with preprocessing inside each `Pipeline`.
- **Interactive Streamlit Web App (`app.py`):**
  - **Unseen Held-Out Participant Mode:** Select any of the 35 test participants (excluded from training), optionally hide/reveal ground truth for live demos, and run real-time **what-if analysis** on the top 8 Random Forest features (with training-only Healthy vs. Patient median references).
  - **CSV Upload Mode:** Upload a single-row or batch DARWIN CSV with schema validation, downloadable 5-participant sample template, 3-model consensus, and downloadable predictions CSV.
  - **Evaluation & Charts Tab:** Live Matplotlib visualizations (10×5-fold CV comparison with ± std error bars, held-out confusion matrices, and overlaid ROC curves) plus full metric tables.
- **Reproducible Evaluation:** Fixed `seed = 16` across training, splitting, and cross-validation, exporting per-run metrics (`Runs 1–10`), `mean ± std` summaries, and 300-DPI report-ready PNG figures.

---

## Dataset Description

- **Source:** UCI Machine Learning Repository — DARWIN (Diagnosis AlzheimeR WIth haNdwriting)
- **Local Path:** `data/darwin.csv`
- **Size:** `174` participants × `452` columns (`ID`, `450` numeric kinematic features, `class`)
- **Class Balance:** `89` Alzheimer's Patients (`P` → `1`), `85` Healthy Controls (`H` → `0`)
- **Feature Structure:** `18` handwriting kinematic metrics (e.g., `air_time`, `paper_time`, `total_time`, `gmrt_in_air`, `gmrt_on_paper`, `pressure_mean`, `num_of_pendown`, speed, acceleration, jerk) recorded across `25` handwriting tasks (`18 × 25 = 450`)
- **Data Quality:** `0` missing values, `0` duplicate rows
- **Preprocessing & Split:** Drops `ID` and `class` from feature matrix `X`, maps `H: 0` / `P: 1`, applies model-specific scaling inside each pipeline (`RobustScaler` for Logistic Regression, `PowerTransformer(yeo-johnson)` for SVM, `passthrough` for Random Forest), and uses a stratified `80% / 20%` split (`139` train / `35` unseen test, `seed = 16`).

### Sample Row (Abbreviated from `data/darwin.csv`)

| ID   | air_time1 | disp_index1 | gmrt_in_air1 | gmrt_on_paper1 | paper_time1 | total_time1 | class |
|:-----|----------:|------------:|-------------:|---------------:|------------:|------------:|:-----:|
| id_1 |      5160 |    1.25e-05 |      120.804 |        86.8533 |       10730 |       15890 |   P   |
| id_2 |     51980 |    1.60e-05 |      115.318 |        83.4487 |       12460 |       64440 |   P   |

---

## System Architecture

```mermaid
flowchart LR
    A["User Input<br/>(Test Participant / What-If Sliders / CSV)"] --> B["Preprocessing Pipeline<br/>(RobustScaler / PowerTransformer / Passthrough)"]
    B --> C["Trained ML Models<br/>(Random Forest / Calibrated SVM / LogReg)"]
    C --> D["Prediction & Probability Output<br/>(Class Label, P(AD), 3-Model Consensus)"]
    D --> E["Streamlit GUI + Matplotlib Charts<br/>(Interactive UI, ROC, Confusion Matrices)"]
```

---

## Setup & Usage

Requires Python `>=3.15` (see `.python-version`).

### Option 1: Using `uv` (Recommended)

```bash
uv sync
uv run python src/train_final.py     # optional: regenerates models/, CSVs, and figures
uv run streamlit run app.py
```

### Option 2: Using `pip`

```bash
pip install -r requirements.txt
python src/train_final.py            # optional: regenerates models/, CSVs, and figures
streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## Evaluation Results (`seed = 16`)

### 10×5-Fold Repeated Stratified Cross-Validation (All 174 Rows, Mean ± Std)

| Model               | Accuracy          | Precision         | Recall            | F1-Score          | ROC-AUC           |
|:--------------------|:-----------------:|:-----------------:|:-----------------:|:-----------------:|:-----------------:|
| **Random Forest**   | 0.8856 ± 0.0504   | 0.8828 ± 0.0580   | 0.8990 ± 0.0739   | 0.8888 ± 0.0504   | 0.9620 ± 0.0240   |
| **Calibrated SVM**  | 0.8671 ± 0.0522   | 0.8639 ± 0.0584   | 0.8820 ± 0.0700   | 0.8711 ± 0.0517   | 0.9512 ± 0.0336   |
| Logistic Regression | 0.8414 ± 0.0571   | 0.8698 ± 0.0669   | 0.8161 ± 0.0839   | 0.8393 ± 0.0593   | 0.9098 ± 0.0439   |

Per-repeat results (**Runs 1–10**) are exported to [`results/run_metrics.csv`](results/run_metrics.csv), and summary metrics to [`results/cv_metrics.csv`](results/cv_metrics.csv).

### Held-Out Test Split (`n = 35`, `seed = 16`)

| Model               | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC |
|:--------------------|:--------:|:---------:|:------:|:-----------:|:--------:|:-------:|
| **Random Forest**   | 0.9429   | 0.9444    | 0.9444 | 0.9412      | 0.9444   | 0.9869  |
| **Calibrated SVM**  | 0.9143   | 0.8947    | 0.9444 | 0.8824      | 0.9189   | 0.9804  |
| Logistic Regression | 0.8000   | 0.7895    | 0.8333 | 0.7647      | 0.8108   | 0.8627  |

> *Note:* Because `n = 35`, each participant shifts held-out accuracy by ~2.9%. The 10×5-fold CV table above is the more reliable estimate of generalization performance.

### Generated Figures (`results/figures/`)

- [`model_comparison.png`](results/figures/model_comparison.png) — Grouped bar chart of 10×5-fold CV metrics with ± std error bars.
- [`roc_and_confusion.png`](results/figures/roc_and_confusion.png) — Confusion matrices and overlaid ROC curves on the held-out test set.

---

## Repository Structure

```text
alzheimer_detection/
├── app.py                     # Streamlit web interface (AlzheimerPredictor + 2-tab UI)
├── requirements.txt           # Direct runtime dependencies for pip users
├── pyproject.toml / uv.lock   # uv project configuration and lockfile
├── data/
│   └── darwin.csv             # UCI DARWIN dataset (174 rows × 452 cols)
├── models/
│   ├── rf.joblib              # Trained Random Forest pipeline
│   ├── svm.joblib             # Trained Calibrated RBF SVM pipeline
│   ├── logreg.joblib          # Trained Logistic Regression pipeline
│   └── test_split.joblib      # Held-out split, IDs, and training-only slider stats
├── results/
│   ├── cv_metrics.csv         # 10×5-fold CV mean ± std (Accuracy, Precision, Recall, F1, AUC)
│   ├── run_metrics.csv        # Per-run averages (Runs 1–10) for all 3 models
│   ├── test_metrics.csv       # Held-out split metrics (seed = 16, n = 35)
│   ├── all_histograms.pdf     # EDA histograms for all 450 features
│   └── figures/
│       ├── model_comparison.png
│       └── roc_and_confusion.png
└── src/
    ├── const.py               # Dataset path and global random seed (16)
    ├── dataloader.py          # DataLoader class with stratified splitting
    ├── explore.py             # Basic dataset exploration script
    ├── histogram.py           # Feature histogram PDF generator
    ├── learn.py               # Hyperparameter tuning (RepeatedStratifiedKFold + GridSearchCV)
    ├── test.py                # Diagnostic test evaluation helper
    └── train_final.py         # Final training, metrics export, and figure generation
```
