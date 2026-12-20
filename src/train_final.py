from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, RobustScaler
from sklearn.svm import SVC

from const import seed
from dataloader import DataLoader

MODEL_LABELS = {
    "rf": "Random Forest",
    "svm": "Calibrated SVM",
    "logreg": "Logistic Regression",
}
MODEL_COLORS = {
    "rf": "#1f4e79",
    "svm": "#2a9d8f",
    "logreg": "#d97706",
}


def build_models():
    """Simpler, more general pipelines chosen from earlier CV runs."""
    return {
        "logreg": Pipeline([
            ("scaler", RobustScaler()),
            ("clf", LogisticRegression(alpha=1000.0, max_iter=2000)), 
        ]),
        "svm": Pipeline([
            ("scaler", PowerTransformer(method="yeo-johnson")),
            ("clf", CalibratedClassifierCV(
                SVC(kernel="rbf", C=1.0, gamma="scale"),
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
                ensemble=False,
            )),
        ]),
        "rf": Pipeline([
            ("scaler", "passthrough"),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=4,
                max_features="sqrt",
                min_samples_leaf=4,
                random_state=seed,
            )),
        ]),
    }


def plot_model_comparison(cv_df: pd.DataFrame) -> plt.Figure:
    """Grouped bar chart of 10×5-fold CV metrics with ± std error bars."""
    metrics = [
        ("cv_acc_mean", "cv_acc_std", "Accuracy"),
        ("cv_precision_mean", "cv_precision_std", "Precision"),
        ("cv_recall_mean", "cv_recall_std", "Recall"),
        ("cv_f1_mean", "cv_f1_std", "F1-Score"),
        ("cv_auc_mean", "cv_auc_std", "ROC-AUC"),
    ]
    model_order = ["rf", "svm", "logreg"]
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for i, model_key in enumerate(model_order):
        row = cv_df.loc[cv_df["model"] == model_key].iloc[0]
        means = [row[m_col] for m_col, _, _ in metrics]
        stds = [row[s_col] for _, s_col, _ in metrics]
        offset = (i - 1) * width
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=MODEL_LABELS[model_key],
            color=MODEL_COLORS[model_key],
            alpha=0.92,
            edgecolor="white",
            linewidth=0.6,
            error_kw={"elinewidth": 1.1, "ecolor": "#334155"},
        )
        for bar, mean_val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                0.525,
                f"{mean_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="white",
                fontweight="bold",
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, _, label in metrics], fontsize=10, fontweight="bold")
    ax.set_ylabel("Score", fontsize=10, fontweight="bold")
    ax.set_ylim(0.5, 1.07)
    ax.set_title(
        "Model Comparison — 10×5-Fold Repeated Stratified CV (Mean ± Std)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=9.5)
    fig.tight_layout()
    return fig


def plot_roc_and_confusion(y_test, test_preds: dict) -> plt.Figure:
    """Composite figure: 3 side-by-side Confusion Matrices + overlaid ROC curves."""
    model_order = ["rf", "svm", "logreg"]
    fig = plt.figure(figsize=(11.5, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.2], hspace=0.42, wspace=0.32)

    for idx, model_key in enumerate(model_order):
        ax_cm = fig.add_subplot(gs[0, idx])
        y_pred = test_preds[model_key]["y_pred"]
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Healthy (H)", "Patient (P)"])
        disp.plot(ax=ax_cm, cmap="Blues", colorbar=False, values_format="d")
        acc = accuracy_score(y_test, y_pred)
        ax_cm.set_title(f"{MODEL_LABELS[model_key]}\n(Acc = {acc:.3f})", fontsize=10.5, fontweight="bold", pad=8)
        ax_cm.set_xlabel("Predicted Label", fontsize=9)
        ax_cm.set_ylabel("True Label" if idx == 0 else "", fontsize=9)
        ax_cm.tick_params(labelsize=8.5)

    ax_roc = fig.add_subplot(gs[1, :])
    for model_key in model_order:
        y_prob = test_preds[model_key]["y_prob"]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        ax_roc.plot(
            fpr,
            tpr,
            color=MODEL_COLORS[model_key],
            linewidth=2.2,
            label=f"{MODEL_LABELS[model_key]} (AUC = {auc_val:.3f})",
        )

    ax_roc.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, color="#64748b", label="Random Chance (AUC = 0.500)")
    ax_roc.set_xlim(-0.01, 1.01)
    ax_roc.set_ylim(-0.01, 1.03)
    ax_roc.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=10, fontweight="bold")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10, fontweight="bold")
    ax_roc.set_title(f"Held-Out Test ROC Curves (n = {len(y_test)}, seed = {seed})", fontsize=11.5, fontweight="bold", pad=10)
    ax_roc.grid(True, linestyle="--", alpha=0.45, color="#94a3b8")
    ax_roc.spines["top"].set_visible(False)
    ax_roc.spines["right"].set_visible(False)
    ax_roc.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)

    fig.suptitle(
        f"Held-Out Test Evaluation — Confusion Matrices & ROC Curves (n = {len(y_test)}, seed = {seed})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.89, bottom=0.08)
    return fig


def main():
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    figures_dir = Path("results/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fixed stratified train/test split using seed from const.py
    loader = DataLoader()
    X_train, X_test, y_train, y_test = loader.stratify(test_size=0.2)
    _, _, all_ids = loader._load()
    test_ids = all_ids.loc[X_test.index].tolist()

    X_all = pd.concat([X_train, X_test]).sort_index()
    y_all = pd.concat([
        pd.Series(y_train, index=X_train.index),
        pd.Series(y_test, index=X_test.index),
    ]).sort_index()

    # 2. 10×5-fold Repeated Stratified CV across all 174 participants
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=seed)
    cv_rows = []
    run_rows = []
    for name, pipe in build_models().items():
        scores = cross_validate(
            pipe,
            X_all,
            y_all,
            cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
            n_jobs=-1,
        )
        cv_rows.append({
            "model": name,
            "cv_acc_mean": round(float(scores["test_accuracy"].mean()), 4),
            "cv_acc_std": round(float(scores["test_accuracy"].std()), 4),
            "cv_precision_mean": round(float(scores["test_precision"].mean()), 4),
            "cv_precision_std": round(float(scores["test_precision"].std()), 4),
            "cv_recall_mean": round(float(scores["test_recall"].mean()), 4),
            "cv_recall_std": round(float(scores["test_recall"].std()), 4),
            "cv_f1_mean": round(float(scores["test_f1"].mean()), 4),
            "cv_f1_std": round(float(scores["test_f1"].std()), 4),
            "cv_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            "cv_auc_std": round(float(scores["test_roc_auc"].std()), 4),
        })

        # Per-repeat averages (Runs 1–10) for report table
        acc_runs = scores["test_accuracy"].reshape(10, 5).mean(axis=1)
        prec_runs = scores["test_precision"].reshape(10, 5).mean(axis=1)
        rec_runs = scores["test_recall"].reshape(10, 5).mean(axis=1)
        f1_runs = scores["test_f1"].reshape(10, 5).mean(axis=1)
        auc_runs = scores["test_roc_auc"].reshape(10, 5).mean(axis=1)
        for run_idx in range(10):
            run_rows.append({
                "model": name,
                "run": run_idx + 1,
                "accuracy": round(float(acc_runs[run_idx]), 4),
                "precision": round(float(prec_runs[run_idx]), 4),
                "recall": round(float(rec_runs[run_idx]), 4),
                "f1": round(float(f1_runs[run_idx]), 4),
                "roc_auc": round(float(auc_runs[run_idx]), 4),
            })

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv("results/cv_metrics.csv", index=False)
    print("\n=== 10×5-Fold Repeated Stratified CV (All 174 Rows, Mean ± Std) ===")
    print(cv_df.to_string(index=False))

    run_df = pd.DataFrame(run_rows)
    run_df.to_csv("results/run_metrics.csv", index=False)
    print("\n=== Saved Per-Run Metrics (Runs 1–10) to results/run_metrics.csv ===")

    # 3. Fit each final model on X_train once and save separately for app.py
    test_rows = []
    test_preds = {}
    fitted_models = {}
    for name, pipe in build_models().items():
        pipe.fit(X_train, y_train)
        joblib.dump(pipe, f"models/{name}.joblib")
        fitted_models[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        test_preds[name] = {"y_pred": y_pred, "y_prob": y_prob}
        test_rows.append({
            "model": name,
            "test_acc": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred)), 4),
            "test_specificity": round(float(recall_score(y_test, y_pred, pos_label=0)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        })

    # Compute top 8 Random Forest feature importances and training-only reference stats (no test leakage)
    rf_clf = fitted_models["rf"].named_steps["clf"]
    feature_names = list(X_train.columns)
    importances = rf_clf.feature_importances_
    top_indices = np.argsort(importances)[::-1][:8]
    top_feature_stats = [
        {
            "feature": feature_names[i],
            "importance": float(importances[i]),
            "healthy_median": float(X_train.loc[y_train == 0, feature_names[i]].median()),
            "patient_median": float(X_train.loc[y_train == 1, feature_names[i]].median()),
            "train_min": float(X_train[feature_names[i]].min()),
            "train_max": float(X_train[feature_names[i]].max()),
        }
        for i in top_indices
    ]

    # Save held-out split and UI metadata so app.py can score unseen participants live
    joblib.dump(
        {
            "X_test": X_test,
            "y_test": y_test,
            "test_ids": test_ids,
            "feature_names": feature_names,
            "top_feature_stats": top_feature_stats,
            "sklearn_version": sklearn.__version__,
            "seed": seed,
        },
        "models/test_split.joblib",
    )

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv("results/test_metrics.csv", index=False)
    print(f"\n=== Single Held-Out Split (seed={seed}, n={len(y_test)}) ===")
    print(test_df.to_string(index=False))

    # 4. Save 2 high-DPI Matplotlib evaluation figures for the report
    fig_cmp = plot_model_comparison(cv_df)
    fig_cmp.savefig(figures_dir / "model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig_cmp)

    fig_roc = plot_roc_and_confusion(y_test, test_preds)
    fig_roc.savefig(figures_dir / "roc_and_confusion.png", dpi=300, bbox_inches="tight")
    plt.close(fig_roc)

    print(f"\nSaved models, CSVs, and 2 figures to results/figures/ (scikit-learn {sklearn.__version__}, seed={seed})")


if __name__ == "__main__":
    main()