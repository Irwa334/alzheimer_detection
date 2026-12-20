"""Streamlit web interface for DARWIN Alzheimer's handwriting screening.

Run locally with:
    uv run streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_ORDER = ["rf", "svm", "logreg"]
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
CLASS_NAMES = {
    0: "Healthy Control",
    1: "Patient (Alzheimer's)",
}


def _format_num(val: float) -> str:
    """Format feature numbers cleanly across very small and large scales."""
    abs_val = abs(val)
    if abs_val == 0:
        return "0"
    if abs_val < 0.01:
        return f"{val:.2e}"
    if abs_val < 10:
        return f"{val:.3f}"
    if abs_val < 1000:
        return f"{val:.1f}"
    return f"{val:,.0f}"


def _slider_step(lo: float, hi: float) -> float:
    """Pick a smooth numeric step size for a feature slider range."""
    span = hi - lo
    if span <= 0:
        return 1.0
    if span < 0.001:
        return span / 200.0
    if span < 1.0:
        return round(span / 200.0, 6) or (span / 200.0)
    if span < 100.0:
        return 0.1
    return 1.0


def _risk_band(prob: float) -> str:
    """Map predicted Patient probability to an interpretable screening band."""
    if prob >= 0.70:
        return "High Likelihood"
    if prob >= 0.50:
        return "Moderate Likelihood (Above Threshold)"
    if prob >= 0.30:
        return "Borderline / Low-Moderate"
    return "Low Likelihood"


class AlzheimerPredictor:
    """Encapsulates saved pipelines, input validation, inference, and charts."""

    def __init__(self, models_dir: Path = MODELS_DIR, results_dir: Path = RESULTS_DIR) -> None:
        self.models_dir = models_dir
        self.results_dir = results_dir

        try:
            self.models = {
                key: joblib.load(self.models_dir / f"{key}.joblib")
                for key in MODEL_ORDER
            }
            split_data = joblib.load(self.models_dir / "test_split.joblib")

            self.X_test: pd.DataFrame = split_data["X_test"]
            self.y_test: pd.Series = split_data["y_test"]
            self.test_ids: list[str] = list(split_data["test_ids"])
            self.feature_names: list[str] = list(split_data["feature_names"])
            self.top_feature_stats: list[dict[str, Any]] = list(split_data["top_feature_stats"])
            self.seed: int = int(split_data["seed"])
            self.sklearn_version: str = str(split_data["sklearn_version"])
        except Exception:
            # Fallback if saved Python 3.15 pickles cannot load on another Python/sklearn build
            self._load_via_refit()

        # Index test rows by participant ID for clean live-demo selection
        self._id_to_pos = {pid: pos for pos, pid in enumerate(self.test_ids)}

        self.cv_metrics = pd.read_csv(self.results_dir / "cv_metrics.csv")
        self.run_metrics = pd.read_csv(self.results_dir / "run_metrics.csv")
        self.test_metrics = pd.read_csv(self.results_dir / "test_metrics.csv")

        # Precompute held-out predictions for ROC and confusion matrix rendering
        self._test_preds = {
            key: {
                "y_pred": self.models[key].predict(self.X_test),
                "y_prob": self.models[key].predict_proba(self.X_test)[:, 1],
            }
            for key in MODEL_ORDER
        }

    def _load_via_refit(self) -> None:
        """Refit the exact same seed=16 pipelines from data/darwin.csv if joblib unpickling fails."""
        import inspect
        import sklearn
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import PowerTransformer, RobustScaler
        from sklearn.svm import SVC

        seed = 16
        df = pd.read_csv(BASE_DIR / "data" / "darwin.csv")
        X = df.drop(columns=["ID", "class"])
        y = df["class"].map({"H": 0, "P": 1})
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, stratify=y, random_state=seed, test_size=0.2
        )

        lr_kwargs = {"alpha": 1000.0} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": 0.001}
        pipelines = {
            "logreg": Pipeline([("scaler", RobustScaler()), ("clf", LogisticRegression(max_iter=2000, **lr_kwargs))]),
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
                    n_estimators=300, max_depth=4, max_features="sqrt", min_samples_leaf=4, random_state=seed
                )),
            ]),
        }
        for pipe in pipelines.values():
            pipe.fit(X_train, y_train)

        feature_names = list(X_train.columns)
        importances = pipelines["rf"].named_steps["clf"].feature_importances_
        top_indices = np.argsort(importances)[::-1][:8]
        self.models = pipelines
        self.X_test = X_test
        self.y_test = y_test
        self.test_ids = df.loc[X_test.index, "ID"].tolist()
        self.feature_names = feature_names
        self.top_feature_stats = [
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
        self.seed = seed
        self.sklearn_version = str(sklearn.__version__)

    def get_participant_row(self, participant_id: str) -> tuple[pd.DataFrame, int]:
        """Return a 1-row feature DataFrame and integer true label for a test participant."""
        pos = self._id_to_pos[participant_id]
        row_df = self.X_test.iloc[[pos]].copy()
        true_label = int(self.y_test.iloc[pos])
        return row_df, true_label

    def predict_row(self, features_df: pd.DataFrame, model_key: str) -> dict[str, Any]:
        """Run single-row prediction and return label, probability, and confidence."""
        ordered = features_df[self.feature_names]
        model = self.models[model_key]
        pred = int(model.predict(ordered)[0])
        prob_patient = float(model.predict_proba(ordered)[0, 1])
        confidence = prob_patient if pred == 1 else (1.0 - prob_patient)
        return {
            "model_key": model_key,
            "model_name": MODEL_LABELS[model_key],
            "binary_pred": pred,
            "label": CLASS_NAMES[pred],
            "prob_patient": prob_patient,
            "confidence": confidence,
            "risk_band": _risk_band(prob_patient),
        }

    def compare_models(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Compare predictions from all 3 trained models on a single participant row."""
        rows = []
        for key in MODEL_ORDER:
            res = self.predict_row(features_df, key)
            rows.append({
                "Model": res["model_name"],
                "Prediction": res["label"],
                "P(Alzheimer's)": f"{res['prob_patient']:.1%}",
                "Confidence": f"{res['confidence']:.1%}",
                "Screening Band": res["risk_band"],
            })
        return pd.DataFrame(rows)

    def predict_batch(self, features_df: pd.DataFrame, ids: list[str], primary_key: str) -> pd.DataFrame:
        """Score a batch DataFrame across all 3 models and compute majority consensus."""
        ordered = features_df[self.feature_names]
        result = pd.DataFrame({"ID": ids})

        vote_matrix = []
        for key in MODEL_ORDER:
            model = self.models[key]
            preds = model.predict(ordered).astype(int)
            probs = model.predict_proba(ordered)[:, 1]
            vote_matrix.append(preds)
            label_short = "RF" if key == "rf" else ("SVM" if key == "svm" else "LogReg")
            result[f"{label_short} Pred"] = ["Patient (P)" if p == 1 else "Healthy (H)" for p in preds]
            result[f"{label_short} P(AD)"] = np.round(probs, 4)

        votes = np.sum(vote_matrix, axis=0)
        result["Consensus (of 3)"] = [
            f"Patient ({v}/3)" if v >= 2 else f"Healthy ({3 - v}/3)"
            for v in votes
        ]

        primary_short = "RF" if primary_key == "rf" else ("SVM" if primary_key == "svm" else "LogReg")
        result.insert(1, "Primary Prediction", result[f"{primary_short} Pred"])
        return result

    def prepare_uploaded_df(
        self, raw_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, list[str], pd.Series | None]:
        """Validate uploaded CSV schema, extract optional ID/class, and check numeric values."""
        if raw_df.empty:
            raise ValueError("The uploaded CSV file contains no participant rows.")

        missing = [col for col in self.feature_names if col not in raw_df.columns]
        if missing:
            preview = ", ".join(missing[:5])
            suffix = "..." if len(missing) > 5 else ""
            raise ValueError(
                f"Missing {len(missing)} required DARWIN feature column(s): {preview}{suffix}. "
                "Please use the sample CSV template."
            )

        if "ID" in raw_df.columns:
            ids = raw_df["ID"].astype(str).tolist()
        else:
            ids = [f"uploaded_{i + 1}" for i in range(len(raw_df))]

        true_labels: pd.Series | None = None
        if "class" in raw_df.columns:
            mapped = raw_df["class"].astype(str).str.strip().str.upper().map({"H": 0, "P": 1})
            if mapped.notna().all():
                true_labels = mapped.astype(int).reset_index(drop=True)

        features = raw_df[self.feature_names].copy()
        for col in self.feature_names:
            coerced = pd.to_numeric(features[col], errors="coerce")
            if coerced.isna().any():
                bad_count = int(coerced.isna().sum())
                raise ValueError(
                    f"Column '{col}' contains {bad_count} missing or non-numeric value(s). "
                    "All 450 kinematic features must be valid numbers."
                )
            features[col] = coerced

        return features.reset_index(drop=True), ids, true_labels

    def sample_csv_bytes(self, n: int = 5) -> bytes:
        """Export n unseen held-out rows with ID (and no class label) as UTF-8 CSV bytes."""
        sample_df = self.X_test.iloc[:n].copy()
        sample_df.insert(0, "ID", self.test_ids[:n])
        return sample_df.to_csv(index=False).encode("utf-8")

    def build_comparison_figure(self) -> plt.Figure:
        """Render grouped bar chart of 10×5-fold CV metrics with ± std error bars."""
        metrics = [
            ("cv_acc_mean", "cv_acc_std", "Accuracy"),
            ("cv_precision_mean", "cv_precision_std", "Precision"),
            ("cv_recall_mean", "cv_recall_std", "Recall"),
            ("cv_f1_mean", "cv_f1_std", "F1-Score"),
            ("cv_auc_mean", "cv_auc_std", "ROC-AUC"),
        ]
        x = np.arange(len(metrics))
        width = 0.25

        fig, ax = plt.subplots(figsize=(10.5, 5.4))
        for i, model_key in enumerate(MODEL_ORDER):
            row = self.cv_metrics.loc[self.cv_metrics["model"] == model_key].iloc[0]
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

    def build_roc_confusion_figure(self) -> plt.Figure:
        """Render 3 held-out confusion matrices above overlaid ROC curves."""
        fig = plt.figure(figsize=(11.5, 7.6))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.2], hspace=0.42, wspace=0.32)

        for idx, model_key in enumerate(MODEL_ORDER):
            ax_cm = fig.add_subplot(gs[0, idx])
            y_pred = self._test_preds[model_key]["y_pred"]
            cm = confusion_matrix(self.y_test, y_pred)
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=["Healthy (H)", "Patient (P)"],
            )
            disp.plot(ax=ax_cm, cmap="Blues", colorbar=False, values_format="d")
            acc = accuracy_score(self.y_test, y_pred)
            ax_cm.set_title(
                f"{MODEL_LABELS[model_key]}\n(Acc = {acc:.3f})",
                fontsize=10.5,
                fontweight="bold",
                pad=8,
            )
            ax_cm.set_xlabel("Predicted Label", fontsize=9)
            ax_cm.set_ylabel("True Label" if idx == 0 else "", fontsize=9)
            ax_cm.tick_params(labelsize=8.5)

        ax_roc = fig.add_subplot(gs[1, :])
        for model_key in MODEL_ORDER:
            y_prob = self._test_preds[model_key]["y_prob"]
            fpr, tpr, _ = roc_curve(self.y_test, y_prob)
            auc_val = roc_auc_score(self.y_test, y_prob)
            ax_roc.plot(
                fpr,
                tpr,
                color=MODEL_COLORS[model_key],
                linewidth=2.2,
                label=f"{MODEL_LABELS[model_key]} (AUC = {auc_val:.3f})",
            )

        ax_roc.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            linewidth=1.2,
            color="#64748b",
            label="Random Chance (AUC = 0.500)",
        )
        ax_roc.set_xlim(-0.01, 1.01)
        ax_roc.set_ylim(-0.01, 1.03)
        ax_roc.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=10, fontweight="bold")
        ax_roc.set_ylabel("True Positive Rate (Sensitivity)", fontsize=10, fontweight="bold")
        ax_roc.set_title(
            f"Held-Out Test ROC Curves (n = {len(self.y_test)}, seed = {self.seed})",
            fontsize=11.5,
            fontweight="bold",
            pad=10,
        )
        ax_roc.grid(True, linestyle="--", alpha=0.45, color="#94a3b8")
        ax_roc.spines["top"].set_visible(False)
        ax_roc.spines["right"].set_visible(False)
        ax_roc.legend(
            loc="lower right",
            frameon=True,
            facecolor="white",
            edgecolor="#cbd5e1",
            fontsize=9.5,
        )

        fig.suptitle(
            f"Held-Out Test Evaluation — Confusion Matrices & ROC Curves (n = {len(self.y_test)}, seed = {self.seed})",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )
        fig.subplots_adjust(left=0.08, right=0.97, top=0.89, bottom=0.08)
        return fig


@st.cache_resource
def load_predictor() -> AlzheimerPredictor:
    """Load and cache trained models, test split metadata, and metric tables."""
    return AlzheimerPredictor()


def _render_single_prediction(
    predictor: AlzheimerPredictor,
    row_df: pd.DataFrame,
    primary_key: str,
    true_label: int | None = None,
    reveal_truth: bool = False,
) -> None:
    """Render primary prediction metrics, progress bar, optional truth badge, and 3-model table."""
    primary = predictor.predict_row(row_df, primary_key)

    st.subheader("Screening Result")
    c1, c2, c3 = st.columns([1.4, 1.0, 1.2])
    with c1:
        st.metric(
            label=f"Primary Prediction ({primary['model_name']})",
            value=primary["label"],
        )
    with c2:
        st.metric(
            label="P(Alzheimer's)",
            value=f"{primary['prob_patient']:.1%}",
        )
    with c3:
        st.metric(
            label="Screening Band",
            value=primary["risk_band"].split(" (")[0],
        )

    st.progress(
        float(np.clip(primary["prob_patient"], 0.0, 1.0)),
        text=f"Estimated Alzheimer's probability: {primary['prob_patient']:.1%} (decision threshold: 50.0%)",
    )

    if reveal_truth and true_label is not None:
        true_name = CLASS_NAMES[true_label]
        if primary["binary_pred"] == true_label:
            st.success(f"Ground Truth: **{true_name}** — Primary model matched.")
        else:
            st.error(f"Ground Truth: **{true_name}** — Primary model misclassified this participant.")

    st.markdown("#### 3-Model Side-by-Side Comparison")
    comp_df = predictor.compare_models(row_df)
    st.dataframe(comp_df, hide_index=True, width="stretch")

    patient_votes = sum(predictor.predict_row(row_df, k)["binary_pred"] for k in MODEL_ORDER)
    if patient_votes == 3:
        st.caption("Model consensus: **3/3** models predict **Patient (Alzheimer's)**.")
    elif patient_votes == 0:
        st.caption("Model consensus: **3/3** models predict **Healthy Control**.")
    else:
        majority = "Patient (Alzheimer's)" if patient_votes >= 2 else "Healthy Control"
        st.caption(
            f"Model consensus: **{max(patient_votes, 3 - patient_votes)}/3** models predict **{majority}** (mixed signal)."
        )


def _render_sidebar(predictor: AlzheimerPredictor) -> str:
    """Render sidebar controls and dataset facts, returning the selected primary model key."""
    with st.sidebar:
        st.header("Configuration")
        primary_key = st.selectbox(
            "Primary Model",
            options=MODEL_ORDER,
            index=0,
            format_func=lambda k: MODEL_LABELS[k],
            help="Random Forest achieved the highest 10×5-fold CV accuracy (88.6%) and ROC-AUC (0.962).",
        )

        st.divider()
        st.subheader("Dataset Quick Facts")
        st.markdown(
            f"""
            - **Source:** UCI DARWIN (handwriting kinematics)
            - **Participants:** 174 (89 Patient, 85 Healthy)
            - **Features:** 450 (18 metrics × 25 tasks)
            - **Train / Test Split:** 80% / 20% stratified (`n = 35` unseen)
            - **Random Seed:** `{predictor.seed}`
            - **scikit-learn:** `{predictor.sklearn_version}`
            """
        )
        st.divider()
        st.caption(
            "CIS-315 Introduction to Artificial Intelligence — "
            "Final Project Prototype"
        )
    return primary_key


def _render_predict_tab(predictor: AlzheimerPredictor, primary_key: str) -> None:
    """Render Tab 1: Held-out participant + what-if sliders, and CSV upload mode."""
    input_mode = st.radio(
        "Choose Input Mode",
        options=["Unseen Test Participant (Held-Out Set)", "Upload CSV"],
        horizontal=True,
    )

    if input_mode == "Unseen Test Participant (Held-Out Set)":
        col_sel, col_opt = st.columns([2, 1.5])
        with col_sel:
            participant_id = st.selectbox(
                "Select Held-Out Test Participant",
                options=predictor.test_ids,
                help="These 35 participants were excluded from model training.",
            )
        with col_opt:
            st.write("")
            st.write("")
            reveal_truth = st.checkbox("Reveal Ground Truth Label", value=False)

        base_row_df, true_label = predictor.get_participant_row(participant_id)
        modified_row_df = base_row_df.copy()

        # Reset slider state cleanly whenever the selected participant changes
        if st.session_state.get("active_participant_id") != participant_id:
            st.session_state["active_participant_id"] = participant_id
            for stat in predictor.top_feature_stats:
                feat = stat["feature"]
                st.session_state[f"slider_{participant_id}_{feat}"] = float(base_row_df[feat].iloc[0])

        with st.expander("What-If Feature Sliders (Top 8 Random Forest Features)", expanded=True):
            hdr_l, hdr_r = st.columns([3, 1])
            with hdr_l:
                st.caption(
                    "Adjust the 8 most important kinematic features to see how predictions respond in real time. "
                    "Healthy vs. Patient medians below are computed from the **training set only**."
                )
            with hdr_r:
                if st.button("Reset Sliders", width="stretch"):
                    for stat in predictor.top_feature_stats:
                        feat = stat["feature"]
                        st.session_state[f"slider_{participant_id}_{feat}"] = float(base_row_df[feat].iloc[0])
                    st.rerun()

            slider_cols = st.columns(2)
            modified_count = 0
            for idx, stat in enumerate(predictor.top_feature_stats):
                feat = stat["feature"]
                orig_val = float(base_row_df[feat].iloc[0])
                lo = float(min(stat["train_min"], orig_val))
                hi = float(max(stat["train_max"], orig_val))
                if lo == hi:
                    hi = lo + 1.0
                step = float(_slider_step(lo, hi))
                state_key = f"slider_{participant_id}_{feat}"
                if state_key not in st.session_state:
                    st.session_state[state_key] = orig_val

                with slider_cols[idx % 2]:
                    new_val = st.slider(
                        label=f"{feat}  (importance {stat['importance']:.3f})",
                        min_value=lo,
                        max_value=hi,
                        step=step,
                        key=state_key,
                    )
                    is_changed = abs(new_val - orig_val) > max(1e-9, abs(orig_val) * 1e-6)
                    if is_changed:
                        modified_count += 1
                    tag = " · *modified*" if is_changed else ""
                    st.caption(
                        f"Train medians — Healthy: `{_format_num(stat['healthy_median'])}` | "
                        f"Patient: `{_format_num(stat['patient_median'])}` | "
                        f"Original: `{_format_num(orig_val)}`{tag}"
                    )
                    modified_row_df[feat] = float(new_val)

            if modified_count:
                st.info(
                    f"Showing **what-if simulation** with {modified_count} modified feature(s). "
                    "Ground truth refers to the original unmodified participant."
                )

        _render_single_prediction(
            predictor=predictor,
            row_df=modified_row_df,
            primary_key=primary_key,
            true_label=true_label,
            reveal_truth=reveal_truth,
        )
    else:
        st.markdown(
            "Upload a CSV containing all **450 DARWIN kinematic feature columns**. "
            "Optional `ID` and `class` (`H` / `P`) columns are handled automatically and excluded from model input."
        )
        st.download_button(
            label="Download Sample CSV (5 Unseen Participants)",
            data=predictor.sample_csv_bytes(n=5),
            file_name="darwin_sample_5_unseen.csv",
            mime="text/csv",
        )
        uploaded_file = st.file_uploader("Upload DARWIN CSV file", type=["csv"])
        if uploaded_file is None:
            st.info("Upload a CSV above (or download the 5-participant sample to test right away).")
            return

        try:
            raw_df = pd.read_csv(uploaded_file)
            features_df, ids, true_labels = predictor.prepare_uploaded_df(raw_df)
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read CSV file: {exc}")
            return

        if len(features_df) == 1:
            reveal_truth = False
            if true_labels is not None:
                reveal_truth = st.checkbox("Reveal Ground Truth Label", value=False)
            st.caption(f"Scoring participant: **{ids[0]}**")
            _render_single_prediction(
                predictor=predictor,
                row_df=features_df,
                primary_key=primary_key,
                true_label=int(true_labels.iloc[0]) if true_labels is not None else None,
                reveal_truth=reveal_truth,
            )
        else:
            batch_df = predictor.predict_batch(features_df, ids, primary_key)
            if true_labels is not None:
                batch_df["True Class"] = ["Patient (P)" if y == 1 else "Healthy (H)" for y in true_labels]

            n_total = len(batch_df)
            n_patient = int((batch_df["Primary Prediction"] == "Patient (P)").sum())
            n_healthy = n_total - n_patient

            st.subheader("Batch Screening Summary")
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Participants", n_total)
            m2.metric("Predicted Patient (P)", n_patient)
            m3.metric("Predicted Healthy (H)", n_healthy)

            st.dataframe(batch_df, hide_index=True, width="stretch")
            st.download_button(
                label="Download Predictions CSV",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="darwin_predictions.csv",
                mime="text/csv",
            )


def _format_cv_table(cv_df: pd.DataFrame) -> pd.DataFrame:
    """Format 10×5-fold CV table with human-readable mean ± std strings."""
    rows = []
    for key in MODEL_ORDER:
        r = cv_df.loc[cv_df["model"] == key].iloc[0]
        rows.append({
            "Model": MODEL_LABELS[key],
            "Accuracy": f"{r['cv_acc_mean']:.4f} ± {r['cv_acc_std']:.4f}",
            "Precision": f"{r['cv_precision_mean']:.4f} ± {r['cv_precision_std']:.4f}",
            "Recall": f"{r['cv_recall_mean']:.4f} ± {r['cv_recall_std']:.4f}",
            "F1-Score": f"{r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f}",
            "ROC-AUC": f"{r['cv_auc_mean']:.4f} ± {r['cv_auc_std']:.4f}",
        })
    return pd.DataFrame(rows)


def _format_test_table(test_df: pd.DataFrame) -> pd.DataFrame:
    """Format held-out split metrics table."""
    rows = []
    for key in MODEL_ORDER:
        r = test_df.loc[test_df["model"] == key].iloc[0]
        rows.append({
            "Model": MODEL_LABELS[key],
            "Accuracy": f"{r['test_acc']:.4f}",
            "Precision": f"{r['test_precision']:.4f}",
            "Recall": f"{r['test_recall']:.4f}",
            "Specificity": f"{r['test_specificity']:.4f}",
            "F1-Score": f"{r['test_f1']:.4f}",
            "ROC-AUC": f"{r['test_auc']:.4f}",
        })
    return pd.DataFrame(rows)


def _render_eval_tab(predictor: AlzheimerPredictor) -> None:
    """Render Tab 2: Live Matplotlib charts and complete CV / per-run / test tables."""
    st.subheader("Model Comparison — 10×5-Fold Repeated Stratified CV")
    fig_cmp = predictor.build_comparison_figure()
    st.pyplot(fig_cmp, width="stretch")
    plt.close(fig_cmp)

    st.dataframe(_format_cv_table(predictor.cv_metrics), hide_index=True, width="stretch")

    st.divider()
    st.subheader(f"Held-Out Test Evaluation (n = {len(predictor.y_test)}, seed = {predictor.seed})")
    fig_roc = predictor.build_roc_confusion_figure()
    st.pyplot(fig_roc, width="stretch")
    plt.close(fig_roc)

    st.dataframe(_format_test_table(predictor.test_metrics), hide_index=True, width="stretch")
    st.caption(
        "Note: On a small held-out set (n = 35), each participant shifts accuracy by ~2.9%. "
        "The 10×5-fold CV table above gives the more reliable estimate of generalization performance."
    )

    st.divider()
    st.subheader("Per-Run Breakdown (Runs 1–10)")
    run_model_key = st.selectbox(
        "Select Model for Per-Run Table",
        options=MODEL_ORDER,
        index=0,
        format_func=lambda k: MODEL_LABELS[k],
    )
    sub = predictor.run_metrics.loc[predictor.run_metrics["model"] == run_model_key].copy()
    sub = sub.drop(columns=["model"]).rename(
        columns={
            "run": "Run",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1-Score",
            "roc_auc": "ROC-AUC",
        }
    )
    display_rows = [
        {
            "Run": str(int(row["Run"])),
            "Accuracy": f"{row['Accuracy']:.4f}",
            "Precision": f"{row['Precision']:.4f}",
            "Recall": f"{row['Recall']:.4f}",
            "F1-Score": f"{row['F1-Score']:.4f}",
            "ROC-AUC": f"{row['ROC-AUC']:.4f}",
        }
        for _, row in sub.iterrows()
    ]
    display_rows.append({
        "Run": "Mean ± Std",
        "Accuracy": f"{sub['Accuracy'].mean():.4f} ± {sub['Accuracy'].std(ddof=1):.4f}",
        "Precision": f"{sub['Precision'].mean():.4f} ± {sub['Precision'].std(ddof=1):.4f}",
        "Recall": f"{sub['Recall'].mean():.4f} ± {sub['Recall'].std(ddof=1):.4f}",
        "F1-Score": f"{sub['F1-Score'].mean():.4f} ± {sub['F1-Score'].std(ddof=1):.4f}",
        "ROC-AUC": f"{sub['ROC-AUC'].mean():.4f} ± {sub['ROC-AUC'].std(ddof=1):.4f}",
    })
    st.dataframe(pd.DataFrame(display_rows), hide_index=True, width="stretch")


def main() -> None:
    """Entry point for the Streamlit web application."""
    st.set_page_config(
        page_title="DARWIN Alzheimer's Screening",
        page_icon="🧠",
        layout="wide",
    )

    predictor = load_predictor()
    primary_key = _render_sidebar(predictor)

    st.title("Alzheimer's Disease Screening — DARWIN Handwriting Analysis")
    st.caption(
        "Academic coursework prototype (CIS-315 Introduction to Artificial Intelligence) trained on the "
        "UCI DARWIN handwriting kinematics dataset. For educational and research demonstration only — "
        "**not** a medical diagnostic tool."
    )

    tab_predict, tab_eval = st.tabs([
        "Predict & What-If Analysis",
        "Model Evaluation & Visualizations",
    ])
    with tab_predict:
        _render_predict_tab(predictor, primary_key)
    with tab_eval:
        _render_eval_tab(predictor)


if __name__ == "__main__":
    main()
