from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, RobustScaler
from sklearn.svm import SVC

from const import seed
from dataloader import DataLoader


def build_models():
    """Simpler, more general pipelines chosen from earlier CV runs."""
    return {
        "logreg": Pipeline([
            ("scaler", RobustScaler()),
            ("clf", LogisticRegression(alpha=1000.0, max_iter=2000)),  # 300.0 is close; 1000.0 is steadier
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


def main():
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    # 1. Fixed train/test split for the Streamlit demo (keep seed=1 or 42, not cherry-picked seed=3)
    X_train, X_test, y_train, y_test = DataLoader().stratify(test_size=0.2)
    X_all = pd.concat([X_train, X_test]).sort_index()
    y_all = pd.concat([
        pd.Series(y_train, index=X_train.index),
        pd.Series(y_test, index=X_test.index),
    ]).sort_index()

    # 2. Realistic average score across 50 different ~35-person splits
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=seed)
    cv_rows = []
    for name, pipe in build_models().items():
        scores = cross_validate(
            pipe, X_all, y_all, cv=cv,
            scoring=["accuracy", "roc_auc", "f1", "recall"],
            n_jobs=-1,
        )
        cv_rows.append({
            "model": name,
            "cv_acc_mean": round(scores["test_accuracy"].mean(), 4),
            "cv_acc_std": round(scores["test_accuracy"].std(), 4),
            "cv_auc_mean": round(scores["test_roc_auc"].mean(), 4),
            "cv_f1_mean": round(scores["test_f1"].mean(), 4),
            "cv_recall_mean": round(scores["test_recall"].mean(), 4),
        })

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv("results/cv_metrics.csv", index=False)
    print("\n=== Average Over 50 Splits (All 174 Rows) ===")
    print(cv_df.to_string(index=False))

    # 3. Fit each final model on X_train once and save separately for app.py
    test_rows = []
    for name, pipe in build_models().items():
        pipe.fit(X_train, y_train)
        joblib.dump(pipe, f"models/{name}.joblib")

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        test_rows.append({
            "model": name,
            "test_acc": round(accuracy_score(y_test, y_pred), 4),
            "test_auc": round(roc_auc_score(y_test, y_prob), 4),
            "test_f1": round(f1_score(y_test, y_pred), 4),
            "test_recall": round(recall_score(y_test, y_pred), 4),
            "test_specificity": round(recall_score(y_test, y_pred, pos_label=0), 4),
        })

    # Save held-out split so app.py can score unseen participants live
    joblib.dump(
        {"X_test": X_test, "y_test": y_test, "sklearn_version": sklearn.__version__, "seed": seed},
        "models/test_split.joblib",
    )

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv("results/test_metrics.csv", index=False)
    print(f"\n=== Single Held-Out Split (seed={seed}, n={len(y_test)}) ===")
    print(test_df.to_string(index=False))
    print(f"\nSaved models and split to models/ (scikit-learn {sklearn.__version__})")


if __name__ == "__main__":
    main()