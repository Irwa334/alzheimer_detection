import tempfile
import time
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, RobustScaler
from sklearn.svm import SVC

from const import seed
from dataloader import DataLoader
from test import test


def main():
    data_loader = DataLoader()
    X_train, X_test, y_train, y_test = data_loader.stratify(test_size=0.2)

    model_grids = {
        "LogisticRegression": {
            "Scaler": [PowerTransformer(method="yeo-johnson"), RobustScaler()],
            "cfg": [LogisticRegression(max_iter=2000)],
            "cfg__alpha": [1000.0, 300.0, 100.0, 10.0, 1.0],
        },
        "SVM": [
            {
                "Scaler": [PowerTransformer(method="yeo-johnson"), RobustScaler()],
                "cfg": [CalibratedClassifierCV(SVC(), cv=5, ensemble=False)],
                "cfg__estimator__kernel": ["linear"],
                "cfg__estimator__C": [0.001, 0.01, 0.1, 1.0],
            },
            {
                "Scaler": [PowerTransformer(method="yeo-johnson"), RobustScaler()],
                "cfg": [CalibratedClassifierCV(SVC(), cv=5, ensemble=False)],
                "cfg__estimator__kernel": ["rbf"],
                "cfg__estimator__C": [0.1, 1.0, 10.0],
                "cfg__estimator__gamma": ["scale", 0.001, 0.01],
            },
        ],
        "RandomForest": {
            "Scaler": ["passthrough"],
            "cfg": [RandomForestClassifier(random_state=seed)],
            "cfg__n_estimators": [300],
            "cfg__max_depth": [2, 4, 6],
            "cfg__max_features": ["sqrt", 0.2],
            "cfg__min_samples_leaf": [2, 4, 6],
        },
        "KNN": {
            "Scaler": [PowerTransformer(method="yeo-johnson"), RobustScaler()],
            "cfg": [KNeighborsClassifier()],
            "cfg__n_neighbors": [5, 9, 15, 21],
            "cfg__weights": ["uniform", "distance"],
            "cfg__p": [1, 2],
        },
    }

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)

    best_models = {}
    searches = {}

    with tempfile.TemporaryDirectory() as cache_dir:
        full_pipeline = Pipeline(
            [
                ("Scaler", RobustScaler()),
                ("cfg", RandomForestClassifier(random_state=seed)),
            ],
            memory=cache_dir,
        )

        for name, grid in model_grids.items():
            t0 = time.perf_counter()
            print(f"\nRunning {name}...")
            search = GridSearchCV(
                full_pipeline,
                param_grid=grid,
                cv=cv,
                scoring=["neg_log_loss", "roc_auc", "accuracy", "recall"],
                refit="neg_log_loss",
                return_train_score=True,
                n_jobs=-1,
                verbose=1,
            )
            search.fit(X_train, y_train)
            elapsed = time.perf_counter() - t0

            best_est = search.best_estimator_
            best_est.memory = None

            best_models[name] = best_est
            searches[name] = search

            best_idx = search.best_index_
            best_auc = search.cv_results_["mean_test_roc_auc"][best_idx]
            best_acc = search.cv_results_["mean_test_accuracy"][best_idx]
            best_rec = search.cv_results_["mean_test_recall"][best_idx]

            print(f"\n{'=' * 60}")
            print(
                f"{name} ({elapsed:.1f}s) | Best CV LogLoss: {-search.best_score_:.4f} | "
                f"CV AUC: {best_auc:.4f} | CV Acc: {best_acc:.4f} | CV Recall: {best_rec:.4f}"
            )
            print(f"Best Params: {search.best_params_}")
            print_result(pd.DataFrame(search.cv_results_))

        print(f"\n{'#' * 60}\nLOCKED X_TEST EVALUATION\n{'#' * 60}")
        for name, model in best_models.items():
            print(f"\n--- Testing {name} ---")
            test(X_train, X_test, y_train, y_test, model)


def print_result(results_df):
    df = results_df.sort_values("rank_test_neg_log_loss")
    param_cols = [
        c for c in df.columns
        if c.startswith("param_cfg__") and df[c].notna().any()
    ]
    display_cols = (
        ["rank_test_neg_log_loss", "param_Scaler"]
        + param_cols
        + [
            "mean_train_neg_log_loss",
            "mean_test_neg_log_loss",
            "std_test_neg_log_loss",
            "mean_test_roc_auc",
            "mean_test_accuracy",
            "mean_test_recall",
        ]
    )
    print(df[display_cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()