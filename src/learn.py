import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from const import seed
from dataloader import DataLoader
from test import test


def main():
    data_loader = DataLoader()
    X_train, X_test, y_train, y_test = data_loader.stratify(test_size=0.2)

    full_pipeline = Pipeline([
        ("Scaler", StandardScaler()),
        ("Select", SelectKBest(score_func=f_classif)),
        ("cfg", RandomForestClassifier()),
    ])

    # Dictionary instead of list -> one GridSearchCV per algorithm
    model_grids = {
        "LogisticRegression": {
            "Scaler": [StandardScaler(), RobustScaler()],
            "Select__k": [30, 60, 100, 150, "all"],
            "cfg": [LogisticRegression(max_iter=1000)],
            "cfg__alpha": [100.0, 10.0, 1.0, 0.1],  # alpha = 1/C in scikit-learn 1.10+
        },
        "RandomForest": {
            "Scaler": ["passthrough"],
            "Select__k": [30, 60, 100, 150, "all"],
            "cfg": [RandomForestClassifier(random_state=seed)],
            "cfg__n_estimators": [300],
            "cfg__max_depth": [2, 6],
            "cfg__max_features": ["sqrt", 0.2],
            "cfg__min_samples_leaf": [1, 3, 5],
        },
        "KNN": {
            "Scaler": [StandardScaler(), RobustScaler()],
            "Select__k": [30, 60, 100, 150, "all"],
            "cfg": [KNeighborsClassifier()],
            "cfg__n_neighbors": [3, 5, 9, 15],
            "cfg__weights": ["uniform", "distance"],
            "cfg__p": [1, 2],
        },
    }

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)

    best_models = {}
    searches = {}

    # 1. Fit & inspect CV results for each algorithm strictly inside X_train
    for name, grid in model_grids.items():
        search = GridSearchCV(
            full_pipeline,
            param_grid=grid,
            cv=cv,
            scoring="roc_auc",
            return_train_score=True,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)

        best_models[name] = search.best_estimator_
        searches[name] = search

        print(f"\n{'=' * 50}")
        print(f"{name} | Best CV ROC-AUC: {search.best_score_:.4f}")
        print(f"Best Params: {search.best_params_}")
        print_result(pd.DataFrame(search.cv_results_))

    # 2. Test each algorithm's winning pipeline on X_test
    print(f"\n{'#' * 50}\nLOCKED X_TEST EVALUATION\n{'#' * 50}")
    for name, model in best_models.items():
        print(f"\n--- Testing {name} ---")
        test(X_train, X_test, y_train, y_test, model)


def print_result(results_df):
    df = results_df.sort_values("rank_test_score")
    param_cols = [
        c for c in df.columns
        if c.startswith("param_cfg__") and df[c].notna().any()
    ]
    display_cols = (
        ["rank_test_score", "param_Scaler", "param_Select__k"]
        + param_cols
        + ["mean_train_score", "mean_test_score", "std_test_score"]
    )
    print(df[display_cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()