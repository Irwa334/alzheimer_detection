import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score,GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from const import darwin_path,seed
from dataloader import DataLoader
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold,RepeatedStratifiedKFold

from test import test


def main():
    data_loader = DataLoader()
    full_pipeline = Pipeline([
        ("Scaler", StandardScaler()),
        ("cfg", RandomForestClassifier())
    ])
    param_grids = [
    {
        "Scaler": [StandardScaler(), RobustScaler()],
        "cfg": [LogisticRegression(max_iter=1000)],
        "cfg__C": [0.01, 0.1, 1.0, 10.0],
    },
    {
        "Scaler": ["passthrough"],
        "cfg": [RandomForestClassifier(random_state=seed)],
        "cfg__n_estimators": [300],
        "cfg__max_depth": [2,6],
        "cfg__max_features": ["sqrt", 0.2],
        "cfg__min_samples_leaf": [1, 3, 5],
    },
    {
        "Scaler": [StandardScaler(), RobustScaler()],
        "cfg": [KNeighborsClassifier()],
        "cfg__n_neighbors": [3, 5, 9, 15],
        "cfg__weights": ["uniform", "distance"],
        "cfg__p": [1, 2],
    },
]
    X_train, X_test, y_train,y_test = data_loader.stratify(test_size=0.2)

    model = RandomForestClassifier(random_state=seed)
    
    cv = RepeatedStratifiedKFold(n_splits=5,n_repeats=5, random_state=seed)
    gridsearch = GridSearchCV(full_pipeline,param_grid=param_grids,cv=cv,scoring="roc_auc",return_train_score=True,n_jobs=-1)
    gridsearch.fit(X_train,y_train)
    print(gridsearch.best_params_)
    print(gridsearch.best_score_)
    results_df = pd.DataFrame(gridsearch.cv_results_)
    cols = ["rank_test_score", "param_Scaler", "param_cfg", "param_cfg__max_depth", "mean_test_score", "std_test_score"]
    print(results_df[cols].sort_values("rank_test_score").to_string(index=False))
    print("-"*32)
    print_result(results_df,KNeighborsClassifier)
    print_result(results_df,RandomForestClassifier)
    print_result(results_df,LogisticRegression)
    test(X_train, X_test, y_train, y_test, gridsearch.best_estimator_)

    #cv_eval = cross_val_predict(model,X_train,y_train,cv=cv)
    #cm = confusion_matrix(y_train,cv_eval)
    
    
def print_result(results_df,instance):
    print("Printing Results For ", instance)
    df = results_df[
        results_df["param_cfg"].apply(lambda x: isinstance(x, instance))
    ].sort_values("rank_test_score")

    # 2. Keep only the KNN hyperparameter columns + scores
    param_cols = [
        c for c in results_df.columns
        if c.startswith("param_cfg__") and df[c].notna().any()
    ]
    display_cols = (
        ["rank_test_score", "param_Scaler"]
        + param_cols
        + ["mean_train_score", "mean_test_score", "std_test_score"]
    )
    print(df[display_cols].head(5).to_string(index=False)) 
if __name__ == "__main__":
    main()


