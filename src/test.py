from const import seed


from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.metrics import recall_score



def test(X_train, X_test, y_train, y_test, best_model):
    
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # print("AUC (y_pred - WRONG):", round(roc_auc_score(y_test, y_pred), 4))
    print("AUC ", round(roc_auc_score(y_test, y_prob), 4))
    print("Accuracy:            ", round(accuracy_score(y_test, y_pred), 4))
    print("F1 Score:            ", round(f1_score(y_test, y_pred), 4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    print("\nIndex overlap:", len(set(X_train.index) & set(X_test.index)))
    print("Same columns: ", list(X_train.columns) == list(X_test.columns))
    print("y_test counts:\n", y_test.value_counts().to_dict())

    errors = X_test.assign(true=y_test, pred=y_pred, prob=y_prob)
    print("\nMisclassified rows:")
    print(errors[errors["true"] != errors["pred"]][["true", "pred", "prob"]].sort_values("prob"))

    print(f"Recall (Sensitivity): {recall_score(y_test, y_pred):.4f}")
    print(f"Specificity:          {recall_score(y_test, y_pred, pos_label=0):.4f}")