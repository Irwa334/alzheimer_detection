import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from const import darwin_path
def main():
    df = pd.read_csv(darwin_path)
    print("-"*32)
    print(df.head(2))
    # Check Na Columnts
    print("-"*32)
    print("NA Columns ", df.isna().sum().sum())
    print("-"*32)
    print("Duplicated Columns = ", df.duplicated().sum())
    print("-"*32)
    # pd.set_option("display.max_rows", None)
    # pd.set_option("display.max_columns", None)
    # pd.set_option("display.width", 1000)
    print("Describe", df.describe())
    print("-"*32)
    print("All The columns")
    print("-"*32)
    df.info(verbose=True, show_counts=True)
    print("-"*32)
    print("The Number Of Categories")
    print(df["class"].value_counts())
    # df.hist(bins=50, figsize=(12,8))
    # plt.show()
    # x = df.drop(columns=["ID","class"])
    # y = df["class"].map({"H":0,"P":1})
    #X_train,X_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)
    #model = RandomForestClassifier(random_state=800)
    #model.fit(X_train, y_train)
    # accuracies = []
    # f1_scores = []
    # # 3. Evaluate on this split's 35 unseen test rows
    # y_pred = model.predict(X_test)
    # accuracies.append(accuracy_score(y_test, y_pred))
    # f1_scores.append(f1_score(y_test, y_pred))
    # print(f"Accuracy: {np.mean(accuracies):.3f} ± {np.std(accuracies):.3f}")
    # print(f"F1-Score: {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}")
if __name__=="__main__":
    main()