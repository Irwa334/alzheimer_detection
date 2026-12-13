import pandas as pd
import numpy as np
from const import darwin_path
from sklearn import model_selection
from const import seed
class DataLoader:
    """Loads the Data set and create stratified Output"""
    def __init__(self, csv_path: str = darwin_path):
        """ Load the csv path"""
        self.csv_path = csv_path
    def _load(self) -> tuple[pd.DataFrame,pd.Series,pd.Series]:
        """Loads The data and returns X,y,IDs
            It drops the ID and class column for X
            Maps class H:0 and P:1
        """
        df = pd.read_csv(self.csv_path)
        X = df.drop(columns=["ID","class"])
        y = df["class"].map({"H":0,"P":1})
        ID = df["ID"]
        return X,y,ID
    def stratify(self,test_size : float ,seed :int = seed,):
        """
             Returns a stratified Sample of data
             It drops the ID and class column for X
             Maps class H:0 and P:1
        """
        X,y,_ = self._load()
        X_train, X_test, y_train, y_test =  model_selection.train_test_split(X,y,stratify=y,random_state=seed,test_size=test_size)
        return X_train, X_test, y_train,y_test