
import pandas as pd
from sklearn.model_selection import train_test_split

def load_data():
    data = pd.read_csv("dataset/students.csv")

    data = data.dropna()

    X = data.drop("pass_fail", axis=1)
    y = data["pass_fail"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test
