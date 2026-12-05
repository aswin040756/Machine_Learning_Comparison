
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

def evaluate_models(models, X_test, y_test):

    results = []
    predictions = {}

    for name, model in models.items():

        y_pred = model.predict(X_test)
        predictions[name] = y_pred

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred, pos_label="Pass", zero_division=0
            ),
            "Recall": recall_score(
                y_test, y_pred, pos_label="Pass", zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, y_pred, pos_label="Pass", zero_division=0
            )
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score", ascending=False
    )

    best_name = results_df.iloc[0]["Model"]
    best_model = models[best_name]
    best_predictions = predictions[best_name]

    cm = confusion_matrix(
        y_test,
        best_predictions,
        labels=["Fail", "Pass"]
    )

    report = classification_report(
        y_test,
        best_predictions,
        labels=["Fail", "Pass"],
        zero_division=0,
        output_dict=True
    )

    return results_df, best_name, cm, report, best_model
