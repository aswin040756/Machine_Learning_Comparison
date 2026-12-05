
import os
from data_loader import load_data
from train_model import train_models
from evaluate import evaluate_models
from visualize import create_visualizations

def main():

    os.makedirs("outputs", exist_ok=True)

    print("STUDENT PASS/FAIL CLASSIFICATION")
    print("--------------------------------")

    X_train, X_test, y_train, y_test = load_data()

    print("\nTraining Data:", len(X_train))
    print("Testing Data:", len(X_test))

    models = train_models(X_train, y_train)

    results, best_name, cm, report, best_model = evaluate_models(
        models, X_test, y_test
    )

    print("\nMODEL COMPARISON")
    print(results.round(3).to_string(index=False))

    print("\nBEST MODEL:", best_name)

    print("\nCONFUSION MATRIX")
    print(cm)

    print("\nWHY THIS MODEL?")
    print(
        best_name,
        "was selected because it achieved the highest F1-score "
        "among the three tested models."
    )

    results.to_csv(
        "outputs/model_comparison.csv", index=False
    )

    import pandas as pd

    pd.DataFrame(report).transpose().to_csv(
        "outputs/classification_report.csv"
    )

    with open("outputs/best_model.txt", "w") as file:
        file.write("Best Model: " + best_name)

    create_visualizations(results, cm)

    print("\nAll results saved in the outputs folder.")
    print("Project completed successfully!")

if __name__ == "__main__":
    main()
