
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def create_visualizations(results_df, cm):

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fail", "Pass"],
        yticklabels=["Fail", "Pass"]
    )

    plt.title("Confusion Matrix - Best Model")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

    results_df.set_index("Model")[metrics].plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("Classification Model Comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1.1)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("outputs/metrics_comparison.png")
    plt.close()
