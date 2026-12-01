"""
Aim: Train a Random Forest ensemble, experiment with the number of trees and feature
sampling, and compare its performance against a single Decision Tree.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def main() -> None:
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    dt_model = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
    y_pred_dt = dt_model.predict(X_test)
    accuracy_dt = accuracy_score(y_test, y_pred_dt)
    precision_dt = precision_score(y_test, y_pred_dt, average="macro")
    recall_dt = recall_score(y_test, y_pred_dt, average="macro")

    print("Decision Tree Performance:")
    print(f"Accuracy : {accuracy_dt:.4f}")
    print(f"Precision: {precision_dt:.4f}")
    print(f"Recall   : {recall_dt:.4f}\n")

    results = []
    for n_estimators in [10, 50, 100, 200]:
        for max_features in ["sqrt", "log2", None]:
            rf = RandomForestClassifier(
                n_estimators=n_estimators, max_features=max_features, random_state=42
            )
            rf.fit(X_train, y_train)
            y_pred_rf = rf.predict(X_test)
            results.append(
                {
                    "n_estimators": n_estimators,
                    "max_features": str(max_features),
                    "accuracy": accuracy_score(y_test, y_pred_rf),
                    "precision": precision_score(y_test, y_pred_rf, average="macro"),
                    "recall": recall_score(y_test, y_pred_rf, average="macro"),
                }
            )

    results_df = pd.DataFrame(results)
    print("Random Forest Performance Across Hyperparameters:")
    print(results_df)

    plt.figure(figsize=(10, 6))
    for feat_mode, group in results_df.groupby("max_features"):
        plt.plot(group["n_estimators"], group["accuracy"], marker="o", label=f"RF (max_features={feat_mode})")
    plt.axhline(y=accuracy_dt, color="r", linestyle="--", label="Decision Tree Accuracy")
    plt.title("Random Forest vs Decision Tree Accuracy")
    plt.xlabel("Number of Trees in Random Forest")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
