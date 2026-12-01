"""
Aim: Implement a Support Vector Machine (SVM) classifier on the Iris dataset,
evaluate classification metrics, and visualize the decision boundary.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def main() -> None:
    iris = load_iris()
    X = iris.data
    y_binary = (iris.target == 0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.2, random_state=42)

    svm_model = SVC(kernel="linear")
    svm_model.fit(X_train, y_train)
    y_pred = svm_model.predict(X_test)

    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    X_train_2d = X_train[:, :2]
    X_test_2d = X_test[:, :2]
    svm_2d = SVC(kernel="linear").fit(X_train_2d, y_train)

    x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
    y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05), np.arange(y_min, y_max, 0.05))
    grid_pred = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, grid_pred, alpha=0.75, cmap="coolwarm")
    plt.scatter(X_train_2d[:, 0], X_train_2d[:, 1], c=y_train, edgecolors="k", marker="o", label="Training data")
    plt.scatter(X_test_2d[:, 0], X_test_2d[:, 1], c=y_test, marker="x", s=70, label="Test data")
    plt.title("SVM Decision Boundary (Linear Kernel)")
    plt.xlabel("Sepal Length")
    plt.ylabel("Sepal Width")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
