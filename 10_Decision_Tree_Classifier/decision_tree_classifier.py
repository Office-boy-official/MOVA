"""
Aim: Build a Decision Tree classifier, control hyperparameters such as tree depth
to avoid overfitting, and visualize the decision tree.
"""

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


def main() -> None:
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    clf = DecisionTreeClassifier(max_depth=3, random_state=42)
    clf.fit(X_train, y_train)
    print(f"Training Accuracy (max_depth=3): {clf.score(X_train, y_train):.4f}")
    print(f"Testing Accuracy  (max_depth=3): {clf.score(X_test, y_test):.4f}")

    print("\nDepth  Train   Test")
    for depth in [1, 2, 3, None]:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_train, y_train)
        print(f"{str(depth):5s}  {tree.score(X_train, y_train):.4f}  {tree.score(X_test, y_test):.4f}")

    plt.figure(figsize=(12, 8))
    plot_tree(
        clf,
        filled=True,
        feature_names=iris.feature_names,
        class_names=list(iris.target_names),
    )
    plt.title("Decision Tree Classifier (max_depth=3)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
