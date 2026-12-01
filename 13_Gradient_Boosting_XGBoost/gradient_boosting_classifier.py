"""
Aim: Implement a Gradient Boosting classifier using scikit-learn, tune hyperparameters
with GridSearchCV, and inspect feature importance.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split


def main() -> None:
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [2, 3],
        "learning_rate": [0.05, 0.1, 0.3],
    }

    grid = GridSearchCV(
        GradientBoostingClassifier(random_state=42),
        param_grid,
        cv=3,
        scoring="accuracy",
    )
    grid.fit(X_train, y_train)

    print("Best parameters :", grid.best_params_)
    print(f"Best CV accuracy: {grid.best_score_:.4f}")

    best_model = grid.best_estimator_
    print(f"Test accuracy   : {accuracy_score(y_test, best_model.predict(X_test)):.4f}")

    importance = pd.Series(best_model.feature_importances_, index=iris.feature_names).sort_values()
    print("\nFeature Importance:")
    print(importance.sort_values(ascending=False))

    plt.figure(figsize=(8, 5))
    importance.plot(kind="barh", title="Gradient Boosting Feature Importance")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
