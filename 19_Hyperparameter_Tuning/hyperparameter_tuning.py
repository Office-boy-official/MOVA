"""
Aim: Systematically explore hyperparameter combinations using GridSearchCV and
RandomizedSearchCV to optimize Random Forest classification performance.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split


def main() -> None:
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = RandomForestClassifier(random_state=42)

    param_grid = {
        "n_estimators": [10, 50, 100, 200],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }
    grid_search = GridSearchCV(
        estimator=model, param_grid=param_grid, cv=5, scoring="accuracy", n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    print("Best Parameters (Grid Search)      :", grid_search.best_params_)
    print(f"Best Accuracy   (Grid Search)      : {grid_search.best_score_:.4f}")

    param_dist = {
        "n_estimators": [int(x) for x in np.linspace(10, 200, num=20)],
        "max_depth": [None] + [int(x) for x in np.linspace(10, 30, num=5)],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "bootstrap": [True, False],
    }
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=50,
        cv=5,
        scoring="accuracy",
        random_state=42,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)
    print("Best Parameters (Randomized Search):", random_search.best_params_)
    print(f"Best Accuracy   (Randomized Search): {random_search.best_score_:.4f}")

    best_model = random_search.best_estimator_
    y_pred = best_model.predict(X_test)
    print("\nClassification Report (Test Set):\n", classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
