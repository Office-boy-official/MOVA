"""
Aim: Implement regularized linear regression models (Ridge, Lasso, and ElasticNet)
on a synthetic regression dataset and compare their performance.
"""

import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def main() -> None:
    X, y = make_regression(n_samples=100, n_features=10, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.1),
        "ElasticNet": ElasticNet(alpha=0.1, l1_ratio=0.5),
    }

    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        print(f"{name:10s} -> MSE: {mse:.4f} | R2: {r2:.4f}")

    plt.figure(figsize=(10, 6))
    plt.plot(y_test, label="True values", marker="o", markersize=5)
    for name, y_pred in predictions.items():
        plt.plot(y_pred, label=f"{name} predictions", marker="x", markersize=5)
    plt.legend()
    plt.title("Regularized Regression Predictions vs True Values")
    plt.xlabel("Sample Index")
    plt.ylabel("Target Value")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
