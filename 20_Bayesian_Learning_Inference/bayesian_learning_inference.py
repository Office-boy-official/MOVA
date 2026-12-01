"""
Aim: Implement Bayesian learning with posterior inference, 95% credible intervals,
and sequential Bayesian updating over streaming observations.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import multivariate_normal


def main() -> None:
    np.random.seed(42)

    n_samples = 50
    X = np.linspace(0, 10, n_samples)
    y_true = 2 * X + 1
    y = y_true + np.random.normal(0, 1, n_samples)

    plt.figure(figsize=(8, 6))
    plt.scatter(X, y, label="Observed data", color="blue")
    plt.plot(X, y_true, label="True line", color="red", linewidth=2)
    plt.xlabel("X")
    plt.ylabel("y")
    plt.title("Synthetic Data and True Line")
    plt.legend()
    plt.tight_layout()
    plt.show()

    prior_mean = np.array([0.0, 0.0])
    prior_cov = np.array([[10.0, 0.0], [0.0, 10.0]])
    X_design = np.vstack([X, np.ones_like(X)]).T
    sigma_squared = 1.0
    likelihood_cov = sigma_squared * np.identity(n_samples)

    prior_cov_inv = np.linalg.inv(prior_cov)
    likelihood_cov_inv = np.linalg.inv(likelihood_cov)
    posterior_cov = np.linalg.inv(prior_cov_inv + X_design.T @ likelihood_cov_inv @ X_design)
    posterior_mean = posterior_cov @ (prior_cov_inv @ prior_mean + X_design.T @ likelihood_cov_inv @ y)

    print("Posterior mean [slope, intercept]:", posterior_mean)
    print("Posterior std  [slope, intercept]:", np.sqrt(np.diag(posterior_cov)))

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5))
    slope_range = np.linspace(-5, 5, 100)
    intercept_range = np.linspace(-5, 5, 100)
    slope_grid, intercept_grid = np.meshgrid(slope_range, intercept_range)
    grid = np.dstack([slope_grid, intercept_grid])

    plt.subplot(1, 2, 1)
    plt.contour(slope_grid, intercept_grid, multivariate_normal.pdf(grid, mean=prior_mean, cov=prior_cov), levels=10, cmap="Blues")
    plt.title("Prior Distribution")
    plt.xlabel("Slope")
    plt.ylabel("Intercept")

    plt.subplot(1, 2, 2)
    plt.contour(slope_grid, intercept_grid, multivariate_normal.pdf(grid, mean=posterior_mean, cov=posterior_cov), levels=10, cmap="Reds")
    plt.title("Posterior Distribution")
    plt.xlabel("Slope")
    plt.ylabel("Intercept")
    plt.tight_layout()
    plt.show()

    posterior_samples = np.random.multivariate_normal(posterior_mean, posterior_cov, 500)
    predictions = np.array([X_design @ sample for sample in posterior_samples])
    mean_pred = np.mean(predictions, axis=0)
    std_dev = np.std(predictions, axis=0)

    plt.figure(figsize=(8, 6))
    plt.scatter(X, y, color="blue", label="Observed data")
    plt.plot(X, y_true, label="True line", color="red", linewidth=2)
    plt.plot(X, mean_pred, label="Posterior mean prediction", color="green", linewidth=2)
    plt.fill_between(X, mean_pred - 1.96 * std_dev, mean_pred + 1.96 * std_dev, color="green", alpha=0.2, label="95% interval")
    plt.xlabel("X")
    plt.ylabel("y")
    plt.title("Posterior Predictions with Uncertainty")
    plt.legend()
    plt.tight_layout()
    plt.show()

    post_std = np.sqrt(np.diag(posterior_cov))
    print("\n95% Credible Intervals:")
    for name, mean_val, std_val in zip(["slope", "intercept"], posterior_mean, post_std):
        print(f"{name:9s}: mean = {mean_val:.3f}, 95% CI = ({mean_val - 1.96 * std_val:.3f}, {mean_val + 1.96 * std_val:.3f})")

    print("\nSequential Bayesian Updating:")
    for n in [0, 5, 20, 50]:
        Xn, yn = X_design[:n], y[:n]
        cov_n = np.linalg.inv(prior_cov_inv + Xn.T @ Xn / sigma_squared)
        mean_n = cov_n @ (prior_cov_inv @ prior_mean + Xn.T @ yn / sigma_squared)
        print(f"After {n:2d} points -> slope = {mean_n[0]:.3f}, intercept = {mean_n[1]:.3f}, slope std = {np.sqrt(cov_n[0, 0]):.3f}")


if __name__ == "__main__":
    main()
