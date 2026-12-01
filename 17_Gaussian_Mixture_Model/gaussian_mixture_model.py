"""
Aim: Implement Gaussian Mixture Models (GMM) for density estimation and unsupervised clustering.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture


def main() -> None:
    X, _ = make_blobs(n_samples=500, centers=3, cluster_std=0.60, random_state=42)

    gmm = GaussianMixture(n_components=3, random_state=42)
    gmm.fit(X)
    print("Component Means:\n", gmm.means_)
    print("Component Weights:", gmm.weights_)

    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c="black", s=40)
    ax = plt.gca()
    for mean, cov in zip(gmm.means_, gmm.covariances_):
        eigvals, eigvecs = np.linalg.eigh(cov)
        axes_len = 2.0 * np.sqrt(2.0) * np.sqrt(eigvals)
        unit_vec = eigvecs[0] / np.linalg.norm(eigvecs[0])
        angle = np.degrees(np.arctan2(unit_vec[1], unit_vec[0]))
        ax.add_patch(Ellipse(mean, axes_len[0], axes_len[1], angle=angle, color="red", alpha=0.4))
    plt.title("Gaussian Mixture Model Components")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()
    plt.show()

    labels = gmm.predict(X)
    print("Points per cluster:", np.bincount(labels))
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, s=40, cmap="viridis")
    plt.title("GMM Unsupervised Clustering")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()
    plt.show()

    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 100),
        np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 100),
    )
    density = np.exp(gmm.score_samples(np.column_stack([xx.ravel(), yy.ravel()]))).reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, density, levels=10, cmap="Blues")
    plt.scatter(X[:, 0], X[:, 1], c="black", s=40, alpha=0.5)
    plt.title("Density Estimation with GMM")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
