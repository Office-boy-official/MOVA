"""
Aim: Implement cross-validation techniques (k-Fold, Stratified k-Fold, Leave-One-Out,
and Time-Series Split) for robust model evaluation.
"""

from sklearn.datasets import load_iris
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedKFold, TimeSeriesSplit, cross_val_score
from sklearn.tree import DecisionTreeClassifier


def main() -> None:
    X, y = load_iris(return_X_y=True)
    model = DecisionTreeClassifier(random_state=42)
    k = 5

    kfold = KFold(n_splits=k, shuffle=True, random_state=42)
    kfold_scores = cross_val_score(model, X, y, cv=kfold, scoring="accuracy")
    print(f"k-Fold Cross-Validation Accuracy: {kfold_scores}")
    print(f"Mean Accuracy (k-Fold): {kfold_scores.mean():.4f}\n")

    stratified_kfold = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    stratified_scores = cross_val_score(model, X, y, cv=stratified_kfold, scoring="accuracy")
    print(f"Stratified k-Fold Accuracy: {stratified_scores}")
    print(f"Mean Accuracy (Stratified k-Fold): {stratified_scores.mean():.4f}\n")

    f1_scorer = make_scorer(f1_score, average="weighted")
    f1_scores = cross_val_score(model, X, y, cv=stratified_kfold, scoring=f1_scorer)
    print(f"Stratified k-Fold F1-Score: {f1_scores}")
    print(f"Mean F1-Score (Stratified k-Fold): {f1_scores.mean():.4f}\n")

    loo_scores = cross_val_score(model, X, y, cv=LeaveOneOut(), scoring="accuracy")
    print(f"Mean Accuracy (LOOCV): {loo_scores.mean():.4f}")

    ts_scores = cross_val_score(model, X, y, cv=TimeSeriesSplit(n_splits=k), scoring="accuracy")
    print(f"Mean Accuracy (Time-Series Split): {ts_scores.mean():.4f}")


if __name__ == "__main__":
    main()
