from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_utils import RANDOM_SEED, kfold_indices, load_and_split_data
from decision_tree import DecisionTreeClassifier

PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def evaluate_tree_cv(
    X: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    criterion: Literal["gini", "entropy"] = "gini",
) -> tuple[float, float, float]:
    """Zwraca srednie (Train F1, Val F1, Val ROC-AUC) po foldach."""
    train_f1s, val_f1s, val_aucs = [], [], []

    for tr_idx, va_idx in folds:
        model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            criterion=criterion,
        )
        model.fit(X[tr_idx], y[tr_idx])

        train_f1s.append(f1_score(y[tr_idx], model.predict(X[tr_idx])))
        val_f1s.append(f1_score(y[va_idx], model.predict(X[va_idx])))
        val_aucs.append(roc_auc_score(y[va_idx], model.predict_proba(X[va_idx])[:, 1]))

    return (
        float(np.mean(train_f1s)),
        float(np.mean(val_f1s)),
        float(np.mean(val_aucs)),
    )


def study_max_depth(
    X_train: np.ndarray,
    y_train: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    depths = list(range(1, 16))
    results: dict[str, dict[str, list[float]]] = {
        "gini": {"train": [], "val": []},
        "entropy": {"train": [], "val": []},
    }

    for crit in ("gini", "entropy"):
        for d in depths:
            tr_f1, va_f1, _ = evaluate_tree_cv(
                X_train, y_train, folds, max_depth=d, criterion=crit
            )
            results[crit]["train"].append(tr_f1)
            results[crit]["val"].append(va_f1)

    plt.figure(figsize=(7.5, 4.2))
    plt.plot(depths, results["gini"]["train"], "--o", label="Train F1 (Gini)")
    plt.plot(depths, results["gini"]["val"], "-o", label="Val F1 (Gini)")
    plt.plot(depths, results["entropy"]["val"], "-s", label="Val F1 (Entropy)")
    plt.xlabel("max_depth")
    plt.ylabel("F1-score (5-fold CV)")
    plt.title("Wplyw maksymalnej glebokosci drzewa na jakosc klasyfikacji")
    plt.xticks(depths)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "max_depth_cv.png", dpi=150)
    plt.close()


def study_min_samples_leaf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    leaf_sizes = [1, 2, 5, 10, 15, 20, 30, 50]
    train_f1s, val_f1s, val_aucs = [], [], []

    for leaf in leaf_sizes:
        tr_f1, va_f1, va_auc = evaluate_tree_cv(
            X_train,
            y_train,
            folds,
            max_depth=None,
            min_samples_leaf=leaf,
            criterion="gini",
        )
        train_f1s.append(tr_f1)
        val_f1s.append(va_f1)
        val_aucs.append(va_auc)

    plt.figure(figsize=(7.5, 4.2))
    plt.plot(leaf_sizes, train_f1s, "--o", label="Train F1")
    plt.plot(leaf_sizes, val_f1s, "-o", label="Val F1")
    plt.plot(leaf_sizes, val_aucs, "-^", label="Val ROC-AUC")
    plt.xlabel("min_samples_leaf")
    plt.ylabel("Wartosc metryki (5-fold CV)")
    plt.title("Wplyw parametru min_samples_leaf (max_depth=None, Gini)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "min_samples_leaf_cv.png", dpi=150)
    plt.close()


def select_best_params(
    X_train: np.ndarray,
    y_train: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[Literal["gini", "entropy"], int | None, int, float]:
    """Przeszukuje siatke hiperparametrow w 5-fold CV (optymalizacja Val ROC-AUC)."""
    best_score = -1.0
    best_cfg: tuple[Literal["gini", "entropy"], int | None, int] = ("gini", 5, 5)

    for crit in ("gini", "entropy"):
        for depth in (3, 5, 7, 10, 12, None):
            for leaf in (1, 3, 5, 10, 15, 20):
                _, _, val_auc = evaluate_tree_cv(
                    X_train,
                    y_train,
                    folds,
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    criterion=crit,
                )
                if val_auc > best_score:
                    best_score = val_auc
                    best_cfg = (crit, depth, leaf)

    return best_cfg[0], best_cfg[1], best_cfg[2], best_score


def main() -> None:
    PLOTS_DIR.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test, _ = load_and_split_data()
    folds = kfold_indices(len(y_train), n_splits=5, random_state=RANDOM_SEED)

    print("1/4 Badanie max_depth (Gini vs Entropy)...")
    study_max_depth(X_train, y_train, folds)

    print("2/4 Badanie min_samples_leaf...")
    study_min_samples_leaf(X_train, y_train, folds)

    print("3/4 Dobor optymalnych hiperparametrow (5-fold CV, wg ROC-AUC)...")
    best_crit, best_depth, best_leaf, best_cv_auc = select_best_params(
        X_train, y_train, folds
    )
    print(
        f"    Optymalne: criterion={best_crit}, max_depth={best_depth}, "
        f"min_samples_leaf={best_leaf} (CV ROC-AUC={best_cv_auc:.4f})\n"
    )

    print("4/4 Porownanie na zbiorze testowym...\n")

    configs: list[tuple[str, int | None, int, Literal["gini", "entropy"], str, str]] = [
        ("Drzewo (d=7, Gini)", 7, 1, "gini", "tab:blue", "-"),
        ("Drzewo (d=7, Entropy)", 7, 1, "entropy", "tab:blue", "--"),
        ("Drzewo (d=None, Gini)", None, 1, "gini", "tab:green", "-"),
        ("Drzewo (d=None, Entropy)", None, 1, "entropy", "tab:green", "--"),
        (
            f"Drzewo opt. (d={best_depth}, l={best_leaf}, {best_crit})",
            best_depth,
            best_leaf,
            best_crit,
            "tab:red",
            "-",
        ),
    ]

    print(
        f"{'Model':<38} | {'CV F1':>6} | {'CV AUC':>6} | {'Acc':>6} | "
        f"{'F1':>6} | {'AUC':>6} | Macierz (TN, FP, FN, TP)"
    )
    print("-" * 108)

    plt.figure(figsize=(7.2, 5.2))

    for name, depth, leaf, crit, color, style in configs:
        _, cv_f1, cv_auc = evaluate_tree_cv(
            X_train,
            y_train,
            folds,
            max_depth=depth,
            min_samples_leaf=leaf,
            criterion=crit,
        )
        model = DecisionTreeClassifier(
            max_depth=depth, min_samples_leaf=leaf, criterion=crit
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        cm = tuple(int(x) for x in confusion_matrix(y_test, preds).ravel())

        print(
            f"{name:<38} | {cv_f1:6.4f} | {cv_auc:6.4f} | {acc:6.4f} | "
            f"{f1:6.4f} | {auc:6.4f} | {cm}"
        )

        fpr, tpr, _ = roc_curve(y_test, probs)
        lw = 2.0 if color == "tab:red" else 1.5
        plt.plot(
            fpr,
            tpr,
            linestyle=style,
            color=color,
            linewidth=lw,
            label=f"{name} (AUC={auc:.3f})",
        )

    baseline_cv_f1s, baseline_cv_aucs = [], []
    for tr_idx, va_idx in folds:
        lr_cv = make_pipeline(
            StandardScaler(), LogisticRegression(random_state=RANDOM_SEED)
        )
        lr_cv.fit(X_train[tr_idx], y_train[tr_idx])
        baseline_cv_f1s.append(
            f1_score(y_train[va_idx], lr_cv.predict(X_train[va_idx]))
        )
        baseline_cv_aucs.append(
            roc_auc_score(y_train[va_idx], lr_cv.predict_proba(X_train[va_idx])[:, 1])
        )
    baseline_cv_f1 = float(np.mean(baseline_cv_f1s))
    baseline_cv_auc = float(np.mean(baseline_cv_aucs))

    baseline = make_pipeline(
        StandardScaler(), LogisticRegression(random_state=RANDOM_SEED)
    )
    baseline.fit(X_train, y_train)
    b_preds = baseline.predict(X_test)
    b_probs = baseline.predict_proba(X_test)[:, 1]
    b_acc = accuracy_score(y_test, b_preds)
    b_f1 = f1_score(y_test, b_preds)
    b_auc = roc_auc_score(y_test, b_probs)
    b_cm = tuple(int(x) for x in confusion_matrix(y_test, b_preds).ravel())

    print(
        f"{'Regresja logistyczna (baseline)':<38} | {baseline_cv_f1:6.4f} | "
        f"{baseline_cv_auc:6.4f} | {b_acc:6.4f} | {b_f1:6.4f} | "
        f"{b_auc:6.4f} | {b_cm}"
    )

    fpr, tpr, _ = roc_curve(y_test, b_probs)
    plt.plot(
        fpr,
        tpr,
        color="black",
        linewidth=2.0,
        label=f"Regresja logistyczna (AUC={b_auc:.3f})",
    )

    plt.plot([0, 1], [0, 1], "k:", alpha=0.4, label="Klasyfikator losowy")
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("Porownanie krzywych ROC na zbiorze testowym")
    plt.legend(loc="lower right", fontsize=8.0)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_comparison.png", dpi=150)
    plt.close()

    print(f"\nWykresy zapisano w: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
