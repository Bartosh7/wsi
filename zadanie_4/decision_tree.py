from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np


@dataclass
class Node:
    feature_idx: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional[Node] = None
    right: Optional[Node] = None
    prob_pos: Optional[float] = None

    def is_leaf(self) -> bool:
        return self.prob_pos is not None


class DecisionTreeClassifier:
    def __init__(
        self,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        criterion: Literal["gini", "entropy"] = "gini",
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.root: Optional[Node] = None

    def _impurity(self, p: np.ndarray) -> np.ndarray:
        if self.criterion == "gini":
            return 2.0 * p * (1.0 - p)
        if self.criterion == "entropy":
            p_safe = np.clip(p, 1e-12, 1.0 - 1e-12)
            ent = -(p_safe * np.log2(p_safe) + (1.0 - p_safe) * np.log2(1.0 - p_safe))
            return np.where((p <= 0.0) | (p >= 1.0), 0.0, ent)
        raise ValueError(f"Nieznane kryterium: {self.criterion}")

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[Optional[int], Optional[float]]:
        n_samples, n_features = X.shape
        total_ones = int(np.sum(y))
        parent_imp = float(self._impurity(np.array([total_ones / n_samples]))[0])

        best_gain = 0.0
        best_feature: Optional[int] = None
        best_threshold: Optional[float] = None

        left_n = np.arange(1, n_samples, dtype=np.float64)
        right_n = n_samples - left_n
        leaf_ok = (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)

        for feat_idx in range(n_features):
            order = np.argsort(X[:, feat_idx])
            x_sorted = X[order, feat_idx]
            y_sorted = y[order]

            valid = leaf_ok & (x_sorted[:-1] != x_sorted[1:])
            if not np.any(valid):
                continue

            left_ones = np.cumsum(y_sorted)[:-1]
            right_ones = total_ones - left_ones

            p_left = left_ones[valid] / left_n[valid]
            p_right = right_ones[valid] / right_n[valid]

            weighted_imp = (
                left_n[valid] * self._impurity(p_left)
                + right_n[valid] * self._impurity(p_right)
            ) / n_samples
            gains = parent_imp - weighted_imp

            best_local = int(np.argmax(gains))
            if gains[best_local] > best_gain:
                best_gain = float(gains[best_local])
                best_feature = feat_idx
                split_pos = np.flatnonzero(valid)[best_local]
                best_threshold = float(
                    (x_sorted[split_pos] + x_sorted[split_pos + 1]) / 2.0
                )

        return best_feature, best_threshold

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeClassifier:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.root = self._build_tree(X, y, depth=0)
        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        n_samples = len(y)
        prob_pos = float(np.mean(y))

        if (
            prob_pos in (0.0, 1.0)
            or n_samples < self.min_samples_split
            or n_samples < 2 * self.min_samples_leaf
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return Node(prob_pos=prob_pos)

        feat_idx, thresh = self._best_split(X, y)
        if feat_idx is None or thresh is None:
            return Node(prob_pos=prob_pos)

        left_mask = X[:, feat_idx] <= thresh
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)

        return Node(
            feature_idx=feat_idx,
            threshold=thresh,
            left=left_child,
            right=right_child,
        )

    def print_tree(
        self,
        feature_names: list[str],
        max_print_depth: int = 3,
    ) -> None:
        if self.root is None:
            print("Drzewo nie zostalo jeszcze wytrenowane.")
            return
        self._print_node(self.root, feature_names, 0, max_print_depth)

    def _print_node(
        self,
        node: Node,
        feature_names: list[str],
        depth: int,
        max_print_depth: int,
    ) -> None:
        indent = "  " * depth
        if node.is_leaf():
            assert node.prob_pos is not None
            pred = int(node.prob_pos >= 0.5)
            print(f"{indent}-> klasa {pred} (p={node.prob_pos:.2f})")
            return
        if depth >= max_print_depth:
            print(f"{indent}...")
            return

        assert node.feature_idx is not None and node.threshold is not None
        assert node.left is not None and node.right is not None
        name = feature_names[node.feature_idx]
        print(f"{indent}if {name} <= {node.threshold:.3f}:")
        self._print_node(node.left, feature_names, depth + 1, max_print_depth)
        print(f"{indent}else ({name} > {node.threshold:.3f}):")
        self._print_node(node.right, feature_names, depth + 1, max_print_depth)

    def _traverse(self, x: np.ndarray, node: Node) -> float:
        while not node.is_leaf():
            assert node.feature_idx is not None and node.threshold is not None
            if x[node.feature_idx] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        assert node.prob_pos is not None
        return node.prob_pos

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.root is None:
            raise RuntimeError("Model nie zostal jeszcze wytrenowany.")
        X = np.asarray(X, dtype=np.float64)
        probs = np.array([self._traverse(row, self.root) for row in X])
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(np.int64)


if __name__ == "__main__":
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    from data_utils import load_and_split_data

    X_train, X_test, y_train, y_test, _ = load_and_split_data()

    for depth in (3, 5, 10, None):
        tree = DecisionTreeClassifier(max_depth=depth, criterion="gini")
        tree.fit(X_train, y_train)
        tr_f1 = f1_score(y_train, tree.predict(X_train))
        te_acc = accuracy_score(y_test, tree.predict(X_test))
        te_f1 = f1_score(y_test, tree.predict(X_test))
        te_auc = roc_auc_score(y_test, tree.predict_proba(X_test)[:, 1])
        print(
            f"max_depth={str(depth):<4} | "
            f"Train F1={tr_f1:.3f} | "
            f"Test Acc={te_acc:.3f}, F1={te_f1:.3f}, AUC={te_auc:.3f}"
        )
