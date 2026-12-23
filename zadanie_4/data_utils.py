from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42
DATA_PATH = Path(__file__).resolve().parent / "dataset" / "winequality-red.csv"


def load_and_split_data(
    csv_path: Path = DATA_PATH,
    quality_threshold: int = 6,
    train_ratio: float = 0.8,
    random_state: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(csv_path, sep=";")
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    feature_names = [col for col in df.columns if col != "quality"]
    X = df[feature_names].to_numpy(dtype=np.float64)
    y = (df["quality"] >= quality_threshold).astype(np.int64).to_numpy()

    split_idx = int(len(df) * train_ratio)
    return X[:split_idx], X[split_idx:], y[:split_idx], y[split_idx:], feature_names


def kfold_indices(
    n_samples: int,
    n_splits: int = 5,
    random_state: int = RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(random_state)
    indices = rng.permutation(n_samples)
    chunks = np.array_split(indices, n_splits)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_splits):
        val_idx = chunks[i]
        train_idx = np.concatenate(chunks[:i] + chunks[i + 1 :])
        folds.append((train_idx, val_idx))
    return folds


def inspect_dataset(csv_path: Path = DATA_PATH) -> None:
    df = pd.read_csv(csv_path, sep=";")
    print(f"Liczba probek: {len(df)}, liczba cech: {df.shape[1] - 1}")
    print(f"Brakujace wartosci: {int(df.isna().sum().sum())}")
    print("\nRozklad 'quality':")
    print(df["quality"].value_counts().sort_index().to_string())

    X_train, X_test, y_train, y_test, _ = load_and_split_data(csv_path)

    print("\nPodzial 80/20 (prog quality >= 6):")
    for name, y_part in (("Train", y_train), ("Test", y_test)):
        total = len(y_part)
        n_pos = int(np.sum(y_part == 1))
        n_neg = total - n_pos
        print(
            f"  {name:<5} (n={total:4d}): "
            f"klasa 0 = {n_neg:3d} ({n_neg / total * 100:5.1f}%), "
            f"klasa 1 = {n_pos:3d} ({n_pos / total * 100:5.1f}%)"
        )


if __name__ == "__main__":
    inspect_dataset()
