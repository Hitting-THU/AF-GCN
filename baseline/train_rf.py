# train_rf.py

import os
import argparse
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from metrics_utils import compute_metrics_np, _valid_mask_np


def load_data(path):
    data = np.load(path)
    return data["X"], data["Y"]


def train_rf(data_dir, mode, output_dir):
    print(f"\n[INFO] Mode: {mode}")

    train_path = os.path.join(data_dir, f"train_{mode}.npz")
    val_path = os.path.join(data_dir, f"val_{mode}.npz")
    test_path = os.path.join(data_dir, f"test_{mode}.npz")

    X_train, Y_train = load_data(train_path)
    X_val, Y_val = load_data(val_path)
    X_test, Y_test = load_data(test_path)

    print(f"[INFO] Train: X={X_train.shape}, Y={Y_train.shape}")
    print(f"[INFO] Val:   X={X_val.shape}, Y={Y_val.shape}")
    print(f"[INFO] Test:  X={X_test.shape}, Y={Y_test.shape}")

    train_mask = _valid_mask_np(Y_train)
    print(f"[INFO] Train valid samples: {train_mask.sum()} / {len(Y_train)}")

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=16,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train[train_mask], Y_train[train_mask])

    Y_val_pred = model.predict(X_val)
    Y_test_pred = model.predict(X_test)

    val_metrics = compute_metrics_np(Y_val, Y_val_pred)
    test_metrics = compute_metrics_np(Y_test, Y_test_pred)

    print("\n[RESULT] Validation Metrics:")
    print(val_metrics)

    print("\n[RESULT] Test Metrics:")
    print(test_metrics)

    os.makedirs(output_dir, exist_ok=True)

    np.savez_compressed(
        os.path.join(output_dir, f"rf_pred_{mode}.npz"),
        Y_val=Y_val,
        Y_val_pred=Y_val_pred,
        Y_test=Y_test,
        Y_test_pred=Y_test_pred,
    )

    with open(os.path.join(output_dir, f"rf_metrics_{mode}.txt"), "w") as f:
        f.write("Validation:\n")
        f.write(str(val_metrics) + "\n\n")
        f.write("Test:\n")
        f.write(str(test_metrics) + "\n")

    print(f"\n[INFO] Results saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument(
        "--mode", type=str, default="full", choices=["full", "gps", "etc"]
    )
    parser.add_argument("--output_dir", type=str, default="results_rf")

    args = parser.parse_args()
    train_rf(data_dir=args.data_dir, mode=args.mode, output_dir=args.output_dir)
