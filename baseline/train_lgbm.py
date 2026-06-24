# train_lgbm.py

import os
import argparse
import numpy as np
import lightgbm as lgb

from metrics_utils import compute_metrics_np, _valid_mask_np


def load_data(path):
    data = np.load(path)
    return data["X"], data["Y"]


def train_lgbm(data_dir, mode, output_dir):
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
    val_mask = _valid_mask_np(Y_val)

    params = {
        "objective": "regression",
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 8,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "seed": 42,
    }

    lgb_train = lgb.Dataset(X_train[train_mask], label=Y_train[train_mask])
    lgb_val = lgb.Dataset(
        X_val[val_mask], label=Y_val[val_mask], reference=lgb_train
    )

    model = lgb.train(
        params=params,
        train_set=lgb_train,
        valid_sets=[lgb_val],
        num_boost_round=2000,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    Y_val_pred = model.predict(X_val)
    Y_test_pred = model.predict(X_test)

    val_metrics = compute_metrics_np(Y_val, Y_val_pred)
    test_metrics = compute_metrics_np(Y_test, Y_test_pred)

    print("\n[RESULT] Validation Metrics:")
    print(val_metrics)

    print("\n[RESULT] Test Metrics:")
    print(test_metrics)

    os.makedirs(output_dir, exist_ok=True)

    model.save_model(os.path.join(output_dir, f"lgbm_{mode}.txt"))

    np.savez_compressed(
        os.path.join(output_dir, f"lgbm_pred_{mode}.npz"),
        Y_val=Y_val,
        Y_val_pred=Y_val_pred,
        Y_test=Y_test,
        Y_test_pred=Y_test_pred,
    )

    with open(os.path.join(output_dir, f"lgbm_metrics_{mode}.txt"), "w") as f:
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
    parser.add_argument("--output_dir", type=str, default="results_lgbm")

    args = parser.parse_args()
    train_lgbm(data_dir=args.data_dir, mode=args.mode, output_dir=args.output_dir)
