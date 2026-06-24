"""
在测试集 test.npz 上评估 GFNet，并保存预测结果。
需先运行 train_gfnet.py 生成 best_gfnet.pt。
"""

import os

import numpy as np
import torch

from train_gfnet import (
    CHECKPOINT_PATH,
    GPS_AUX_WEIGHT,
    TEST_PATH,
    build_model,
    compute_metrics,
    evaluate,
    get_device,
    load_adj_tensor,
    load_checkpoint,
    load_node_metadata,
    make_dataloader,
)


def collect_predictions(model, loader, a_hat, device):
    model.eval()
    y_true_list = []
    y_pred_list = []

    with torch.no_grad():
        for batch in loader:
            x_gps, x_etc, y, _, _, slot_ids, weekday_idx = batch
            x_gps = x_gps.to(device)
            x_etc = x_etc.to(device)
            y = y.to(device)
            slot_ids = slot_ids.to(device)
            weekday_idx = weekday_idx.to(device)

            y_etc_pred, _, _ = model(x_gps, x_etc, a_hat, slot_ids, weekday_idx)
            y_true_list.append(y.cpu().numpy())
            y_pred_list.append(y_etc_pred.cpu().numpy())

    return np.concatenate(y_true_list, axis=0), np.concatenate(y_pred_list, axis=0)


def main():
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"未找到权重 {CHECKPOINT_PATH}，请先运行 python train_gfnet.py。"
        )

    device = get_device()
    node_meta = load_node_metadata()
    a_hat = load_adj_tensor(device)

    test_loader, test_data = make_dataloader(TEST_PATH, node_meta, shuffle=False)

    gps_dim = test_data["X_gps"].shape[-1]
    etc_dim = test_data["X_etc"].shape[-1]

    model = build_model(gps_dim, etc_dim, node_meta, device)
    load_checkpoint(model, CHECKPOINT_PATH, device)

    print("=" * 50)
    print("GFNet 测试集评估")
    print("数据:", TEST_PATH)
    print("days:", list(test_data["days"]))
    print("样本窗口数:", len(test_loader.dataset))
    print("权重:", CHECKPOINT_PATH)
    print("-" * 50)

    val_total, val_etc, val_gps, val_alpha = evaluate(
        model, test_loader, a_hat, device, GPS_AUX_WEIGHT
    )
    metrics = compute_metrics(model, test_loader, a_hat, device)

    print(f"Test Total Loss: {val_total:.4f}")
    print(f"Test ETC MAE (loss): {val_etc:.4f} s")
    print(f"Test GPS Aux MAE: {val_gps:.4f} s")
    print(f"Mean α: {val_alpha:.4f}")
    print(f"MAE:  {metrics['mae']:.4f} s")
    print(f"RMSE: {metrics['rmse']:.4f} s")
    print(f"MAPE: {metrics['mape']:.2f} %")
    print(f"有效预测点数: {metrics['n']}")

    y_true, y_pred = collect_predictions(model, test_loader, a_hat, device)

    out_path = "test_predictions_gfnet.npz"
    np.savez(
        out_path,
        y_true=y_true,
        y_pred=y_pred,
        days=test_data["days"],
    )
    print(f"预测结果已保存: {out_path}")
    print("  y_true / y_pred 形状: (num_windows, pred_len, N, 1)")
    print("=" * 50)


if __name__ == "__main__":
    main()
