"""
在验证集 val.npz 上评估 GFNet。
需先运行 train_gfnet.py 生成 best_gfnet.pt。
"""

import os

from train_gfnet import (
    CHECKPOINT_PATH,
    GPS_AUX_WEIGHT,
    VAL_PATH,
    build_model,
    compute_metrics,
    evaluate,
    get_device,
    load_adj_tensor,
    load_checkpoint,
    load_node_metadata,
    make_dataloader,
)


def main():
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"未找到权重 {CHECKPOINT_PATH}，请先运行 python train_gfnet.py。"
        )

    device = get_device()
    node_meta = load_node_metadata()
    a_hat = load_adj_tensor(device)

    val_loader, val_data = make_dataloader(VAL_PATH, node_meta, shuffle=False)

    gps_dim = val_data["X_gps"].shape[-1]
    etc_dim = val_data["X_etc"].shape[-1]

    model = build_model(gps_dim, etc_dim, node_meta, device)
    load_checkpoint(model, CHECKPOINT_PATH, device)

    print("=" * 50)
    print("GFNet 验证集评估")
    print("数据:", VAL_PATH)
    print("days:", list(val_data["days"]))
    print("样本窗口数:", len(val_loader.dataset))
    print("权重:", CHECKPOINT_PATH)
    print("-" * 50)

    val_total, val_etc, val_gps, val_alpha = evaluate(
        model, val_loader, a_hat, device, GPS_AUX_WEIGHT
    )
    metrics = compute_metrics(model, val_loader, a_hat, device)

    print(f"Val Total Loss: {val_total:.4f}")
    print(f"Val ETC MAE (选模指标): {val_etc:.4f} s")
    print(f"Val GPS Aux MAE: {val_gps:.4f} s")
    print(f"Mean α: {val_alpha:.4f}")
    print(f"MAE:  {metrics['mae']:.4f} s")
    print(f"RMSE: {metrics['rmse']:.4f} s")
    print(f"MAPE: {metrics['mape']:.2f} %")
    print(f"有效预测点数: {metrics['n']}")
    print("=" * 50)


if __name__ == "__main__":
    main()
