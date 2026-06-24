# metrics_utils.py

import numpy as np
import torch


def _valid_mask_np(y_true):
    return (~np.isnan(y_true)) & (y_true > 0)


def masked_mae_np(y_true, y_pred):
    mask = _valid_mask_np(y_true)
    if mask.sum() == 0:
        return np.nan
    return np.abs(y_pred - y_true)[mask].mean()


def masked_rmse_np(y_true, y_pred):
    mask = _valid_mask_np(y_true)
    if mask.sum() == 0:
        return np.nan
    return np.sqrt(((y_pred - y_true) ** 2)[mask].mean())


def masked_mape_np(y_true, y_pred):
    mask = _valid_mask_np(y_true)
    if mask.sum() == 0:
        return np.nan
    rel_err = np.abs(y_pred[mask] - y_true[mask]) / y_true[mask]
    return rel_err.mean() * 100.0


def compute_metrics_np(y_true, y_pred):
    mask = _valid_mask_np(y_true)
    n = int(mask.sum())
    return {
        "MAE": masked_mae_np(y_true, y_pred),
        "RMSE": masked_rmse_np(y_true, y_pred),
        "MAPE": masked_mape_np(y_true, y_pred),
        "n": n,
    }


# =========================
# PyTorch版本（给MLP用）
# =========================

def masked_mae_torch(y_pred, y_true):
    mask = (~torch.isnan(y_true)) & (y_true > 0)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=y_pred.device)
    return torch.abs(y_pred - y_true)[mask].mean()


def masked_rmse_torch(y_pred, y_true):
    mask = (~torch.isnan(y_true)) & (y_true > 0)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=y_pred.device)
    return torch.sqrt(((y_pred - y_true) ** 2)[mask].mean())


def masked_mape_torch(y_pred, y_true):
    mask = (~torch.isnan(y_true)) & (y_true > 0)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=y_pred.device)
    return torch.abs((y_pred - y_true) / y_true)[mask].mean() * 100.0
