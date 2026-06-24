"""
GFNet (Gated Fusion Network): Mask-aware GRU + 多任务(GPS辅/ETC主) + Node特征 + 门控GCN

与 train_afgcn.py 独立，不修改原有代码。
训练: python train_gfnet.py
验证: python eval_gfnet.py
测试: python test_gfnet.py
"""

import argparse
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset


# =========================
# 0. 常量
# =========================

SLOTS_PER_DAY = 96
GPS_COUNT_IDX = 5
GPS_MEAN_SPEED_IDX = 0
ETC_COUNT_IDX = 3

TIME_FEAT_DIM = 2
WEEKDAY_EMBED_DIM = 8
NODE_EMBED_DIM = 16
NODE_TYPE_EMBED_DIM = 4
NODE_DIR_EMBED_DIM = 4

TRAIN_PATH = "train.npz"
VAL_PATH = "val.npz"
TEST_PATH = "test.npz"
ADJ_PATH = "data/adj.npy"
NODE_INFO_PATH = "data/node_info.csv"
CHECKPOINT_PATH = "best_gfnet.pt"

INPUT_LEN = 12
PRED_LEN = 1
BATCH_SIZE = 64
EPOCHS = 200
EARLY_STOPPING_PATIENCE = 50
HIDDEN_DIM = 128
DROPOUT = 0.2
LR = 5e-3
LR_SCHED_FACTOR = 0.5
LR_SCHED_PATIENCE = 5
LR_SCHED_MIN_LR = 1e-6
GPS_AUX_WEIGHT = 0.0
USE_GCN = True
# ETC 样本可信度权重：w = min(1, (count/c0)^power)；None 表示不加权
ETC_WEIGHT_C0 = 30.0
ETC_WEIGHT_POWER = 1.0
ETC_WEIGHT_AGG = "mean"  # last | mean | max
ETC_WEIGHT_MIN = 0.0


WEEKDAY_NAME_TO_NUM = {
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6,
    "Sunday": 7,
}


def weekday_from_day_key(day_key):
    name = str(day_key).split("-", 1)[1]
    return WEEKDAY_NAME_TO_NUM[name]


def resolve_weekdays(days, weekdays=None):
    if weekdays is not None:
        return np.asarray(weekdays, dtype=np.int64)
    return np.array([weekday_from_day_key(day) for day in days], dtype=np.int64)


def weekday_to_embed_index(weekday):
    return int(weekday) - 1


# =========================
# 1. 节点静态特征
# =========================

def load_node_metadata(node_info_path=NODE_INFO_PATH):
    """从 node_info.csv 加载节点类型、方向、长度等静态特征。"""
    df = pd.read_csv(node_info_path).sort_values("node_index")
    num_nodes = len(df)

    type_map = {"main": 0, "ramp": 1}
    dir_map = {"northbound": 0, "southbound": 1}

    type_ids = np.array([type_map[t] for t in df["node_type"]], dtype=np.int64)
    dir_ids = np.array([dir_map[d] for d in df["direction"]], dtype=np.int64)
    lengths = df["length_km"].to_numpy(dtype=np.float32)
    max_len = float(lengths.max()) if len(lengths) else 1.0
    length_norm = lengths / max(max_len, 1e-6)

    return {
        "num_nodes": num_nodes,
        "type_ids": type_ids,
        "dir_ids": dir_ids,
        "length_norm": length_norm,
        "lengths_km": lengths,
    }


def compute_gps_travel_time_targets(X_gps, lengths_km):
    """
    用 GPS 平均速度估算行程时间（秒），作为多任务辅目标。
    X_gps: (D, T, N, F)
    return: (D, T, N, 1), valid mask 同形状
    """
    speed = X_gps[..., GPS_MEAN_SPEED_IDX]
    count = X_gps[..., GPS_COUNT_IDX]
    lengths = lengths_km.reshape(1, 1, -1)

    valid = count > 0
    safe_speed = np.where(valid, np.maximum(speed, 1e-3), 1.0)
    travel_time = lengths / safe_speed * 3600.0

    y_gps = np.zeros(speed.shape + (1,), dtype=np.float32)
    y_gps[..., 0] = np.where(valid, travel_time, 0.0)
    return y_gps, valid[..., np.newaxis]


# =========================
# 2. Dataset
# =========================

class MTTrafficWindowDataset(Dataset):
    def __init__(
        self,
        X_gps,
        X_etc,
        Y,
        Y_gps,
        Y_gps_valid,
        days,
        weekdays=None,
        input_len=INPUT_LEN,
        pred_len=PRED_LEN,
    ):
        self.samples = []
        day_weekdays = resolve_weekdays(days, weekdays)

        D, T, N, _ = Y.shape

        for d in range(D):
            weekday_idx = weekday_to_embed_index(day_weekdays[d])
            for t in range(T - input_len - pred_len + 1):
                pred_t = t + input_len
                self.samples.append(
                    (
                        X_gps[d, t:t + input_len],
                        X_etc[d, t:t + input_len],
                        Y[d, pred_t:pred_t + pred_len],
                        Y_gps[d, pred_t:pred_t + pred_len],
                        Y_gps_valid[d, pred_t:pred_t + pred_len],
                        np.arange(t, t + input_len, dtype=np.int64),
                        weekday_idx,
                    )
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x_gps, x_etc, y, y_gps, y_gps_valid, slot_ids, weekday_idx = self.samples[idx]
        return (
            torch.tensor(x_gps, dtype=torch.float32),
            torch.tensor(x_etc, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(y_gps, dtype=torch.float32),
            torch.tensor(y_gps_valid, dtype=torch.bool),
            torch.tensor(slot_ids, dtype=torch.long),
            torch.tensor(weekday_idx, dtype=torch.long),
        )


# =========================
# 3. 模型组件
# =========================

class TemporalContextEncoder(nn.Module):
    def __init__(self, weekday_embed_dim=WEEKDAY_EMBED_DIM):
        super().__init__()
        self.weekday_embed = nn.Embedding(7, weekday_embed_dim)

    def forward(self, slot_ids, weekday_idx):
        angle = 2 * math.pi * slot_ids.float() / SLOTS_PER_DAY
        time_enc = torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)

        weekday_enc = self.weekday_embed(weekday_idx)
        weekday_enc = weekday_enc.unsqueeze(1).expand(-1, slot_ids.size(1), -1)
        return torch.cat([time_enc, weekday_enc], dim=-1)


class NodeStaticEncoder(nn.Module):
    """节点 id / 类型 / 方向 embedding + 归一化长度。"""

    def __init__(self, node_meta, node_embed_dim=NODE_EMBED_DIM):
        super().__init__()
        num_nodes = node_meta["num_nodes"]

        self.node_embed = nn.Embedding(num_nodes, node_embed_dim)
        self.type_embed = nn.Embedding(2, NODE_TYPE_EMBED_DIM)
        self.dir_embed = nn.Embedding(2, NODE_DIR_EMBED_DIM)

        self.register_buffer(
            "type_ids",
            torch.tensor(node_meta["type_ids"], dtype=torch.long),
        )
        self.register_buffer(
            "dir_ids",
            torch.tensor(node_meta["dir_ids"], dtype=torch.long),
        )
        self.register_buffer(
            "length_norm",
            torch.tensor(node_meta["length_norm"], dtype=torch.float32),
        )

        self.out_dim = node_embed_dim + NODE_TYPE_EMBED_DIM + NODE_DIR_EMBED_DIM + 1

    def forward(self, batch_size, num_nodes, device):
        node_ids = torch.arange(num_nodes, device=device)
        parts = [
            self.node_embed(node_ids),
            self.type_embed(self.type_ids),
            self.dir_embed(self.dir_ids),
            self.length_norm.unsqueeze(-1),
        ]
        static = torch.cat(parts, dim=-1)
        return static.unsqueeze(0).expand(batch_size, -1, -1)


class MaskAwareGRUEncoder(nn.Module):
    """拼接 mask 通道，按节点独立 GRU 聚合 12 步历史。"""

    def __init__(self, input_dim, hidden_dim, num_layers=1, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_dim + 1,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        """
        x: (B, T, N, F)
        mask: (B, T, N, 1)
        return: (B, N, H)
        """
        bsz, steps, num_nodes, _ = x.shape
        inp = torch.cat([x, mask], dim=-1)
        inp = inp.permute(0, 2, 1, 3).reshape(bsz * num_nodes, steps, -1)
        _, hidden = self.gru(inp)
        hidden = hidden[-1].reshape(bsz, num_nodes, -1)
        return self.dropout(hidden)


class AttentionFusion(nn.Module):
    def __init__(self, hidden_dim, dropout=0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )

    def forward(self, h_gps, h_etc):
        alpha = self.mlp(torch.cat([h_gps, h_etc], dim=-1))
        h = alpha * h_gps + (1.0 - alpha) * h_etc
        return h, alpha


class GatedGCN(nn.Module):
    """H' = H + sigmoid(gate) * GCN(H)，GCN 初始影响较小。"""

    def __init__(self, hidden_dim, dropout=0.2):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, h, a_hat):
        """
        h: (B, N, D)
        a_hat: (N, N)
        """
        bsz, num_nodes, dim = h.shape
        adj = a_hat.unsqueeze(0).expand(bsz, -1, -1)
        msg = torch.bmm(adj, h)
        msg = F.relu(self.linear(msg))
        msg = self.dropout(msg)
        gate = torch.sigmoid(self.gate(h))
        return h + gate * msg


class GFNet(nn.Module):
    """
    GFNet: Mask-aware GRU + 多任务预测 + 门控 GCN
    """

    def __init__(
        self,
        gps_dim,
        etc_dim,
        node_meta,
        hidden_dim=HIDDEN_DIM,
        weekday_embed_dim=WEEKDAY_EMBED_DIM,
        use_gcn=USE_GCN,
        dropout=DROPOUT,
    ):
        super().__init__()
        self.use_gcn = use_gcn

        self.temporal_ctx = TemporalContextEncoder(weekday_embed_dim)
        ctx_dim = TIME_FEAT_DIM + weekday_embed_dim

        self.node_static = NodeStaticEncoder(node_meta)
        static_dim = self.node_static.out_dim

        gps_in = gps_dim + ctx_dim + static_dim
        etc_in = etc_dim + ctx_dim + static_dim

        self.gru_gps = MaskAwareGRUEncoder(gps_in, hidden_dim, dropout=dropout)
        self.gru_etc = MaskAwareGRUEncoder(etc_in, hidden_dim, dropout=dropout)
        self.fusion = AttentionFusion(hidden_dim, dropout=dropout)

        self.gcn = GatedGCN(hidden_dim, dropout=dropout) if use_gcn else None

        self.dropout = nn.Dropout(dropout)
        self.etc_head = nn.Linear(hidden_dim, 1)
        self.gps_head = nn.Linear(hidden_dim, 1)

    def _obs_mask(self, x, count_idx):
        return (x[..., count_idx:count_idx + 1] > 0).float()

    def _attach_context_and_static(self, x, slot_ids, weekday_idx, node_static):
        ctx = self.temporal_ctx(slot_ids, weekday_idx)
        ctx = ctx.unsqueeze(2).expand(-1, -1, x.size(2), -1)

        static = node_static.unsqueeze(1).expand(-1, x.size(1), -1, -1)
        return torch.cat([x, ctx, static], dim=-1)

    def encode(self, x_gps, x_etc, a_hat, slot_ids, weekday_idx):
        node_static = self.node_static(
            x_gps.size(0), x_gps.size(2), x_gps.device
        )

        x_gps = self._attach_context_and_static(
            x_gps, slot_ids, weekday_idx, node_static
        )
        x_etc = self._attach_context_and_static(
            x_etc, slot_ids, weekday_idx, node_static
        )

        m_gps = self._obs_mask(x_gps, GPS_COUNT_IDX)
        m_etc = self._obs_mask(x_etc, ETC_COUNT_IDX)

        h_gps = self.gru_gps(x_gps, m_gps)
        h_etc = self.gru_etc(x_etc, m_etc)
        h, alpha = self.fusion(h_gps, h_etc)

        if self.gcn is not None:
            h = self.gcn(h, a_hat)

        return h, alpha

    def forward(self, x_gps, x_etc, a_hat, slot_ids, weekday_idx):
        h, alpha = self.encode(x_gps, x_etc, a_hat, slot_ids, weekday_idx)
        h = self.dropout(h)

        y_etc = self.etc_head(h).unsqueeze(1)
        y_gps = self.gps_head(h).unsqueeze(1)
        return y_etc, y_gps, alpha


# =========================
# 4. 损失 / 图 / 工具
# =========================

def _resolve_label_mask(y_true, mask):
    if mask is None:
        mask = (~torch.isnan(y_true)) & (y_true > 0)
    else:
        mask = mask & (~torch.isnan(y_true))
    y_true = torch.where(torch.isnan(y_true), torch.zeros_like(y_true), y_true)
    return y_true, mask


def masked_mae_loss(y_pred, y_true, mask=None, sample_weight=None):
    y_true, mask = _resolve_label_mask(y_true, mask)
    abs_err = torch.abs(y_pred - y_true)
    if sample_weight is None:
        loss = abs_err * mask.float()
        return loss.sum() / (mask.float().sum() + 1e-6)

    w = sample_weight * mask.float()
    loss = abs_err * w
    return loss.sum() / (w.sum() + 1e-6)


def etc_credibility_weights(x_etc, c0, power=0.5, agg="mean", w_min=0.0):
    """
    按输入窗内 ETC count 构造 (B, 1, N, 1) 权重，不用 1/Y。
    x_etc: (B, T, N, F)，count 在 ETC_COUNT_IDX。
    """
    counts = x_etc[..., ETC_COUNT_IDX]
    if agg == "last":
        c = counts[:, -1, :]
    elif agg == "mean":
        c = counts.mean(dim=1)
    elif agg == "max":
        c = counts.max(dim=1).values
    else:
        raise ValueError(f"Unknown agg: {agg}")

    w = torch.clamp(c / float(c0), min=0.0) ** float(power)
    w = torch.clamp(w, max=1.0)
    if w_min > 0:
        w = float(w_min) + (1.0 - float(w_min)) * w
    return w.view(w.size(0), 1, w.size(1), 1)


def multitask_loss(
    y_etc_pred,
    y_etc_true,
    y_gps_pred,
    y_gps_true,
    y_gps_valid,
    gps_weight,
    x_etc=None,
    etc_weight_c0=None,
    etc_weight_power=0.5,
    etc_weight_agg="mean",
    etc_weight_min=0.0,
):
    etc_w = None
    if etc_weight_c0 is not None and etc_weight_c0 > 0 and x_etc is not None:
        etc_w = etc_credibility_weights(
            x_etc,
            etc_weight_c0,
            power=etc_weight_power,
            agg=etc_weight_agg,
            w_min=etc_weight_min,
        )
    loss_etc = masked_mae_loss(y_etc_pred, y_etc_true, sample_weight=etc_w)
    loss_gps = masked_mae_loss(y_gps_pred, y_gps_true, mask=y_gps_valid)
    total = loss_etc + gps_weight * loss_gps
    return total, loss_etc, loss_gps


def normalize_adj(a):
    a = a + np.eye(a.shape[0])
    d = np.sum(a, axis=1)
    d_inv_sqrt = np.power(d, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    d_mat = np.diag(d_inv_sqrt)
    return d_mat @ a @ d_mat


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_adj_tensor(device):
    a = np.load(ADJ_PATH)
    a_hat = normalize_adj(a)
    return torch.tensor(a_hat, dtype=torch.float32).to(device)


def make_dataloader(npz_path, node_meta, batch_size=BATCH_SIZE, shuffle=False):
    data = np.load(npz_path, allow_pickle=True)
    weekdays = data["weekdays"] if "weekdays" in data else None

    y_gps, y_gps_valid = compute_gps_travel_time_targets(
        data["X_gps"], node_meta["lengths_km"]
    )

    dataset = MTTrafficWindowDataset(
        X_gps=data["X_gps"],
        X_etc=data["X_etc"],
        Y=data["Y"],
        Y_gps=y_gps,
        Y_gps_valid=y_gps_valid,
        days=data["days"],
        weekdays=weekdays,
        input_len=INPUT_LEN,
        pred_len=PRED_LEN,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader, data


def build_model(gps_dim, etc_dim, node_meta, device, use_gcn=USE_GCN):
    return GFNet(
        gps_dim=gps_dim,
        etc_dim=etc_dim,
        node_meta=node_meta,
        hidden_dim=HIDDEN_DIM,
        use_gcn=use_gcn,
        dropout=DROPOUT,
    ).to(device)


def load_checkpoint(model, checkpoint_path=CHECKPOINT_PATH, device=None):
    if device is None:
        device = get_device()
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    return model


# =========================
# 5. 训练 / 评估
# =========================

def _move_batch(batch, device):
    x_gps, x_etc, y, y_gps, y_gps_valid, slot_ids, weekday_idx = batch
    return (
        x_gps.to(device),
        x_etc.to(device),
        y.to(device),
        y_gps.to(device),
        y_gps_valid.to(device),
        slot_ids.to(device),
        weekday_idx.to(device),
    )


def train_one_epoch(model, loader, optimizer, a_hat, device, gps_weight, etc_weight_cfg=None):
    model.train()
    total = etc_total = gps_total = 0.0
    alpha_sum = 0.0
    cfg = etc_weight_cfg or {}

    for batch in loader:
        x_gps, x_etc, y, y_gps, y_gps_valid, slot_ids, weekday_idx = _move_batch(
            batch, device
        )

        optimizer.zero_grad()
        y_etc_pred, y_gps_pred, alpha = model(
            x_gps, x_etc, a_hat, slot_ids, weekday_idx
        )
        loss, loss_etc, loss_gps = multitask_loss(
            y_etc_pred,
            y,
            y_gps_pred,
            y_gps,
            y_gps_valid,
            gps_weight,
            x_etc=x_etc,
            **cfg,
        )
        loss.backward()
        optimizer.step()

        total += loss.item()
        etc_total += loss_etc.item()
        gps_total += loss_gps.item()
        alpha_sum += alpha.mean().item()

    n = len(loader)
    return total / n, etc_total / n, gps_total / n, alpha_sum / n


def evaluate(model, loader, a_hat, device, gps_weight, etc_only=False):
    model.eval()
    total = etc_total = gps_total = 0.0
    alpha_sum = 0.0

    with torch.no_grad():
        for batch in loader:
            x_gps, x_etc, y, y_gps, y_gps_valid, slot_ids, weekday_idx = _move_batch(
                batch, device
            )
            y_etc_pred, y_gps_pred, alpha = model(
                x_gps, x_etc, a_hat, slot_ids, weekday_idx
            )
            loss, loss_etc, loss_gps = multitask_loss(
                y_etc_pred, y, y_gps_pred, y_gps, y_gps_valid, gps_weight
            )

            total += loss.item()
            etc_total += loss_etc.item()
            gps_total += loss_gps.item()
            alpha_sum += alpha.mean().item()

    n = len(loader)
    if etc_only:
        return etc_total / n, alpha_sum / n
    return total / n, etc_total / n, gps_total / n, alpha_sum / n


@torch.no_grad()
def compute_metrics(model, loader, a_hat, device):
    model.eval()
    abs_sum = sq_sum = mape_sum = 0.0
    count = 0

    for batch in loader:
        x_gps, x_etc, y, _, _, slot_ids, weekday_idx = _move_batch(batch, device)
        y_etc_pred, _, _ = model(x_gps, x_etc, a_hat, slot_ids, weekday_idx)

        mask = (~torch.isnan(y)) & (y > 0)
        if mask.sum() == 0:
            continue

        diff = (y_etc_pred - y)[mask]
        target = y[mask]
        abs_sum += diff.abs().sum().item()
        sq_sum += (diff ** 2).sum().item()
        mape_sum += (diff.abs() / target).sum().item() * 100.0
        count += mask.sum().item()

    if count == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan"), "n": 0}

    return {
        "mae": abs_sum / count,
        "rmse": (sq_sum / count) ** 0.5,
        "mape": mape_sum / count,
        "n": count,
    }


# =========================
# 6. 主程序
# =========================

def parse_args():
    parser = argparse.ArgumentParser(description="Train GFNet")
    parser.add_argument("--gps_weight", type=float, default=GPS_AUX_WEIGHT)
    parser.add_argument("--no_gcn", action="store_true", help="关闭门控 GCN")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--etc_weight_c0",
        type=float,
        default=None,
        help="ETC count 可信度尺度；0 或不传且常量为 None 则不加权",
    )
    parser.add_argument("--etc_weight_power", type=float, default=ETC_WEIGHT_POWER)
    parser.add_argument("--etc_weight_agg", type=str, default=ETC_WEIGHT_AGG)
    parser.add_argument("--etc_weight_min", type=float, default=ETC_WEIGHT_MIN)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true", help="仅打印首尾摘要")
    return parser.parse_args()


def _build_etc_weight_cfg(args):
    c0 = args.etc_weight_c0
    if c0 is None:
        c0 = ETC_WEIGHT_C0
    if c0 is None or c0 <= 0:
        return None
    return {
        "etc_weight_c0": c0,
        "etc_weight_power": args.etc_weight_power,
        "etc_weight_agg": args.etc_weight_agg,
        "etc_weight_min": args.etc_weight_min,
    }


def main():
    args = parse_args()
    use_gcn = not args.no_gcn
    etc_weight_cfg = _build_etc_weight_cfg(args)
    checkpoint_path = args.checkpoint or CHECKPOINT_PATH

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = get_device()
    node_meta = load_node_metadata()
    a_hat = load_adj_tensor(device)

    train_loader, train_data = make_dataloader(
        TRAIN_PATH, node_meta, batch_size=args.batch_size, shuffle=True
    )
    val_loader, val_data = make_dataloader(
        VAL_PATH, node_meta, batch_size=args.batch_size, shuffle=False
    )

    gps_dim = train_data["X_gps"].shape[-1]
    etc_dim = train_data["X_etc"].shape[-1]

    print("=" * 60)
    print("GFNet 训练")
    print("训练集:", TRAIN_PATH, "days =", list(train_data["days"]))
    print("验证集:", VAL_PATH, "days =", list(val_data["days"]))
    print(f"窗口样本: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}")
    print(f"GPS 辅任务权重 λ={args.gps_weight}")
    print(f"门控 GCN: {'开启' if use_gcn else '关闭'}")
    if etc_weight_cfg:
        print(
            "ETC 可信度权重:",
            f"c0={etc_weight_cfg['etc_weight_c0']}, "
            f"power={etc_weight_cfg['etc_weight_power']}, "
            f"agg={etc_weight_cfg['etc_weight_agg']}, "
            f"w_min={etc_weight_cfg['etc_weight_min']}",
            "| 选模: Val 无权重 MAE",
        )
    else:
        print("ETC 样本权重: 关闭（均匀 MAE）")
    print(f"权重保存: {checkpoint_path}")
    print("=" * 60)

    model = build_model(gps_dim, etc_dim, node_meta, device, use_gcn=use_gcn)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LR_SCHED_FACTOR,
        patience=LR_SCHED_PATIENCE,
        min_lr=LR_SCHED_MIN_LR,
    )

    best_val_etc = float("inf")
    patience_counter = 0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        train_total, train_etc, train_gps, train_alpha = train_one_epoch(
            model,
            train_loader,
            optimizer,
            a_hat,
            device,
            args.gps_weight,
            etc_weight_cfg=etc_weight_cfg,
        )
        val_total, val_etc, val_gps, val_alpha = evaluate(
            model, val_loader, a_hat, device, args.gps_weight
        )

        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_etc)
        current_lr = optimizer.param_groups[0]["lr"]
        lr_str = (
            f"LR: {prev_lr:.2e} -> {current_lr:.2e}"
            if current_lr < prev_lr
            else f"LR: {current_lr:.2e}"
        )

        if not args.quiet:
            print(
                f"Epoch {epoch:03d} | "
                f"Train ETC: {train_etc:.4f} GPS: {train_gps:.4f} Total: {train_total:.4f} | "
                f"Total: {val_total:.4f} | "
                f"α: {val_alpha:.4f} | {lr_str}"
            )

        if val_etc < best_val_etc:
            best_val_etc = val_etc
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(
                f"[INFO] Early stopping (patience={EARLY_STOPPING_PATIENCE}, "
                f"best epoch={best_epoch})"
            )
            break

    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    print("=" * 60)
    print(f"训练完成，最优验证 ETC MAE: {best_val_etc:.4f} (epoch {best_epoch})")
    print(f"权重: {checkpoint_path}")
    print("下一步: python eval_gfnet.py  /  python test_gfnet.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
