"""
AFGCM-MT / GFNet 结果可视化：图2散点、图3路段误差、图4时间序列、图5训练收敛+α

用法:
  python plot_afgcm_mt_results.py
  python plot_afgcm_mt_results.py --pred test_predictions_mt.npz --train-log train_afgcm_mt.log
"""

import argparse
import os
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

INPUT_LEN = 12
SLOTS_PER_DAY = 96

TNR_PATH = "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf"
NOTO_SERIF_CJK_PATH = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"


def _register_font(path):
    path = Path(path)
    if path.is_file():
        fm.fontManager.addfont(str(path))
        return fm.FontProperties(fname=str(path)).get_name()
    return None


def _find_chinese_serif():
    """宋体优先；Linux 无 SimSun 时回退到 Noto Serif CJK（衬线中文）。"""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / "fonts" / "SimSun.ttc",
        script_dir / "fonts" / "simsun.ttc",
        script_dir / "fonts" / "SimSun.ttf",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        NOTO_SERIF_CJK_PATH,
    ]
    for path in candidates:
        name = _register_font(path)
        if name:
            return name
    return None


def setup_matplotlib():
    tnr_name = _register_font(TNR_PATH) or "Times New Roman"
    cjk_name = _find_chinese_serif()
    font_stack = [tnr_name]
    if cjk_name:
        font_stack.append(cjk_name)

    mpl.rcParams.update({
        "font.family": font_stack,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def resolve_pred_path(path):
    if path and os.path.exists(path):
        return path
    for candidate in ("test_predictions_mt.npz", "test_predictions_gfnet.npz", "test_predictions.npz"):
        if os.path.exists(candidate):
            print(f"[INFO] 使用预测文件: {candidate}")
            return candidate
    raise FileNotFoundError("未找到预测 npz，请先运行 test_afgcm_mt.py 或 test_gfnet.py")


def load_node_labels(node_info_path="data/node_info.csv"):
    df = pd.read_csv(node_info_path).sort_values("node_index").reset_index(drop=True)
    labels = []
    for _, row in df.iterrows():
        if row["from_station"] == row["to_station"]:
            labels.append(f"{row['node_id']}\n{row['from_station']}")
        else:
            labels.append(f"{row['node_id']}\n{row['from_station']}→{row['to_station']}")
    return labels, df


def valid_mask(y_true, y_pred):
    return np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0) & (y_pred > 0)


def compute_global_metrics(y_true, y_pred):
    yt = y_true.reshape(-1)
    yp = y_pred.reshape(-1)
    mask = valid_mask(yt, yp)
    if mask.sum() == 0:
        return {"mae": np.nan, "rmse": np.nan, "mape": np.nan, "r2": np.nan, "n": 0}
    yt, yp = yt[mask], yp[mask]
    mae = np.mean(np.abs(yt - yp))
    rmse = np.sqrt(np.mean((yt - yp) ** 2))
    mape = np.mean(np.abs(yt - yp) / yt) * 100
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {"mae": mae, "rmse": rmse, "mape": mape, "r2": r2, "n": int(mask.sum())}


def parse_train_log(log_path):
    if not log_path or not os.path.exists(log_path):
        return None
    pattern = re.compile(
        r"Epoch\s+(\d+)\s+\|\s+Train ETC:\s+([\d.]+)\s+GPS:\s+([\d.]+)\s+Total:\s+([\d.]+)"
        r"\s+\|\s+Total:\s+([\d.]+)\s+\|\s+α:\s+([\d.]+)"
    )
    epochs, train_etc, val_total, alphas = [], [], [], []
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                epochs.append(int(m.group(1)))
                train_etc.append(float(m.group(2)))
                val_total.append(float(m.group(5)))
                alphas.append(float(m.group(6)))
    if not epochs:
        return None
    return {
        "epoch": np.array(epochs),
        "train_etc": np.array(train_etc),
        "val_total": np.array(val_total),
        "alpha": np.array(alphas),
    }


def plot_fig2_parity(y_true, y_pred, out_path, metrics):
    yt = y_true.squeeze(-1).reshape(-1)
    yp = y_pred.squeeze(-1).reshape(-1)
    mask = valid_mask(yt, yp)
    yt, yp = yt[mask], yp[mask]

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    hb = ax.hexbin(yt, yp, gridsize=45, mincnt=1, cmap="YlOrRd", linewidths=0.2, edgecolors="face")
    cb = fig.colorbar(hb, ax=ax, shrink=0.82)
    cb.set_label("样本数")

    lo = min(yt.min(), yp.min()) * 0.95
    hi = max(yt.max(), yp.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="y = x")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("真实行程时间 (s)")
    ax.set_ylabel("预测行程时间 (s)")
    ax.set_title("图2  真值–预测散点图（测试集）")
    ax.set_aspect("equal", adjustable="box")

    text = (
        f"MAE  = {metrics['mae']:.2f} s\n"
        f"RMSE = {metrics['rmse']:.2f} s\n"
        f"MAPE = {metrics['mape']:.2f} %\n"
        f"R²   = {metrics['r2']:.3f}\n"
        f"N    = {metrics['n']}"
    )
    ax.text(
        0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="0.7"),
    )
    ax.legend(loc="lower right")
    fig.savefig(out_path)
    plt.close(fig)


def per_node_mae(y_true, y_pred):
    yt = y_true[:, 0, :, 0]
    yp = y_pred[:, 0, :, 0]
    node_mae = np.full(yt.shape[1], np.nan)
    for n in range(yt.shape[1]):
        m = valid_mask(yt[:, n], yp[:, n])
        if m.any():
            node_mae[n] = np.mean(np.abs(yt[m, n] - yp[m, n]))
    return node_mae


def per_node_slot_mae(y_true, y_pred):
    yt = y_true[:, 0, :, 0]
    yp = y_pred[:, 0, :, 0]
    slot_mae = np.full_like(yt, np.nan, dtype=float)
    for w in range(yt.shape[0]):
        for n in range(yt.shape[1]):
            if valid_mask(np.array([yt[w, n]]), np.array([yp[w, n]]))[0]:
                slot_mae[w, n] = abs(yt[w, n] - yp[w, n])
    return slot_mae.T


def plot_fig3_node_errors(y_true, y_pred, node_labels, out_dir):
    node_mae = per_node_mae(y_true, y_pred)
    n_nodes = len(node_mae)

    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(n_nodes)
    colors = plt.cm.RdYlGn_r(node_mae / np.nanmax(node_mae))
    ax.bar(x, node_mae, color=colors, edgecolor="0.3", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(node_labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("MAE (s)")
    ax.set_title("图3a  各路段测试集 MAE")
    ax.axhline(np.nanmean(node_mae), color="0.3", ls="--", lw=1,
               label=f"平均 MAE = {np.nanmean(node_mae):.2f} s")
    ax.legend()
    fig.savefig(out_dir / "fig3a_node_mae_bar.png")
    plt.close(fig)

    slot_mae = per_node_slot_mae(y_true, y_pred)
    hour_mae = np.full((n_nodes, 24), np.nan)
    for h in range(24):
        win_idx = [s - INPUT_LEN for s in range(h * 4, h * 4 + 4)
                   if INPUT_LEN <= s < SLOTS_PER_DAY and 0 <= s - INPUT_LEN < slot_mae.shape[1]]
        if win_idx:
            hour_mae[:, h] = np.nanmean(slot_mae[:, win_idx], axis=1)

    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(hour_mae, aspect="auto", cmap="YlOrRd", origin="lower")
    ax.set_xticks(np.arange(24))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(24)], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(n_nodes))
    ax.set_yticklabels([lbl.split("\n")[0] for lbl in node_labels], fontsize=7)
    ax.set_xlabel("时刻（小时）")
    ax.set_ylabel("路段")
    ax.set_title("图3b  路段×时刻 MAE 热力图（测试日 week9-Monday）")
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("MAE (s)")
    fig.savefig(out_dir / "fig3b_node_hour_heatmap.png")
    plt.close(fig)


def pick_case_nodes(node_mae, node_df):
    valid = np.where(np.isfinite(node_mae))[0]
    if len(valid) == 0:
        return [0, 6, 13]
    order = valid[np.argsort(node_mae[valid])]
    best, worst = int(order[0]), int(order[-1])
    main_idx = node_df.index[node_df["node_type"] == "main"].tolist()
    main_valid = [i for i in main_idx if i in set(valid)]
    showcase = int(sorted(main_valid, key=lambda i: node_mae[i])[len(main_valid) // 2]) if main_valid else int(order[len(order) // 2])
    chosen = []
    for idx in (showcase, best, worst):
        if idx not in chosen:
            chosen.append(idx)
    return chosen[:3]


def plot_fig4_timeseries(y_true, y_pred, node_labels, node_df, out_path):
    node_mae = per_node_mae(y_true, y_pred)
    case_nodes = pick_case_nodes(node_mae, node_df)
    yt = y_true[:, 0, :, 0]
    yp = y_pred[:, 0, :, 0]
    hours = (np.arange(INPUT_LEN, INPUT_LEN + yt.shape[0]) * 15) / 60.0

    fig, axes = plt.subplots(len(case_nodes), 1, figsize=(12, 3.2 * len(case_nodes)), sharex=True)
    if len(case_nodes) == 1:
        axes = [axes]

    for ax, n in zip(axes, case_nodes):
        y_t, y_p = yt[:, n], yp[:, n]
        mask = valid_mask(y_t, y_p)
        ax.plot(hours[mask], y_t[mask], "o-", ms=3, lw=1.2, color="#2166ac", label="真实值")
        ax.plot(hours[mask], y_p[mask], "s-", ms=3, lw=1.2, color="#b2182b", label="预测值")
        ax.set_ylabel("行程时间 (s)")
        ax.set_title(f"图4  {node_labels[n].replace(chr(10), ' ')}  |  MAE = {node_mae[n]:.2f} s")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("时刻（小时，测试日 00:00 起）")
    axes[-1].xaxis.set_major_locator(mticker.MultipleLocator(2))
    fig.suptitle("典型案例：全天行程时间预测轨迹", y=1.01, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig5_convergence(history, out_path):
    if history is None:
        print("[WARN] 未找到训练日志，跳过图5")
        return
    ep = history["epoch"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax = axes[0]
    ax.plot(ep, history["train_etc"], label="Train ETC MAE", color="#2166ac", lw=1.5)
    ax.plot(ep, history["val_total"], label="Val Total Loss (ETC MAE)", color="#b2182b", lw=1.5)
    best_i = int(np.argmin(history["val_total"]))
    ax.axvline(ep[best_i], color="0.45", ls=":", lw=1)
    ax.scatter([ep[best_i]], [history["val_total"][best_i]], color="#b2182b", s=40, zorder=5)
    ax.annotate(
        f"best epoch={ep[best_i]}\nVal MAE={history['val_total'][best_i]:.2f}s",
        xy=(ep[best_i], history["val_total"][best_i]),
        xytext=(ep[best_i] + 8, history["val_total"][best_i] + 8),
        arrowprops=dict(arrowstyle="->", color="0.4"), fontsize=9,
    )
    ax.set_ylabel("Loss / MAE (s)")
    ax.set_title("图5a  训练收敛曲线")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1]
    ax.plot(ep, history["alpha"], color="#4daf4a", lw=1.5)
    ax.axhline(0.5, color="0.5", ls="--", lw=1, label="α = 0.5（GPS/ETC 均衡）")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean α（GPS 分支权重）")
    ax.set_title("图5b  融合权重 α 随训练变化")
    ax.set_ylim(0.45, 0.55)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def find_train_log(explicit_path):
    for p in (explicit_path, "train_afgcm_mt.log", "experiments/etc_weight/w_c30_p1.0_train.log"):
        if p and os.path.exists(p):
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description="AFGCM-MT/GFNet 结果可视化")
    parser.add_argument("--pred", default="test_predictions_mt.npz")
    parser.add_argument("--train-log", default=None)
    parser.add_argument("--out-dir", default="figures_afgcm_mt")
    args = parser.parse_args()

    setup_matplotlib()
    pred_path = resolve_pred_path(args.pred)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(pred_path, allow_pickle=True)
    y_true, y_pred = data["y_true"], data["y_pred"]
    print(f"预测形状: y_true={y_true.shape}, days={list(data['days'])}")

    node_labels, node_df = load_node_labels()
    metrics = compute_global_metrics(y_true, y_pred)
    print(f"测试集指标: {metrics}")

    plot_fig2_parity(y_true, y_pred, out_dir / "fig2_parity.png", metrics)
    plot_fig3_node_errors(y_true, y_pred, node_labels, out_dir)
    plot_fig4_timeseries(y_true, y_pred, node_labels, node_df, out_dir / "fig4_timeseries.png")

    log_path = find_train_log(args.train_log)
    history = parse_train_log(log_path)
    if log_path:
        print(f"训练日志: {log_path} ({len(history['epoch']) if history else 0} epochs)")
    plot_fig5_convergence(history, out_dir / "fig5_convergence_alpha.png")

    print(f"图表已保存至: {out_dir.resolve()}/")
    for name in sorted(os.listdir(out_dir)):
        print(f"  - {name}")


if __name__ == "__main__":
    main()