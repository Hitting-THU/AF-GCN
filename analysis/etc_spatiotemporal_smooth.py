"""对一轮无脑匀速拆分的 ETC 段级 μ 做时空平滑，并绘制 B3 风格对比图（三图例）。

输入: `data/etc_trip_split_uniform_perday.npz`（一轮长度占比拆分结果）
输出:
  - `data/etc_trip_split_smoothed.npz`
  - `figures/eda/B3_smooth_{1..4}_typical_day_timeseries.png`

用法（项目根目录）:
    python analysis/etc_spatiotemporal_smooth.py
    python analysis/etc_spatiotemporal_smooth.py --rho-t 0.35 --rho-s 0.25 --target-day week9-Monday
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eda_utils import (  # noqa: E402
    COLOR_ETC,
    COLOR_GPS,
    MAIN_NODES,
    OUT_DIR,
    PANEL_PATH,
    SLOTS_PER_DAY,
    load_node_tables,
    load_trip_split,
    mu_to_speed_kmh,
    trip_split_to_long,
)

SMOOTHED_NPZ_PATH = ROOT / "data" / "etc_trip_split_smoothed.npz"
SMOOTHED_PANEL_PATH = ROOT / "data" / "eda_segment_panel_smoothed.csv"

COLOR_ETC_SMOOTH = "#756bb1"

DEFAULT_RHO_T = 0.5
DEFAULT_RHO_S = 0.5

B3_TARGET_DAY = "week9-Monday"
B3_NODE_GROUPS = [
    ("1", "北行 S0–S3", ["S0", "S1", "S2", "S3"]),
    ("2", "北行 S4–S6", ["S4", "S5", "S6"]),
    ("3", "南行 S7–S9", ["S7", "S8", "S9"]),
    ("4", "南行 S10–S12", ["S10", "S11", "S12"]),
]

NORTH_CHAIN = ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]
SOUTH_CHAIN = ["S7", "S8", "S9", "S10", "S11", "S12"]
MAIN_CHAINS = [NORTH_CHAIN, SOUTH_CHAIN]

DPI = 150


def setup_style():
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    plt.rcParams["font.sans-serif"] = [
        "SimHei",
        "WenQuanYi Micro Hei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def save_fig(fig, name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {path}")


def _ewma_causal_masked(values: np.ndarray, rho: float) -> np.ndarray:
    """仅对有效 (>0) 位置做因果指数平滑，0 视为缺失。"""
    out = values.astype(np.float64, copy=True)
    for i in range(1, len(out)):
        if out[i] <= 0.0:
            continue
        if out[i - 1] > 0.0:
            out[i] = rho * out[i - 1] + (1.0 - rho) * values[i]
        else:
            out[i] = values[i]
    return out


def smooth_1d_bidirectional(values: np.ndarray, rho: float) -> np.ndarray:
    if rho <= 0.0:
        return values.copy()
    fwd = _ewma_causal_masked(values, rho)
    bwd = _ewma_causal_masked(fwd[::-1], rho)[::-1]
    return bwd


def smooth_temporal(
    mu: np.ndarray,
    rho_t: float,
    main_node_indices: list[int],
) -> np.ndarray:
    """沿 slot 维对每个主线节点做双向指数平滑。"""
    out = mu.copy()
    for d_idx in range(mu.shape[0]):
        for n_idx in main_node_indices:
            series = mu[d_idx, :, n_idx]
            if not np.any(series > 0.0):
                continue
            sm = smooth_1d_bidirectional(series, rho_t)
            mask = series > 0.0
            out[d_idx, mask, n_idx] = sm[mask]
    return out


def smooth_spatial(
    mu: np.ndarray,
    node2idx: dict[str, int],
    length_km: dict[str, float],
    chains: list[list[str]],
    rho_s: float,
) -> np.ndarray:
    """沿主线拓扑对每个 (day, slot) 在速度域做空间平滑，再换回 μ。

    不能对 μ（秒）直接做空间平滑：相邻段长度差可达 10 倍（如 S1=0.69 km vs S5=7.4 km），
    速度相近时 μ 也会差数倍，直接平滑 μ 会把短段速度严重拉偏。
    """
    if rho_s <= 0.0:
        return mu.copy()

    out = mu.copy()
    for d_idx in range(mu.shape[0]):
        for slot in range(mu.shape[1]):
            for chain in chains:
                idxs = [node2idx[n] for n in chain]
                lengths = np.array([length_km.get(n, 0.0) for n in chain], dtype=np.float64)
                mu_series = np.array([mu[d_idx, slot, i] for i in idxs], dtype=np.float64)
                valid = (mu_series > 0.0) & (lengths > 0.0)
                if not np.any(valid):
                    continue

                speed_kmh = np.zeros(len(chain), dtype=np.float64)
                speed_kmh[valid] = lengths[valid] / (mu_series[valid] / 3600.0)
                speed_sm = smooth_1d_bidirectional(speed_kmh, rho_s)

                for j, n_idx in enumerate(idxs):
                    if not valid[j]:
                        continue
                    v = max(speed_sm[j], 1e-6)
                    out[d_idx, slot, n_idx] = lengths[j] / (v / 3600.0)
    return out


def smooth_mu_spatiotemporal(
    mu: np.ndarray,
    nodes: list[str],
    length_km: dict[str, float],
    rho_t: float = DEFAULT_RHO_T,
    rho_s: float = DEFAULT_RHO_S,
) -> np.ndarray:
    """先时间（μ 域）、后空间（速度域），对主线做时空双维平滑。"""
    node2idx = {n: i for i, n in enumerate(nodes)}
    main_indices = [node2idx[n] for n in MAIN_NODES if n in node2idx]

    mu_main = mu.copy()
    mu_main = smooth_temporal(mu_main, rho_t, main_indices)
    mu_main = smooth_spatial(mu_main, node2idx, length_km, MAIN_CHAINS, rho_s)
    return mu_main.astype(np.float32)


def build_smoothed_panel(
    split: dict,
    mu_smooth: np.ndarray,
    panel_path: Path = PANEL_PATH,
) -> pd.DataFrame:
    """在已有 eda_segment_panel 上追加平滑 ETC 列。"""
    if panel_path.exists():
        panel = pd.read_csv(panel_path)
    else:
        raise FileNotFoundError(
            f"未找到 {panel_path}，请先运行: python analysis/plot_eda_descriptive.py"
        )

    nodes = [str(n) for n in split["nodes"]]
    etc_smooth_long = trip_split_to_long(
        {"days": split["days"], "X_etc_seg": mu_smooth, "seg_count": split.get("seg_count")},
        nodes,
    ).rename(columns={"etc_mu": "etc_mu_smooth", "etc_count": "etc_count_smooth"})

    panel = panel.drop(
        columns=[c for c in ("etc_mu_smooth", "etc_speed_smooth_kmh") if c in panel.columns],
        errors="ignore",
    )
    panel = panel.merge(etc_smooth_long, on=["day", "slot", "node"], how="left")
    panel["etc_speed_smooth_kmh"] = panel.apply(
        lambda r: mu_to_speed_kmh(r["etc_mu_smooth"], r["length_km"])
        if pd.notna(r.get("etc_mu_smooth")) and r.get("etc_mu_smooth", 0) > 0
        else np.nan,
        axis=1,
    )
    return panel


def _plot_b3_smooth_one_figure(
    panel: pd.DataFrame,
    target_day: str,
    nodes: list[str],
    group_tag: str,
    group_title: str,
):
    sub = panel[(panel["day"] == target_day) & panel["node"].isin(nodes)]
    hours = np.arange(SLOTS_PER_DAY) * 15 / 60
    n = len(nodes)

    fig, axes = plt.subplots(n, 1, figsize=(12, 3.0 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for ax, node in zip(axes, nodes):
        row = sub[sub["node"] == node].set_index("slot").reindex(range(SLOTS_PER_DAY))
        ax.plot(
            hours,
            row["gps_mean_speed"],
            color=COLOR_GPS,
            marker="o",
            ms=2,
            lw=1.2,
            label="GPS 速度",
        )
        ax.plot(
            hours,
            row["etc_speed_kmh"],
            color=COLOR_ETC,
            marker="s",
            ms=2,
            lw=1.2,
            label="ETC 速度",
        )
        ax.plot(
            hours,
            row["etc_speed_smooth_kmh"],
            color=COLOR_ETC_SMOOTH,
            marker="^",
            ms=2,
            lw=1.4,
            label="ETC 平滑速度",
        )
        ax.set_ylabel(f"{node}\n速度 (km/h)")
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("时刻 (小时)")
    fig.suptitle(
        f"B3-{group_tag} 典型日速度时序（含平滑 ETC）· {group_title} ({target_day})",
        y=1.01,
    )
    plt.tight_layout()
    save_fig(fig, f"B3_smooth_{group_tag}_typical_day_timeseries")


def plot_b3_with_smooth(
    panel: pd.DataFrame,
    target_day: str = B3_TARGET_DAY,
):
    """输出 4 张 B3 风格图：GPS / 一轮 ETC / 时空平滑后 ETC。"""
    for group_tag, group_title, nodes in B3_NODE_GROUPS:
        _plot_b3_smooth_one_figure(panel, target_day, nodes, group_tag, group_title)


def run_smooth_and_plot(
    rho_t: float = DEFAULT_RHO_T,
    rho_s: float = DEFAULT_RHO_S,
    target_day: str = B3_TARGET_DAY,
    save_npz: bool = True,
    save_panel: bool = True,
):
    split = load_trip_split()
    nodes = [str(n) for n in split["nodes"]]
    mu_raw = split["X_etc_seg"].astype(np.float32)
    _, length_km, _ = load_node_tables()

    print(f"输入 μ shape: {mu_raw.shape}, nonzero: {int((mu_raw > 0).sum())}")
    print(f"时空平滑参数: rho_t={rho_t}, rho_s={rho_s}")

    mu_smooth = smooth_mu_spatiotemporal(
        mu_raw, nodes, length_km, rho_t=rho_t, rho_s=rho_s
    )
    print(f"平滑后 nonzero: {int((mu_smooth > 0).sum())}")

    if save_npz:
        SMOOTHED_NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            SMOOTHED_NPZ_PATH,
            X_etc_seg=mu_smooth,
            X_etc_seg_raw=mu_raw,
            seg_count=split.get("seg_count"),
            days=split["days"],
            weekdays=split.get("weekdays"),
            nodes=split["nodes"],
            rho_t=np.float32(rho_t),
            rho_s=np.float32(rho_s),
            source=str(SMOOTHED_NPZ_PATH.parent / "etc_trip_split_uniform_perday.npz"),
        )
        print(f"saved: {SMOOTHED_NPZ_PATH}")

    panel = build_smoothed_panel(split, mu_smooth)
    if save_panel:
        SMOOTHED_PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        panel.to_csv(SMOOTHED_PANEL_PATH, index=False, encoding="utf-8-sig")
        print(f"saved: {SMOOTHED_PANEL_PATH}")

    setup_style()
    print(f"Plotting B3 with smooth ETC (target_day={target_day})...")
    plot_b3_with_smooth(panel, target_day=target_day)
    return mu_smooth, panel


def main():
    parser = argparse.ArgumentParser(description="ETC 段级 μ 时空平滑 + B3 三图例对比图")
    parser.add_argument("--rho-t", type=float, default=DEFAULT_RHO_T, help="时间维平滑强度")
    parser.add_argument("--rho-s", type=float, default=DEFAULT_RHO_S, help="空间维平滑强度")
    parser.add_argument("--target-day", type=str, default=B3_TARGET_DAY, help="B3 典型日")
    parser.add_argument("--no-save-npz", action="store_true")
    parser.add_argument("--no-save-panel", action="store_true")
    args = parser.parse_args()

    run_smooth_and_plot(
        rho_t=args.rho_t,
        rho_s=args.rho_s,
        target_day=args.target_day,
        save_npz=not args.no_save_npz,
        save_panel=not args.no_save_panel,
    )
    print(f"Done. Figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
