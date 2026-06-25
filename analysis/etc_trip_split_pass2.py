"""二轮 ETC 行程拆分：以时空平滑后的段级 μ 为权重，重新分配各 OD 主线时间。

流程:
  1. 读取一轮无脑拆分结果 → 时空平滑得 μ̂（`etc_trip_split_smoothed.npz`）
  2. 对每条流水: w_{p,a} ∝ μ̂_{day,slot,a}（路径内归一化，缺失段退回长度先验）
  3. 段级时间 t_a = w_{p,a} · x_main，再按 (day, slot, seg) 聚合

输出:
  - `data/etc_trip_split_pass2.npz`
  - `data/eda_segment_panel_pass2.csv`
  - `figures/eda/B3_pass2_{1..4}_typical_day_timeseries.png`（4 图例）

用法（项目根目录）:
    python analysis/etc_trip_split_pass2.py
    python analysis/etc_trip_split_pass2.py --target-day week9-Monday
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eda_utils import (  # noqa: E402
    COLOR_ETC,
    COLOR_GPS,
    MAIN_NODES,
    OUT_DIR,
    SLOTS_PER_DAY,
    load_node_tables,
    load_trip_split,
    mu_to_speed_kmh,
    trip_split_to_long,
)
from etc_spatiotemporal_smooth import (  # noqa: E402
    B3_NODE_GROUPS,
    B3_TARGET_DAY,
    COLOR_ETC_SMOOTH,
    SMOOTHED_NPZ_PATH,
    SMOOTHED_PANEL_PATH,
    build_smoothed_panel,
    save_fig,
    setup_style,
    smooth_mu_spatiotemporal,
)
from etc_trip_split_uniform_perday import (  # noqa: E402
    TripRecord,
    length_prior_weights,
    load_etc_trips,
    recompute_mu,
)

PASS2_NPZ_PATH = ROOT / "data" / "etc_trip_split_pass2.npz"
PASS2_PANEL_PATH = ROOT / "data" / "eda_segment_panel_pass2.csv"
SPLIT_METHOD_ID = "smooth_mu_weighted_pass2"

COLOR_ETC_PASS2 = "#e6550d"

SPEED_LO, SPEED_HI = 5.0, 150.0


def mu_prior_weights(
    path: Sequence[str],
    mu_prior: Dict[str, float],
    node_length_km: Dict[str, float],
) -> np.ndarray:
    """二轮权重: w_a ∝ μ̂_a；该 slot 无平滑 μ 的段退回长度 l_a。"""
    lengths = np.array(
        [max(float(node_length_km.get(a, 0.0)), 0.0) for a in path],
        dtype=np.float64,
    )
    weights = np.array(
        [
            float(mu_prior[a]) if mu_prior.get(a, 0.0) > 0.0 else lengths[i]
            for i, a in enumerate(path)
        ],
        dtype=np.float64,
    )
    total = weights.sum()
    if total <= 0.0:
        return length_prior_weights(path, node_length_km)
    return weights / total


def estimate_slot_pass2(
    slot_trips: Iterable[TripRecord],
    mu_prior: Dict[str, float],
    node_length_km: Dict[str, float],
) -> Dict[str, float]:
    """以平滑 μ̂ 为占比权重做二轮拆分，返回各 link 的聚合 μ。"""
    path_groups: Dict[Tuple[str, ...], List[float]] = {}
    for trip in slot_trips:
        path_groups.setdefault(trip.path, []).append(trip.x_main)

    if not path_groups:
        return {}

    all_links = sorted({a for path in path_groups for a in path})
    weights_by_path = {
        path: mu_prior_weights(path, mu_prior, node_length_km)
        for path in path_groups
    }
    mu_star = recompute_mu(path_groups, weights_by_path, all_links)
    return {
        all_links[i]: float(mu_star[i])
        for i in range(len(all_links))
        if mu_star[i] > 0.0
    }


def build_pass2_tensor(
    trips: Sequence[TripRecord],
    mu_smooth: np.ndarray,
    days: Sequence[str],
    nodes: Sequence[str],
    node2idx: Dict[str, int],
    node_length_km: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """按 (day, slot) 用平滑 μ̂ 权重做二轮拆分。"""
    n_days = len(days)
    n_nodes = len(nodes)
    n_slots = SLOTS_PER_DAY

    day2idx = {d: i for i, d in enumerate(days)}
    buckets: Dict[Tuple[str, int], List[TripRecord]] = {}
    for trip in trips:
        buckets.setdefault((trip.day, trip.slot), []).append(trip)

    x_pass2 = np.zeros((n_days, n_slots, n_nodes), dtype=np.float32)
    seg_count = np.zeros((n_days, n_slots, n_nodes), dtype=np.float32)

    for (day, slot), bucket_trips in buckets.items():
        d_idx = day2idx[day]
        mu_prior = {
            nodes[n_idx]: float(mu_smooth[d_idx, slot, n_idx])
            for n_idx in range(n_nodes)
            if mu_smooth[d_idx, slot, n_idx] > 0.0
        }
        mu_by_link = estimate_slot_pass2(bucket_trips, mu_prior, node_length_km)
        for link, mu_val in mu_by_link.items():
            if link in node2idx:
                n_idx = node2idx[link]
                x_pass2[d_idx, slot, n_idx] = mu_val
                seg_count[d_idx, slot, n_idx] = 1.0

    return x_pass2, seg_count


def load_or_build_mu_smooth() -> Tuple[dict, np.ndarray]:
    """读取平滑 npz；不存在则现场平滑并保存。"""
    split = load_trip_split()
    if SMOOTHED_NPZ_PATH.exists():
        smooth_data = np.load(SMOOTHED_NPZ_PATH, allow_pickle=True)
        mu_smooth = smooth_data["X_etc_seg"].astype(np.float32)
        print(f"loaded smoothed μ: {SMOOTHED_NPZ_PATH}")
        return split, mu_smooth

    print(f"{SMOOTHED_NPZ_PATH} 不存在，先执行时空平滑...")
    _, length_km, _ = load_node_tables()
    nodes = [str(n) for n in split["nodes"]]
    mu_raw = split["X_etc_seg"].astype(np.float32)
    mu_smooth = smooth_mu_spatiotemporal(mu_raw, nodes, length_km)
    SMOOTHED_NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SMOOTHED_NPZ_PATH,
        X_etc_seg=mu_smooth,
        X_etc_seg_raw=mu_raw,
        seg_count=split.get("seg_count"),
        days=split["days"],
        weekdays=split.get("weekdays"),
        nodes=split["nodes"],
    )
    return split, mu_smooth


def build_pass2_panel(
    split: dict,
    mu_pass2: np.ndarray,
    seg_count: np.ndarray,
) -> pd.DataFrame:
    """在三图例 panel 基础上追加二轮拆分列。"""
    if SMOOTHED_PANEL_PATH.exists():
        panel = pd.read_csv(SMOOTHED_PANEL_PATH)
    elif SMOOTHED_NPZ_PATH.exists():
        panel = build_smoothed_panel(
            split, np.load(SMOOTHED_NPZ_PATH, allow_pickle=True)["X_etc_seg"]
        )
    else:
        raise FileNotFoundError(
            f"未找到平滑结果，请先运行: python analysis/etc_spatiotemporal_smooth.py"
        )

    nodes = [str(n) for n in split["nodes"]]
    pass2_long = trip_split_to_long(
        {"days": split["days"], "X_etc_seg": mu_pass2, "seg_count": seg_count},
        nodes,
    ).rename(columns={"etc_mu": "etc_mu_pass2", "etc_count": "etc_count_pass2"})

    panel = panel.drop(
        columns=[c for c in ("etc_mu_pass2", "etc_speed_pass2_kmh") if c in panel.columns],
        errors="ignore",
    )
    panel = panel.merge(pass2_long, on=["day", "slot", "node"], how="left")
    panel["etc_speed_pass2_kmh"] = panel.apply(
        lambda r: mu_to_speed_kmh(r["etc_mu_pass2"], r["length_km"])
        if pd.notna(r.get("etc_mu_pass2")) and r.get("etc_mu_pass2", 0) > 0
        else np.nan,
        axis=1,
    )
    return panel


def _plot_b3_pass2_one_figure(
    panel: pd.DataFrame,
    target_day: str,
    nodes: list[str],
    group_tag: str,
    group_title: str,
):
    sub = panel[(panel["day"] == target_day) & panel["node"].isin(nodes)]
    hours = np.arange(SLOTS_PER_DAY) * 15 / 60
    n = len(nodes)

    fig, axes = plt.subplots(n, 1, figsize=(12, 3.2 * n), sharex=True)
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
        smooth_col = (
            "etc_speed_smooth_kmh"
            if "etc_speed_smooth_kmh" in row.columns
            else None
        )
        if smooth_col is not None:
            ax.plot(
                hours,
                row[smooth_col],
                color=COLOR_ETC_SMOOTH,
                marker="^",
                ms=2,
                lw=1.4,
                label="ETC 平滑速度",
            )
        ax.plot(
            hours,
            row["etc_speed_pass2_kmh"],
            color=COLOR_ETC_PASS2,
            marker="D",
            ms=2,
            lw=1.5,
            label="ETC 二轮拆分速度",
        )
        ax.set_ylabel(f"{node}\n速度 (km/h)")
        ax.legend(loc="upper right", fontsize=7)

    axes[-1].set_xlabel("时刻 (小时)")
    fig.suptitle(
        f"B3-{group_tag} 典型日速度时序（含二轮 ETC）· {group_title} ({target_day})",
        y=1.01,
    )
    plt.tight_layout()
    save_fig(fig, f"B3_pass2_{group_tag}_typical_day_timeseries")


def plot_b3_with_pass2(
    panel: pd.DataFrame,
    target_day: str = B3_TARGET_DAY,
):
    """输出 4 张 B3 风格图：GPS / 一轮 / 平滑 / 二轮拆分。"""
    for group_tag, group_title, nodes in B3_NODE_GROUPS:
        _plot_b3_pass2_one_figure(panel, target_day, nodes, group_tag, group_title)


def plot_c1_with_pass2(panel: pd.DataFrame):
    """C1 风格三子图箱线图：GPS / 一轮 ETC / 二轮 ETC 段级速度分布。"""
    main = panel[panel["node"].isin(MAIN_NODES)]
    gps_data = main[main["has_gps"]].copy()
    etc_data = main[main["has_etc"]].copy()
    etc_data = etc_data[etc_data["etc_speed_kmh"].between(SPEED_LO, SPEED_HI)]

    pass2_data = main[main["etc_mu_pass2"].fillna(0) > 0].copy()
    pass2_data = pass2_data[pass2_data["etc_speed_pass2_kmh"].between(SPEED_LO, SPEED_HI)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    sns.boxplot(
        data=gps_data,
        x="node",
        y="gps_mean_speed",
        order=MAIN_NODES,
        color=COLOR_GPS,
        ax=axes[0],
        fliersize=2,
    )
    axes[0].set_title("GPS 段级平均速度")
    axes[0].set_xlabel("主线节点")
    axes[0].set_ylabel("速度 (km/h)")

    sns.boxplot(
        data=etc_data,
        x="node",
        y="etc_speed_kmh",
        order=MAIN_NODES,
        color=COLOR_ETC,
        ax=axes[1],
        fliersize=2,
    )
    axes[1].set_title("ETC 段级速度（一轮 μ 换算）")
    axes[1].set_xlabel("主线节点")

    sns.boxplot(
        data=pass2_data,
        x="node",
        y="etc_speed_pass2_kmh",
        order=MAIN_NODES,
        color=COLOR_ETC_PASS2,
        ax=axes[2],
        fliersize=2,
    )
    axes[2].set_title("ETC 段级速度（二轮拆分 μ 换算）")
    axes[2].set_xlabel("主线节点")

    fig.suptitle("C1 各路段速度箱线图（含二轮 ETC）", y=1.02)
    plt.tight_layout()
    save_fig(fig, "C1_pass2_segment_boxplot")


def run_pass2_split_and_plot(
    target_day: str = B3_TARGET_DAY,
    save_npz: bool = True,
    save_panel: bool = True,
    etc_dir: str = "ETCprc",
    node_info_path: str = "data/node_info.csv",
):
    split, mu_smooth = load_or_build_mu_smooth()
    days = [str(d) for d in split["days"]]
    nodes = [str(n) for n in split["nodes"]]

    trips, skip_meta, trip_nodes, node2idx, node_length_km = load_etc_trips(
        etc_dir=etc_dir,
        node_info_path=node_info_path,
    )
    print(f"有效 ETC 流水: {len(trips)}")
    print(f"二轮拆分方法: {SPLIT_METHOD_ID}")
    print("跳过统计:\n", skip_meta.to_string(index=False))

    mu_pass2, seg_count = build_pass2_tensor(
        trips,
        mu_smooth,
        days,
        trip_nodes,
        node2idx,
        node_length_km,
    )
    print(f"二轮 μ shape: {mu_pass2.shape}, nonzero: {int((mu_pass2 > 0).sum())}")

    if save_npz:
        PASS2_NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            PASS2_NPZ_PATH,
            X_etc_seg=mu_pass2,
            X_etc_seg_pass1=split["X_etc_seg"],
            X_etc_seg_smooth=mu_smooth,
            seg_count=seg_count,
            days=split["days"],
            weekdays=split.get("weekdays"),
            nodes=split["nodes"],
            split_method=np.array(SPLIT_METHOD_ID),
            smooth_source=str(SMOOTHED_NPZ_PATH),
        )
        print(f"saved: {PASS2_NPZ_PATH}")

    panel = build_pass2_panel(split, mu_pass2, seg_count)
    if save_panel:
        PASS2_PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        panel.to_csv(PASS2_PANEL_PATH, index=False, encoding="utf-8-sig")
        print(f"saved: {PASS2_PANEL_PATH}")

    setup_style()
    print(f"Plotting B3 with pass2 ETC (target_day={target_day})...")
    plot_b3_with_pass2(panel, target_day=target_day)
    print("Plotting C1 with pass2 ETC...")
    plot_c1_with_pass2(panel)
    return mu_pass2, panel


def main():
    parser = argparse.ArgumentParser(description="平滑 μ 加权二轮 ETC 拆分 + B3/C1 对比图")
    parser.add_argument("--target-day", type=str, default=B3_TARGET_DAY)
    parser.add_argument("--no-save-npz", action="store_true")
    parser.add_argument("--no-save-panel", action="store_true")
    parser.add_argument(
        "--only-plot-c1",
        action="store_true",
        help="跳过拆分，仅从已有 pass2 panel 绘制 C1 三子图",
    )
    parser.add_argument("--etc-dir", type=str, default="ETCprc")
    parser.add_argument("--node-info", type=str, default="data/node_info.csv")
    args = parser.parse_args()

    if args.only_plot_c1:
        if not PASS2_PANEL_PATH.exists():
            raise FileNotFoundError(
                f"未找到 {PASS2_PANEL_PATH}，请先运行: python analysis/etc_trip_split_pass2.py"
            )
        setup_style()
        panel = pd.read_csv(PASS2_PANEL_PATH)
        plot_c1_with_pass2(panel)
        print(f"Done. Figure in {OUT_DIR}")
        return

    run_pass2_split_and_plot(
        target_day=args.target_day,
        save_npz=not args.no_save_npz,
        save_panel=not args.no_save_panel,
        etc_dir=args.etc_dir,
        node_info_path=args.node_info,
    )
    print(f"Done. Figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
