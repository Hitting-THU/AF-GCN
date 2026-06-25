"""按 `描述性统计画图计划.md` 生成 ETC/GPS 描述性统计图。

ETC 段级 μ (s) 统一换算为速度 (km/h) 后与 GPS 对比；覆盖热力图为 13 路段 × 12 个 2 小时时段。

用法（在项目根目录）:
    python analysis/plot_eda_descriptive.py
    python analysis/plot_eda_descriptive.py --skip-panel
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from eda_utils import (
    CMAP_ETC,
    CMAP_GPS,
    COLOR_ETC,
    COLOR_GPS,
    DIAG_PATH,
    MAIN_NODES,
    NUM_TIME_BINS_2H,
    OUT_DIR,
    PANEL_PATH,
    SLOTS_PER_DAY,
    TIME_BIN_2H_LABELS,
    build_segment_panel,
    read_etc_raw,
    read_gps_raw,
)

DPI = 150
SPEED_LO, SPEED_HI = 5.0, 150.0


def setup_style():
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
    fig.savefig(OUT_DIR / f"{name}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {OUT_DIR / name}.png")


def valid_speed(s: pd.Series) -> pd.Series:
    return s[(s >= SPEED_LO) & (s <= SPEED_HI)]


# ------------------------------------------------------------------ A 组
def plot_a1_coverage_heatmap(gps: pd.DataFrame, etc: pd.DataFrame):
    """路段 × 2 小时时段覆盖热力图（对齐旧版 描述性统计分析1.py）。"""
    gps_sub = gps[gps["node"].isin(MAIN_NODES)].dropna(subset=["time_bin_2h"])
    gps_h = (
        gps_sub.groupby(["node", "time_bin_2h"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=MAIN_NODES, columns=range(NUM_TIME_BINS_2H), fill_value=0)
    )

    etc_exp = etc.explode("main_nodes").rename(columns={"main_nodes": "node"})
    etc_exp = etc_exp[etc_exp["node"].isin(MAIN_NODES)].dropna(subset=["time_bin_2h"])
    etc_h = (
        etc_exp.groupby(["node", "time_bin_2h"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=MAIN_NODES, columns=range(NUM_TIME_BINS_2H), fill_value=0)
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=True)
    for ax, heat, cmap, title, cbar_label in [
        (axes[0], gps_h, CMAP_GPS, "GPS 数据覆盖热力图", "GPS 点数"),
        (axes[1], etc_h, CMAP_ETC, "ETC 数据覆盖热力图", "ETC 条数"),
    ]:
        sns.heatmap(
            heat,
            ax=ax,
            cmap=cmap,
            xticklabels=TIME_BIN_2H_LABELS,
            yticklabels=MAIN_NODES,
            cbar_kws={"label": cbar_label},
        )
        ax.set_box_aspect(1)
        ax.set_title(title)
        ax.set_xlabel("小时（起始小时，2 小时间隔）")
        ax.set_ylabel("主线路段")
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle("A1 双源时空覆盖热力图（13 路段 × 12 时段）", y=1.02)
    plt.tight_layout()
    save_fig(fig, "A1_coverage_heatmap")


def plot_a2_daily_counts(gps: pd.DataFrame, etc: pd.DataFrame):
    gps_day = gps.groupby("day").agg(
        gps_points=("speed", "size"), gps_vehicles=("CARID", "nunique")
    )
    etc_day = etc.groupby("day").size().rename("etc_trips")
    df = gps_day.join(etc_day, how="outer").sort_index()

    fig, ax1 = plt.subplots(figsize=(12, 5))
    x = np.arange(len(df))
    ax1.bar(x - 0.2, df["gps_points"], width=0.4, color=COLOR_GPS, label="GPS 点数")
    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, df["etc_trips"], width=0.4, color=COLOR_ETC, alpha=0.85, label="ETC 条数")
    ax1.set_xticks(x)
    ax1.set_xticklabels(df.index, rotation=35, ha="right")
    ax1.set_ylabel("GPS 点数", color=COLOR_GPS)
    ax2.set_ylabel("ETC 条数", color=COLOR_ETC)
    ax1.set_title("A2 各日样本量")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    save_fig(fig, "A2_daily_sample_counts")


def plot_a3_outliers(gps: pd.DataFrame, panel: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    gps_speed = valid_speed(gps["speed"].dropna())
    axes[0].hist(gps_speed, bins=50, color=COLOR_GPS, edgecolor=COLOR_GPS, alpha=0.85)
    axes[0].set_title("GPS 速度分布")
    axes[0].set_xlabel("速度 (km/h)")
    axes[0].set_ylabel("频数")

    etc_speed = valid_speed(panel.loc[panel["has_etc"], "etc_speed_kmh"].dropna())
    axes[1].hist(etc_speed, bins=50, color=COLOR_ETC, edgecolor=COLOR_ETC, alpha=0.85)
    axes[1].set_title("ETC 段级速度分布（由 μ 换算）")
    axes[1].set_xlabel("速度 (km/h)")
    axes[1].set_ylabel("频数")

    fig.suptitle(f"A3 速度分布与异常值筛查（{SPEED_LO}–{SPEED_HI} km/h）", y=1.02)
    save_fig(fig, "A3_outlier_distributions")


# ------------------------------------------------------------------ B 组
def plot_b1_diurnal(panel: pd.DataFrame):
    main = panel[panel["node"].isin(MAIN_NODES)]
    gps_slot = (
        main[main["has_gps"]]
        .groupby("slot")["gps_mean_speed"]
        .agg(["mean", "std"])
        .reindex(range(SLOTS_PER_DAY))
    )
    etc_slot = (
        main[main["has_etc"]]
        .groupby("slot")["etc_speed_kmh"]
        .agg(["mean", "std"])
        .reindex(range(SLOTS_PER_DAY))
    )

    hours = np.arange(SLOTS_PER_DAY) * 15 / 60
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(hours, gps_slot["mean"], color=COLOR_GPS, lw=2, label="GPS 平均速度")
    ax.fill_between(
        hours,
        gps_slot["mean"] - gps_slot["std"],
        gps_slot["mean"] + gps_slot["std"],
        color=COLOR_GPS,
        alpha=0.2,
    )
    ax.plot(hours, etc_slot["mean"], color=COLOR_ETC, lw=2, label="ETC 速度（μ 换算）")
    ax.fill_between(
        hours,
        etc_slot["mean"] - etc_slot["std"],
        etc_slot["mean"] + etc_slot["std"],
        color=COLOR_ETC,
        alpha=0.2,
    )
    ax.set_xlabel("时刻 (小时)")
    ax.set_ylabel("速度 (km/h)")
    ax.set_xticks(range(0, 25, 2))
    ax.set_title("B1 全网日周期速度曲线（9 天按 slot 均值 ± 1σ，仅主线）")
    ax.legend(loc="upper right")
    save_fig(fig, "B1_diurnal_cycle")


def plot_b2_weekday_weekend(panel: pd.DataFrame, gps: pd.DataFrame):
    main = panel[panel["node"].isin(MAIN_NODES)].copy()
    day_weekday = gps.groupby("day")["weekday"].first()
    main["day_type"] = main["day"].map(
        lambda d: "weekday" if int(day_weekday.get(d, 1)) <= 5 else "weekend"
    )

    gps_curve = (
        main[main["has_gps"]]
        .groupby(["day_type", "slot"])["gps_mean_speed"]
        .mean()
        .unstack(0)
    )
    etc_curve = (
        main[main["has_etc"]]
        .groupby(["day_type", "slot"])["etc_speed_kmh"]
        .mean()
        .unstack(0)
    )
    hours = np.arange(SLOTS_PER_DAY) * 15 / 60

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True)
    for ax, df, title in [
        (axes[0], gps_curve, "GPS 平均速度"),
        (axes[1], etc_curve, "ETC 速度（μ 换算）"),
    ]:
        if "weekday" in df.columns:
            ax.plot(hours, df["weekday"], color="#2166ac", lw=1.8, label="工作日")
        if "weekend" in df.columns:
            ax.plot(hours, df["weekend"], color="#b2182b", lw=1.8, label="周末")
        ax.set_title(title)
        ax.set_xlabel("时刻 (小时)")
        ax.set_ylabel("速度 (km/h)")
        ax.legend()
    fig.suptitle("B2 工作日 vs 周末速度（主线，9 天聚合）", y=1.02)
    save_fig(fig, "B2_weekday_weekend")


B3_TARGET_DAY = "week9-Monday"
# 13 个主线分 4 张图：北行两段 + 南行两段
B3_NODE_GROUPS = [
    ("1", "北行 S0–S3", ["S0", "S1", "S2", "S3"]),
    ("2", "北行 S4–S6", ["S4", "S5", "S6"]),
    ("3", "南行 S7–S9", ["S7", "S8", "S9"]),
    ("4", "南行 S10–S12", ["S10", "S11", "S12"]),
]


def _plot_b3_one_figure(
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
        ax.set_ylabel(f"{node}\n速度 (km/h)")
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("时刻 (小时)")
    fig.suptitle(
        f"B3-{group_tag} 典型日速度时序 · {group_title} ({target_day})",
        y=1.01,
    )
    plt.tight_layout()
    save_fig(fig, f"B3_{group_tag}_typical_day_timeseries")


def plot_b3_typical_day(panel: pd.DataFrame, target_day: str = B3_TARGET_DAY):
    """输出 4 张图，涵盖全部 13 个主线路段。"""
    for group_tag, group_title, nodes in B3_NODE_GROUPS:
        _plot_b3_one_figure(panel, target_day, nodes, group_tag, group_title)


# ------------------------------------------------------------------ C 组
def plot_c1_segment_boxplot(panel: pd.DataFrame):
    main = panel[panel["node"].isin(MAIN_NODES)]
    gps_data = main[main["has_gps"]].copy()
    etc_data = main[main["has_etc"]].copy()
    etc_data = etc_data[etc_data["etc_speed_kmh"].between(SPEED_LO, SPEED_HI)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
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
    axes[1].set_title("ETC 段级速度（μ 换算）")
    axes[1].set_xlabel("主线节点")
    fig.suptitle("C1 各路段速度箱线图", y=1.02)
    save_fig(fig, "C1_segment_boxplot")


def plot_c3_etc_paths(etc: pd.DataFrame):
    import ast

    etc = etc.copy()
    etc["path_str"] = etc["nodes"].apply(
        lambda x: "|".join(ast.literal_eval(x)) if isinstance(x, str) else ""
    )
    top_paths = etc["path_str"].value_counts().head(15)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    top_paths.iloc[::-1].plot.barh(ax=axes[0], color=COLOR_ETC)
    axes[0].set_title("Top-15 ETC 路径")
    axes[0].set_xlabel("通行次数")

    od = etc.groupby(["ENTRANCEID", "EXITID"]).size().unstack(fill_value=0)
    sns.heatmap(od, ax=axes[1], cmap=CMAP_ETC, cbar_kws={"label": "次数"})
    axes[1].set_title("入口 × 出口 OD 流量")
    axes[1].set_xlabel("出口站 ID")
    axes[1].set_ylabel("入口站 ID")
    fig.suptitle("C3 ETC 路径与 OD 结构", y=1.02)
    save_fig(fig, "C3_etc_paths_od")


def plot_c4_spatial_coverage(panel: pd.DataFrame, node_df: pd.DataFrame):
    n_days = panel["day"].nunique()
    total_cells = n_days * SLOTS_PER_DAY

    rows = []
    for node in node_df["node_id"]:
        sub = panel[panel["node"] == node]
        rows.append(
            {
                "node": node,
                "gps_cov": sub["has_gps"].sum() / total_cells,
                "etc_cov": sub["has_etc"].sum() / total_cells,
            }
        )
    cov = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(cov))
    ax.bar(x - 0.2, cov["gps_cov"], width=0.4, color=COLOR_GPS, label="GPS")
    ax.bar(x + 0.2, cov["etc_cov"], width=0.4, color=COLOR_ETC, label="ETC")
    ax.set_xticks(x)
    ax.set_xticklabels(cov["node"], rotation=45)
    ax.set_ylabel("有观测的 (day,slot) 占比")
    ax.set_title("C4 各节点时空覆盖度（全 28 节点）")
    ax.legend()
    save_fig(fig, "C4_spatial_coverage")


# ------------------------------------------------------------------ E 组
def plot_e1_alpha_distribution():
    diag = pd.read_csv(DIAG_PATH)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(diag["alpha"], bins=30, color=COLOR_ETC, edgecolor=COLOR_ETC, alpha=0.85)
    ax.set_xlabel("软收缩系数 α")
    ax.set_ylabel("路径–slot 估计数")
    ax.set_title(f"E1 行程拆分 α 分布 (mean={diag['alpha'].mean():.3f})")
    save_fig(fig, "E1_alpha_distribution")


def plot_e2_prior_only():
    diag = pd.read_csv(DIAG_PATH)
    by_slot = diag.groupby("slot")["used_prior_only"].mean()

    fig, ax = plt.subplots(figsize=(12, 4))
    hours = np.arange(len(by_slot)) * 15 / 60
    ax.bar(hours, by_slot.values, width=0.25, color=COLOR_ETC, alpha=0.85)
    ax.set_xlabel("时刻 (小时)")
    ax.set_ylabel("纯先验路径占比")
    ax.set_title(f"E2 按 slot 的纯先验降级占比 (总体 {diag['used_prior_only'].mean():.1%})")
    save_fig(fig, "E2_prior_only_by_slot")


def main():
    parser = argparse.ArgumentParser(description="ETC/GPS 描述性统计画图")
    parser.add_argument("--skip-panel", action="store_true", help="跳过 panel 重建，直接读 CSV")
    args = parser.parse_args()

    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Building segment panel...")
    if args.skip_panel and PANEL_PATH.exists():
        panel = pd.read_csv(PANEL_PATH)
        if "etc_speed_kmh" not in panel.columns:
            from eda_utils import mu_to_speed_kmh

            panel["etc_speed_kmh"] = panel.apply(
                lambda r: mu_to_speed_kmh(r["etc_mu"], r["length_km"])
                if pd.notna(r.get("etc_mu")) and r.get("etc_mu", 0) > 0
                else np.nan,
                axis=1,
            )
        gps = read_gps_raw()
        node_df, _, _ = __import__("eda_utils").load_node_tables()
    else:
        panel, gps, _, node_df = build_segment_panel(save=True)
        print(f"  panel saved: {PANEL_PATH} ({len(panel)} rows)")

    etc = read_etc_raw()

    print("Plotting A group...")
    # plot_a1_coverage_heatmap(gps, etc)
    # plot_a2_daily_counts(gps, etc)
    plot_a3_outliers(gps, panel)

    print("Plotting B group...")
    plot_b1_diurnal(panel)
    plot_b2_weekday_weekend(panel, gps)
    plot_b3_typical_day(panel)

    print("Plotting C group...")
    plot_c1_segment_boxplot(panel)
    # plot_c3_etc_paths(etc)
    # plot_c4_spatial_coverage(panel, node_df)

    # print("Plotting E group...")
    # plot_e1_alpha_distribution()
    # plot_e2_prior_only()

    print(f"Done. All figures in {OUT_DIR}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
