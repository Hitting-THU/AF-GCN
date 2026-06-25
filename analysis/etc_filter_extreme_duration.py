"""剔除 ETC 总行程时间 >6000s 的极端值，对比过滤前后数据变化。"""

from __future__ import annotations

import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_utils import ETC_DIR, OUT_DIR, read_etc_raw, load_node_tables

THRESHOLD_SEC = 6000
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_nodes(x):
    if isinstance(x, list):
        return x
    try:
        return ast.literal_eval(str(x))
    except Exception:
        return []


def enrich_etc(etc: pd.DataFrame, length_km: dict[str, float]) -> pd.DataFrame:
    df = etc.copy()
    df["nodes"] = df["nodes"].apply(parse_nodes)
    df["main_nodes"] = df["nodes"].apply(
        lambda xs: [x for x in xs if isinstance(x, str) and x.startswith("S")]
    )
    df["distance_km"] = df["main_nodes"].apply(
        lambda xs: sum(length_km.get(x, 0.0) for x in xs)
    )
    df["speed_kmh"] = df["distance_km"] / (df["travel_time_sec"] / 3600.0)
    return df


def describe_series(s: pd.Series) -> dict:
    s = s.dropna()
    if s.empty:
        return {}
    return {
        "count": len(s),
        "mean": s.mean(),
        "std": s.std(),
        "min": s.min(),
        "p25": s.quantile(0.25),
        "median": s.median(),
        "p75": s.quantile(0.75),
        "p95": s.quantile(0.95),
        "p99": s.quantile(0.99),
        "max": s.max(),
    }


def format_row(name: str, before: dict, after: dict) -> str:
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        if name == "count":
            return f"{int(v):,}"
        return f"{v:,.2f}"

    return (
        f"{name:<10} {fmt(before.get(name)):>14} {fmt(after.get(name)):>14} "
        f"{fmt(after.get(name, np.nan) - before.get(name, np.nan) if name != 'count' else after.get('count', 0) - before.get('count', 0)):>14}"
    )


def compare_stats(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["travel_time_sec", "distance_km", "speed_kmh"]:
        b = describe_series(before[col])
        a = describe_series(after[col])
        for stat in b:
            rows.append(
                {
                    "metric": col,
                    "stat": stat,
                    "before": b[stat],
                    "after": a[stat],
                    "delta": a[stat] - b[stat] if stat != "count" else a[stat] - b[stat],
                }
            )
    return pd.DataFrame(rows)


def plot_comparison(before: pd.DataFrame, after: pd.DataFrame, removed: pd.DataFrame):
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    tt_before = before["travel_time_sec"].clip(upper=7200)
    tt_after = after["travel_time_sec"].clip(upper=7200)
    axes[0].hist(tt_before, bins=60, alpha=0.55, label=f"过滤前 (n={len(before):,})", color="#fc8d62")
    axes[0].hist(tt_after, bins=60, alpha=0.55, label=f"过滤后 (n={len(after):,})", color="#66c2a5")
    axes[0].axvline(THRESHOLD_SEC, color="red", ls="--", lw=1.2, label=f"阈值 {THRESHOLD_SEC}s")
    axes[0].set_xlabel("总行程时间 (s)")
    axes[0].set_ylabel("频数")
    axes[0].set_title("总行程时间分布")
    axes[0].legend(fontsize=8)

    sp_before = before["speed_kmh"].clip(0, 150)
    sp_after = after["speed_kmh"].clip(0, 150)
    axes[1].hist(sp_before, bins=60, alpha=0.55, label="过滤前", color="#fc8d62")
    axes[1].hist(sp_after, bins=60, alpha=0.55, label="过滤后", color="#66c2a5")
    axes[1].set_xlabel("全程速度 (km/h)")
    axes[1].set_ylabel("频数")
    axes[1].set_title("全程速度分布")
    axes[1].legend(fontsize=8)

    removed_n = len(removed)
    fig.suptitle(
        f"ETC 极端值剔除对比（总时长 > {THRESHOLD_SEC}s，移除 {removed_n} 条 / {100 * removed_n / len(before):.3f}%）",
        y=1.02,
    )
    fig.tight_layout()
    out_path = OUT_DIR / "etc_duration_filter_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    _, length_km, _ = load_node_tables()
    etc = enrich_etc(read_etc_raw(), length_km)

    mask_extreme = etc["travel_time_sec"] > THRESHOLD_SEC
    removed = etc[mask_extreme].copy()
    filtered = etc[~mask_extreme].copy()

    print("=" * 72)
    print(f"ETC 总行程时间极端值剔除（阈值 > {THRESHOLD_SEC}s = {THRESHOLD_SEC / 60:.0f} 分钟）")
    print("=" * 72)
    print(f"过滤前记录数: {len(etc):,}")
    print(f"剔除记录数:   {len(removed):,}  ({100 * len(removed) / len(etc):.4f}%)")
    print(f"过滤后记录数: {len(filtered):,}")
    print()

    cmp_df = compare_stats(etc, filtered)
    print("关键指标对比:")
    print(f"{'指标':<22} {'统计量':<8} {'过滤前':>14} {'过滤后':>14} {'变化':>14}")
    print("-" * 72)
    for metric in ["travel_time_sec", "distance_km", "speed_kmh"]:
        sub = cmp_df[cmp_df["metric"] == metric]
        label = {"travel_time_sec": "总时长(s)", "distance_km": "里程(km)", "speed_kmh": "速度(km/h)"}[metric]
        for _, row in sub.iterrows():
            print(
                f"{label:<22} {row['stat']:<8} {row['before']:>14.2f} {row['after']:>14.2f} {row['delta']:>+14.2f}"
            )
        print()

    if not removed.empty:
        print("被剔除的极端记录（按总时长降序）:")
        show_cols = ["day", "ENTRANCETIME", "EXITTIME", "travel_time_sec", "distance_km", "speed_kmh", "direction"]
        print(removed.sort_values("travel_time_sec", ascending=False)[show_cols].to_string(index=False))
        print()

        day_impact = removed.groupby("day").size().rename("removed_count")
        total_by_day = etc.groupby("day").size().rename("total_count")
        impact = pd.concat([total_by_day, day_impact], axis=1).fillna(0)
        impact["removed_count"] = impact["removed_count"].astype(int)
        impact["removed_pct"] = 100 * impact["removed_count"] / impact["total_count"]
        print("按日影响:")
        print(impact.to_string())
        print()

    cmp_df.to_csv(OUT_DIR / "etc_duration_filter_stats.csv", index=False, encoding="utf-8-sig")
    removed.to_csv(OUT_DIR / "etc_duration_removed_records.csv", index=False, encoding="utf-8-sig")
    fig_path = plot_comparison(etc, filtered, removed)

    print("结论:")
    mean_tt_delta = cmp_df.loc[
        (cmp_df["metric"] == "travel_time_sec") & (cmp_df["stat"] == "mean"), "delta"
    ].iloc[0]
    mean_sp_delta = cmp_df.loc[
        (cmp_df["metric"] == "speed_kmh") & (cmp_df["stat"] == "mean"), "delta"
    ].iloc[0]
    max_tt_before = cmp_df.loc[
        (cmp_df["metric"] == "travel_time_sec") & (cmp_df["stat"] == "max"), "before"
    ].iloc[0]
    max_tt_after = cmp_df.loc[
        (cmp_df["metric"] == "travel_time_sec") & (cmp_df["stat"] == "max"), "after"
    ].iloc[0]

    if len(removed) == 0:
        print("  未发现 >6000s 的极端值，数据无变化。")
    elif abs(mean_tt_delta) < 0.5 and abs(mean_sp_delta) < 0.01:
        print(f"  剔除 {len(removed)} 条（占比极低），均值/中位数几乎不变；")
        print(f"  主要变化在最大值：{max_tt_before:,.0f}s → {max_tt_after:,.0f}s。")
    else:
        print(f"  剔除 {len(removed)} 条后，总时长均值变化 {mean_tt_delta:+.2f}s，速度均值变化 {mean_sp_delta:+.2f} km/h。")

    print()
    print(f"统计表已保存: {OUT_DIR / 'etc_duration_filter_stats.csv'}")
    print(f"剔除明细已保存: {OUT_DIR / 'etc_duration_removed_records.csv'}")
    print(f"对比图已保存:   {fig_path}")


if __name__ == "__main__":
    main()
