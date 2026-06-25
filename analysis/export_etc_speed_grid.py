"""导出 ETC 段级 μ 换算为速度后的时空格子 CSV 表。

格子定义:
  1) 细粒度: (day, slot, node) — 与行程拆分一致，15 分钟 × 9 天 × 13 主线
  2) 汇总格: (node, time_bin_2h) — 与覆盖热力图一致，13 路段 × 12 个 2 小时时段，
             对 9 天内同格子的 etc_speed_kmh 取平均

用法（项目根目录）:
    python analysis/export_etc_speed_grid.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eda_utils import (
    MAIN_NODES,
    NUM_TIME_BINS_2H,
    ROOT,
    SLOTS_PER_DAY,
    TIME_BIN_2H_LABELS,
    load_node_tables,
    load_trip_split,
    mu_to_speed_kmh,
    slot_to_label,
    trip_split_to_long,
)

DEFAULT_DETAIL_PATH = ROOT / "data" / "etc_speed_grid_detail.csv"
DEFAULT_SUMMARY_2H_PATH = ROOT / "data" / "etc_speed_grid_2h_mean.csv"
DEFAULT_PIVOT_2H_PATH = ROOT / "data" / "etc_speed_grid_2h_pivot.csv"


def build_detail_table(main_only: bool = True) -> pd.DataFrame:
    """(day, slot, node) 细粒度表，含 μ 与换算速度。"""
    node_df, length_km, main_nodes = load_node_tables()
    split = load_trip_split()
    nodes = [str(n) for n in split["nodes"]]
    if main_only:
        long_df = trip_split_to_long(split, nodes)
    else:
        long_df = _trip_split_all_nodes(split, nodes)

    long_df["length_km"] = long_df["node"].map(length_km)
    long_df["etc_speed_kmh"] = [
        mu_to_speed_kmh(mu, lk) for mu, lk in zip(long_df["etc_mu"], long_df["length_km"])
    ]
    long_df["slot_label"] = long_df["slot"].map(slot_to_label)
    long_df["time_bin_2h"] = (long_df["slot"] // 8).clip(0, NUM_TIME_BINS_2H - 1)
    long_df["time_bin_2h_label"] = long_df["time_bin_2h"].map(
        dict(enumerate(TIME_BIN_2H_LABELS))
    )

    node_dir = node_df.set_index("node_id")["direction"].to_dict()
    long_df["direction"] = long_df["node"].map(node_dir)

    weekdays = dict(zip([str(d) for d in split["days"]], split["weekdays"]))
    long_df["weekday"] = long_df["day"].map(weekdays)

    cols = [
        "day",
        "weekday",
        "slot",
        "slot_label",
        "time_bin_2h",
        "time_bin_2h_label",
        "node",
        "direction",
        "length_km",
        "etc_mu",
        "etc_speed_kmh",
        "etc_count",
    ]
    out = long_df[cols].sort_values(["day", "slot", "node"]).reset_index(drop=True)
    return out


def _trip_split_all_nodes(split: dict, nodes: list[str]) -> pd.DataFrame:
    days = [str(d) for d in split["days"]]
    x_seg = split["X_etc_seg"]
    seg_count = split.get("seg_count", (x_seg > 0).astype(np.float32))
    rows = []
    for d_idx, day in enumerate(days):
        for slot in range(SLOTS_PER_DAY):
            for n_idx, node in enumerate(nodes):
                mu = float(x_seg[d_idx, slot, n_idx])
                cnt = float(seg_count[d_idx, slot, n_idx])
                if mu <= 0:
                    continue
                rows.append(
                    {
                        "day": day,
                        "slot": slot,
                        "node": node,
                        "etc_mu": mu,
                        "etc_count": cnt,
                    }
                )
    return pd.DataFrame(rows)


def build_summary_2h(detail: pd.DataFrame) -> pd.DataFrame:
    """13 路段 × 12 时段：9 天平均速度及有效天数。"""
    agg = (
        detail.groupby(["node", "time_bin_2h", "time_bin_2h_label"], sort=True)["etc_speed_kmh"]
        .agg(
            mean_speed_kmh="mean",
            median_speed_kmh="median",
            std_speed_kmh="std",
            n_days="count",
        )
        .reset_index()
    )
    agg = agg.sort_values(["node", "time_bin_2h"]).reset_index(drop=True)
    return agg


def build_pivot_2h(summary: pd.DataFrame) -> pd.DataFrame:
    """宽表：行=node，列=2h 时段起始小时，值=mean_speed_kmh。"""
    pivot = summary.pivot(
        index="node",
        columns="time_bin_2h_label",
        values="mean_speed_kmh",
    )
    pivot = pivot.reindex(index=MAIN_NODES, columns=TIME_BIN_2H_LABELS)
    pivot.index.name = "node"
    return pivot


def main():
    parser = argparse.ArgumentParser(description="导出 ETC μ→速度 时空格子 CSV")
    parser.add_argument(
        "--detail-out",
        default=str(DEFAULT_DETAIL_PATH),
        help="细粒度 (day, slot, node) 输出路径",
    )
    parser.add_argument(
        "--summary-out",
        default=str(DEFAULT_SUMMARY_2H_PATH),
        help="13×12 汇总平均速度输出路径",
    )
    parser.add_argument(
        "--pivot-out",
        default=str(DEFAULT_PIVOT_2H_PATH),
        help="13×12 宽表 pivot 输出路径",
    )
    parser.add_argument(
        "--all-nodes",
        action="store_true",
        help="含匝道等全部 28 节点（默认仅主线 S0–S12）",
    )
    args = parser.parse_args()

    detail = build_detail_table(main_only=not args.all_nodes)
    summary = build_summary_2h(detail)
    pivot = build_pivot_2h(summary)

    detail_path = Path(args.detail_out)
    summary_path = Path(args.summary_out)
    pivot_path = Path(args.pivot_out)
    for p in (detail_path, summary_path, pivot_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    pivot.to_csv(pivot_path, encoding="utf-8-sig")

    print(f"细粒度格子表: {detail_path}  ({len(detail)} 行)")
    print(f"  列: day, slot, node, etc_mu, etc_speed_kmh, ...")
    print(f"2h 汇总平均表: {summary_path}  ({len(summary)} 行 = 13×12)")
    print(f"2h 宽表 pivot: {pivot_path}  ({pivot.shape[0]}×{pivot.shape[1]})")
    print(
        "速度统计 (km/h):",
        f"mean={detail['etc_speed_kmh'].mean():.2f},",
        f"median={detail['etc_speed_kmh'].median():.2f},",
        f"min={detail['etc_speed_kmh'].min():.2f},",
        f"max={detail['etc_speed_kmh'].max():.2f}",
    )


if __name__ == "__main__":
    main()
