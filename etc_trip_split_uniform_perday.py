"""无脑匀速拆分 + 按天分别估计（不跨 9 天池化）。

匝道扣减: 三角剖面，峰值 v_ramp = v_main，匝道均速 = v_main/2，
单条匝道耗时 t_ramp = 2l / v_main。

与默认 `etc_trip_split.py` 的区别:
- 拆分方法: 按主线长度占比分配 x_main（跳过 EM + 软收缩）
- 聚合粒度: 按 (day, slot) 分别估计，而非 9 天合并后再广播

输出:
    data/etc_trip_split_uniform_perday.npz
    data/etc_trip_split_uniform_perday_diagnostics.csv

用法（项目根目录）:
    python etc_trip_split_uniform_perday.py
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

TIME_SLOT_MINUTES = 15
SLOTS_PER_DAY = 96
ETC_DIR = "ETCprc"
NODE_INFO_PATH = "data/node_info.csv"
RAMP_MODEL_ID = "triangular_accel_v_ramp_eq_main"
UNIFORM_SPLIT_METHOD_ID = "length_proportional_no_em"

DEFAULT_SMOOTH_RHO = 0.3
MAX_TRAVEL_TIME_SEC = 6000

OUTPUT_PATH = "data/etc_trip_split_uniform_perday.npz"
DIAGNOSTICS_PATH = "data/etc_trip_split_uniform_perday_diagnostics.csv"

WEEKDAY_NAME_TO_NUM = {
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6,
    "Sunday": 7,
}


@dataclass
class TripRecord:
    day: str
    slot: int
    path: Tuple[str, ...]
    x_main: float
    t_route: float
    entry_ramp: str
    exit_ramp: str
    entrance_id: int
    exit_id: int


@dataclass
class RouteTimeDecomposition:
    t_main: float
    t_entry_ramp: float
    t_exit_ramp: float
    v_main_kmh: float
    v_ramp_peak_kmh: float


@dataclass
class PathEstimate:
    path: Tuple[str, ...]
    n_trips: int
    alpha: float
    rank: int
    kappa: float
    trunc_rate: float
    used_prior_only: bool


def weekday_from_day_key(day_key: str) -> int:
    name = str(day_key).split("-", 1)[1]
    if name not in WEEKDAY_NAME_TO_NUM:
        raise ValueError(f"无法从 day 键解析 weekday: {day_key}")
    return WEEKDAY_NAME_TO_NUM[name]


def load_node_tables(node_info_path: str = NODE_INFO_PATH):
    node_df = pd.read_csv(node_info_path).sort_values("node_index")
    nodes = node_df["node_id"].tolist()
    node2idx = dict(zip(node_df["node_id"], node_df["node_index"]))
    node_length_km = dict(zip(node_df["node_id"], node_df["length_km"]))
    node_type = dict(zip(node_df["node_id"], node_df["node_type"]))
    return node_df, nodes, node2idx, node_length_km, node_type


def parse_day_key(filename: str) -> str:
    name = filename.replace(".csv", "")
    if name.endswith("_prc"):
        return name[:-4]
    return name


def time_str_to_seconds(t_str) -> Optional[int]:
    if pd.isna(t_str):
        return None
    parts = str(t_str).strip().split(":")
    if len(parts) != 3:
        return None
    try:
        h, m, s = map(int, parts)
    except ValueError:
        return None
    return h * 3600 + m * 60 + s


def seconds_to_slot(total_seconds: float) -> Optional[int]:
    total_minutes = (total_seconds % 86400) / 60.0
    slot = int(total_minutes // TIME_SLOT_MINUTES)
    if slot < 0 or slot >= SLOTS_PER_DAY:
        return None
    return slot


def travel_time_seconds(entrance_time, exit_time) -> float:
    total = (
        pd.to_timedelta(str(exit_time).strip())
        - pd.to_timedelta(str(entrance_time).strip())
    ).total_seconds()
    if total < 0:
        total += 86400
    return float(total)


def decompose_route_time(
    t_route: float,
    main_path: Sequence[str],
    entry_ramp: str,
    exit_ramp: str,
    node_length_km: Dict[str, float],
) -> Optional[RouteTimeDecomposition]:
    """主线匀速 + 匝道三角剖面(v_ramp_peak=v_main, 匝道均速=v_main/2) 下反解各段耗时。"""
    if t_route <= 0.0:
        return None

    l_main = sum(max(float(node_length_km.get(a, 0.0)), 0.0) for a in main_path)
    l_en = max(float(node_length_km.get(entry_ramp, 0.0)), 0.0)
    l_ex = max(float(node_length_km.get(exit_ramp, 0.0)), 0.0)
    if l_main <= 0.0:
        return None

    l_eff = l_main + 2.0 * (l_en + l_ex)
    if l_eff <= 0.0:
        return None

    v_main_km_s = l_eff / t_route
    t_entry = 2.0 * l_en / v_main_km_s if l_en > 0.0 else 0.0
    t_exit = 2.0 * l_ex / v_main_km_s if l_ex > 0.0 else 0.0
    t_main = l_main / v_main_km_s
    if t_main <= 0.0:
        return None

    v_main_kmh = v_main_km_s * 3600.0
    return RouteTimeDecomposition(
        t_main=t_main,
        t_entry_ramp=t_entry,
        t_exit_ramp=t_exit,
        v_main_kmh=v_main_kmh,
        v_ramp_peak_kmh=v_main_kmh,
    )


def split_path_nodes(
    path: Sequence[str],
    node_type: Dict[str, str],
) -> Tuple[str, Tuple[str, ...], str]:
    if not path:
        raise ValueError("空路径")
    if node_type.get(path[0]) != "ramp" or node_type.get(path[-1]) != "ramp":
        raise ValueError(f"路径首尾应为匝道: {path}")
    main = tuple(n for n in path if node_type.get(n) == "main")
    if not main:
        raise ValueError(f"路径缺少主线段: {path}")
    return path[0], main, path[-1]


def length_prior_weights(
    path: Sequence[str],
    node_length_km: Dict[str, float],
) -> np.ndarray:
    lengths = np.array(
        [max(float(node_length_km.get(a, 0.0)), 0.0) for a in path],
        dtype=np.float64,
    )
    total = lengths.sum()
    if total <= 0.0:
        return np.full(len(path), 1.0 / len(path), dtype=np.float64)
    return lengths / total


def recompute_mu(
    path_groups: Dict[Tuple[str, ...], List[float]],
    weights_by_path: Dict[Tuple[str, ...], np.ndarray],
    all_links: Sequence[str],
) -> np.ndarray:
    mu = np.zeros(len(all_links), dtype=np.float64)
    counts = np.zeros(len(all_links), dtype=np.float64)
    link_to_idx = {a: i for i, a in enumerate(all_links)}

    for path, x_list in path_groups.items():
        w = weights_by_path[path]
        for local_idx, link in enumerate(path):
            g = link_to_idx[link]
            for x in x_list:
                mu[g] += w[local_idx] * x
                counts[g] += 1.0

    for i in range(len(all_links)):
        if counts[i] > 0.0:
            mu[i] /= counts[i]
    return mu


def smooth_along_slots(values: np.ndarray, rho: float) -> np.ndarray:
    if rho <= 0.0:
        return values.copy()
    out = values.copy()
    for i in range(1, values.shape[0]):
        mask = np.isfinite(values[i]) & (values[i] > 0.0)
        prev = np.isfinite(out[i - 1]) & (out[i - 1] > 0.0)
        use = mask & prev
        out[i, use] = rho * out[i - 1, use] + (1.0 - rho) * values[i, use]
    return out


def load_etc_trips(
    etc_dir: str = ETC_DIR,
    node_info_path: str = NODE_INFO_PATH,
) -> Tuple[List[TripRecord], pd.DataFrame, List[str], Dict[str, int], Dict[str, float]]:
    _, nodes, node2idx, node_length_km, node_type = load_node_tables(node_info_path)
    records: List[TripRecord] = []
    skipped = {
        "bad_path": 0,
        "bad_time": 0,
        "extreme_duration": 0,
        "nonpositive_main": 0,
        "bad_slot": 0,
    }

    for file in sorted(os.listdir(etc_dir)):
        if not file.endswith(".csv"):
            continue
        day_key = parse_day_key(file)
        df = pd.read_csv(os.path.join(etc_dir, file))
        for _, row in df.iterrows():
            try:
                raw_path = [str(n).strip() for n in ast.literal_eval(row["nodes"])]
            except (ValueError, SyntaxError, TypeError):
                skipped["bad_path"] += 1
                continue

            raw_path = [n for n in raw_path if n in node2idx]
            if len(raw_path) < 3:
                skipped["bad_path"] += 1
                continue

            try:
                entry_ramp, main_path, exit_ramp = split_path_nodes(raw_path, node_type)
            except ValueError:
                skipped["bad_path"] += 1
                continue

            entrance_sec = time_str_to_seconds(row["ENTRANCETIME"])
            if entrance_sec is None:
                skipped["bad_time"] += 1
                continue

            t_route = travel_time_seconds(row["ENTRANCETIME"], row["EXITTIME"])
            if t_route > MAX_TRAVEL_TIME_SEC:
                skipped["extreme_duration"] += 1
                continue

            decomp = decompose_route_time(
                t_route,
                main_path,
                entry_ramp,
                exit_ramp,
                node_length_km,
            )
            if decomp is None:
                skipped["nonpositive_main"] += 1
                continue
            x_main = decomp.t_main

            mid_sec = entrance_sec + t_route / 2.0
            slot = seconds_to_slot(mid_sec)
            if slot is None:
                skipped["bad_slot"] += 1
                continue

            records.append(
                TripRecord(
                    day=day_key,
                    slot=slot,
                    path=main_path,
                    x_main=x_main,
                    t_route=t_route,
                    entry_ramp=entry_ramp,
                    exit_ramp=exit_ramp,
                    entrance_id=int(row["ENTRANCEID"]),
                    exit_id=int(row["EXITID"]),
                )
            )

    meta = pd.DataFrame([{"reason": k, "count": v} for k, v in skipped.items()])
    return records, meta, nodes, node2idx, node_length_km


def estimate_slot_uniform(
    slot_trips: Iterable[TripRecord],
    node_length_km: Dict[str, float],
) -> Tuple[Dict[str, float], List[PathEstimate], Dict[Tuple[str, ...], np.ndarray]]:
    """无脑匀速拆分: w_a = l_a / sum(l), 段级时间 = w_a * x_main, 再按 slot 平均。"""
    path_groups: Dict[Tuple[str, ...], List[float]] = {}
    for trip in slot_trips:
        path_groups.setdefault(trip.path, []).append(trip.x_main)

    if not path_groups:
        return {}, [], {}

    all_links = sorted({a for path in path_groups for a in path})
    w_prior_by_path = {
        path: length_prior_weights(path, node_length_km)
        for path in path_groups
    }
    diagnostics: List[PathEstimate] = []
    for path, x_list in path_groups.items():
        diagnostics.append(
            PathEstimate(
                path=path,
                n_trips=len(x_list),
                alpha=1.0,
                rank=0,
                kappa=1.0,
                trunc_rate=0.0,
                used_prior_only=True,
            )
        )

    mu_star = recompute_mu(path_groups, w_prior_by_path, all_links)
    mu_by_link = {
        all_links[i]: float(mu_star[i])
        for i in range(len(all_links))
        if mu_star[i] > 0.0
    }
    return mu_by_link, diagnostics, w_prior_by_path


def build_etc_segment_tensors(
    trips: Sequence[TripRecord],
    nodes: Sequence[str],
    node2idx: Dict[str, int],
    node_length_km: Dict[str, float],
    smooth_rho: float = DEFAULT_SMOOTH_RHO,
):
    """按 (day, slot) 分别做无脑匀速拆分，不跨天池化。"""
    days = sorted({t.day for t in trips})
    n_nodes = len(nodes)
    n_slots = SLOTS_PER_DAY
    n_days = len(days)
    diag_rows: List[dict] = []

    day2idx = {d: i for i, d in enumerate(days)}
    buckets: Dict[Tuple[str, int], List[TripRecord]] = {}
    for trip in trips:
        buckets.setdefault((trip.day, trip.slot), []).append(trip)

    x_etc_seg = np.zeros((n_days, n_slots, n_nodes), dtype=np.float32)
    alpha_max = np.zeros((n_days, n_slots, n_nodes), dtype=np.float32)
    seg_count = np.zeros((n_days, n_slots, n_nodes), dtype=np.float32)

    for (day, slot), bucket_trips in sorted(
        buckets.items(), key=lambda x: (days.index(x[0][0]), x[0][1])
    ):
        d_idx = day2idx[day]
        mu_by_link, diagnostics, _ = estimate_slot_uniform(bucket_trips, node_length_km)
        for link, mu_val in mu_by_link.items():
            if link in node2idx:
                n_idx = node2idx[link]
                x_etc_seg[d_idx, slot, n_idx] = mu_val
                seg_count[d_idx, slot, n_idx] = 1.0
        for est in diagnostics:
            row = {
                "day": day,
                "slot": slot,
                "path": "|".join(est.path),
                "n_trips": est.n_trips,
                "alpha": est.alpha,
                "rank": est.rank,
                "kappa": est.kappa,
                "trunc_rate": est.trunc_rate,
                "used_prior_only": est.used_prior_only,
            }
            diag_rows.append(row)

    for d_idx in range(n_days):
        for n_idx in range(n_nodes):
            series = x_etc_seg[d_idx, :, n_idx]
            if np.any(series > 0):
                x_etc_seg[d_idx, :, n_idx] = smooth_along_slots(
                    series.reshape(-1, 1), smooth_rho
                ).ravel()

    weekdays = np.array([weekday_from_day_key(day) for day in days], dtype=np.int32)
    diagnostics_df = pd.DataFrame(diag_rows)
    return x_etc_seg, alpha_max, seg_count, days, weekdays, diagnostics_df


def build_t_od_tensor(
    trips: Sequence[TripRecord],
    days: Sequence[str],
    n_stations: int = 8,
):
    day2idx = {d: i for i, d in enumerate(days)}
    n_slots = SLOTS_PER_DAY
    size = n_stations + 1

    sums = np.zeros((len(days), n_slots, size, size), dtype=np.float64)
    counts = np.zeros_like(sums)

    for trip in trips:
        d_idx = day2idx[trip.day]
        en = trip.entrance_id
        ex = trip.exit_id
        if en < 1 or ex < 1 or en >= size or ex >= size:
            continue
        sums[d_idx, trip.slot, en, ex] += trip.x_main
        counts[d_idx, trip.slot, en, ex] += 1.0

    t_od = np.zeros_like(sums)
    np.divide(sums, counts, out=t_od, where=counts > 0)
    mask_od = counts > 0
    return t_od.astype(np.float32), mask_od.astype(np.uint8), counts.astype(np.float32)


def run_uniform_perday_split(
    etc_dir: str = ETC_DIR,
    node_info_path: str = NODE_INFO_PATH,
    output_path: str = OUTPUT_PATH,
    diagnostics_path: str = DIAGNOSTICS_PATH,
    smooth_rho: float = DEFAULT_SMOOTH_RHO,
):
    trips, skip_meta, nodes, node2idx, node_length_km = load_etc_trips(
        etc_dir=etc_dir,
        node_info_path=node_info_path,
    )
    print(f"有效 ETC 流水: {len(trips)}")
    print("跨天合并 slot 池化: False")
    print(f"拆分方法: {UNIFORM_SPLIT_METHOD_ID}")
    print("跳过统计:\n", skip_meta.to_string(index=False))

    x_etc_seg, alpha_max, seg_count, days, weekdays, diagnostics_df = build_etc_segment_tensors(
        trips,
        nodes,
        node2idx,
        node_length_km,
        smooth_rho=smooth_rho,
    )
    t_od, mask_od, count_od = build_t_od_tensor(trips, days)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.savez(
        output_path,
        X_etc_seg=x_etc_seg,
        alpha_max=alpha_max,
        seg_count=seg_count,
        T_OD=t_od,
        mask_OD=mask_od,
        count_OD=count_od,
        days=np.array(days),
        weekdays=weekdays,
        nodes=np.array(nodes),
        ramp_model=np.array(RAMP_MODEL_ID),
        split_method=np.array(UNIFORM_SPLIT_METHOD_ID),
        uniform_speed_split=np.array(True),
        pool_days=np.array(False),
        smooth_rho=np.float32(smooth_rho),
    )
    diagnostics_df.to_csv(diagnostics_path, index=False)

    nonzero = int(np.sum(x_etc_seg > 0))
    print(f"Saved: {output_path}")
    print(f"Diagnostics: {diagnostics_path}")
    print(f"X_etc_seg shape: {x_etc_seg.shape}, nonzero: {nonzero}")
    print(f"T_OD shape: {t_od.shape}, valid OD cells: {int(mask_od.sum())}")
    if not diagnostics_df.empty:
        print(
            "alpha 分布:",
            diagnostics_df["alpha"].describe()[["mean", "50%", "max"]].to_dict(),
        )
        print(
            "纯先验路径占比:",
            float(diagnostics_df["used_prior_only"].mean()),
        )
    return output_path


def main():
    print("=== 无脑匀速拆分（按天分别估计，不跨天池化）===")
    print(f"拆分方法: {UNIFORM_SPLIT_METHOD_ID}")
    print(f"输出: {OUTPUT_PATH}")
    run_uniform_perday_split(
        etc_dir=ETC_DIR,
        node_info_path=NODE_INFO_PATH,
        output_path=OUTPUT_PATH,
        diagnostics_path=DIAGNOSTICS_PATH,
    )


if __name__ == "__main__":
    main()
