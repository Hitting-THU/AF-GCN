"""ETC 行程拆分估计：先扣匝道时间，再对主线做 EM + 软收缩。

将 `USE_UNIFORM_SPEED_SPLIT = True` 或传入 `--uniform-speed-split` 可切换为
无脑匀速拆分（按主线长度占比分配 x_main，跳过 EM 与软收缩）。

匝道扣减模型（由 OD 总时间反解，非固定匝道速度）:
- 主线: 匀速 v_main;
- 出入口匝道: 匀加速-匀减速三角形速度剖面，峰值 v_ramp = v_main（由主线匀减速进入）;
- 匝道平均速度 = v_main / 2;
- 单条匝道长度 l 的耗时 t_ramp = 2l / v_ramp = 2l / v_main;
- T_route = (L_main + 2*l_en + 2*l_ex) / v_main → 解出 v_main 与各段时间。

对应 `详细落地方案.md` 模块 2–3 与 `行程拆分估计_样本不足降级方案.md`。
"""

from __future__ import annotations

import argparse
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
DEFAULT_POOL_DAYS = True

# 设为 True 时跳过 EM + 软收缩，每条流水按主线长度占比分配 x_main 后聚合
USE_UNIFORM_SPEED_SPLIT = True
UNIFORM_SPLIT_METHOD_ID = "length_proportional_no_em"

EM_MAX_ITER = 100
EM_TOL = 1e-6
SIGMA2_FLOOR = 1e-4

DEFAULT_N_MIN_FACTOR = 2.0
DEFAULT_KAPPA_MAX = 1e3
DEFAULT_TAU_V = 0.3
DEFAULT_SMOOTH_RHO = 0.3
MAX_TRAVEL_TIME_SEC = 6000  # 剔除 OD 总时长极端值（约 100 分钟）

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
    """由 T_route 反解的主线/匝道时间分解。"""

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
    lengths = np.array([max(float(node_length_km.get(a, 0.0)), 0.0) for a in path], dtype=np.float64)
    total = lengths.sum()
    if total <= 0.0:
        return np.full(len(path), 1.0 / len(path), dtype=np.float64)
    return lengths / total


def clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def alpha_from_sample_count(n_trips: int, n_links: int, n_min_factor: float) -> float:
    if n_links <= 1:
        return 0.0
    n_min = max(int(round(n_min_factor * (n_links - 1))), 1)
    return clip01(1.0 - n_trips / (2.0 * n_min))


def alpha_from_condition(kappa: float, kappa_max: float, *, full_coverage: bool = False) -> float:
    """全路径覆盖时关联矩阵条件数无意义, 不参与收缩。"""
    if full_coverage:
        return 0.0
    if not np.isfinite(kappa) or kappa <= 1.0:
        return 0.0
    denom = np.log10(max(kappa_max, 1.01))
    return clip01(np.log10(kappa) / denom)


def association_matrix(path: Sequence[str], n_trips: int) -> np.ndarray:
    return np.ones((n_trips, len(path)), dtype=np.float64)


def path_identifiable(D: np.ndarray, n_links: int, n_trips: int, n_min_factor: float) -> bool:
    """全路径覆盖时 rank(D)=1 仍可通过 EM 识别, 仅样本过少或结构性不可识别时早退。"""
    if n_links <= 1:
        return n_trips >= 1
    rank = int(np.linalg.matrix_rank(D))
    n_min = max(int(round(n_min_factor * (n_links - 1))), 1)
    if n_trips < 2:
        return False
    if rank >= n_links - 1:
        return True
    return n_trips >= n_min


def condition_number_full_coverage(n_trips: int, n_links: int) -> float:
    if n_links <= 1:
        return 1.0
    gram = n_trips * np.ones((n_links, n_links), dtype=np.float64)
    try:
        return float(np.linalg.cond(gram))
    except np.linalg.LinAlgError:
        return float("inf")


def run_joint_em(
    path_groups: Dict[Tuple[str, ...], List[float]],
    all_links: Sequence[str],
    link_to_idx: Dict[str, int],
    w_init: Dict[Tuple[str, ...], np.ndarray],
    em_paths: Sequence[Tuple[str, ...]],
    max_iter: int = EM_MAX_ITER,
    tol: float = EM_TOL,
) -> Tuple[Dict[Tuple[str, ...], np.ndarray], Dict[Tuple[str, ...], float]]:
    n_links = len(all_links)
    mu = np.zeros(n_links, dtype=np.float64)
    sigma2 = np.full(n_links, 1.0, dtype=np.float64)
    w_by_path = {path: w_init[path].copy() for path in em_paths}
    trunc_hits: Dict[Tuple[str, ...], int] = {path: 0 for path in em_paths}

    for _ in range(max_iter):
        mu_old = mu.copy()

        for a_idx, link in enumerate(all_links):
            num = 0.0
            den = 0.0
            sq = 0.0
            for path in em_paths:
                if link not in path:
                    continue
                local_idx = path.index(link)
                w_a = w_by_path[path][local_idx]
                for x in path_groups[path]:
                    contrib = w_a * x
                    num += contrib
                    den += 1.0
            if den <= 0.0:
                continue
            mu[a_idx] = num / den
            for path in em_paths:
                if link not in path:
                    continue
                local_idx = path.index(link)
                w_a = w_by_path[path][local_idx]
                for x in path_groups[path]:
                    sq += (w_a * x - mu[a_idx]) ** 2
            sigma2[a_idx] = max(SIGMA2_FLOOR, sq / den)

        max_w_change = 0.0
        for path in em_paths:
            x_arr = np.asarray(path_groups[path], dtype=np.float64)
            S_p = float(x_arr.sum())
            Q_p = float(np.square(x_arr).sum())
            if Q_p <= 0.0:
                continue

            global_indices = [link_to_idx[a] for a in path]
            denom_l = float(np.sum(sigma2[global_indices] / Q_p))
            if denom_l <= 0.0:
                continue
            numer_l = 1.0 - float(np.sum(mu[global_indices] * S_p / Q_p))
            lambda_p = numer_l / denom_l

            w_new = (lambda_p * sigma2[global_indices] + mu[global_indices] * S_p) / Q_p
            trunc_hits[path] += int(np.sum(w_new < 0.0))
            w_new = np.clip(w_new, 0.0, None)
            total = float(w_new.sum())
            if total <= 0.0:
                w_new = w_init[path].copy()
            else:
                w_new /= total

            max_w_change = max(max_w_change, float(np.max(np.abs(w_new - w_by_path[path]))))
            w_by_path[path] = w_new

        if max_w_change < tol and float(np.max(np.abs(mu - mu_old))) < tol:
            break

    trunc_rate = {
        path: trunc_hits[path] / max(len(path) * max_iter, 1)
        for path in em_paths
    }
    return w_by_path, trunc_rate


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


def estimate_slot(
    slot_trips: Iterable[TripRecord],
    node_length_km: Dict[str, float],
    n_min_factor: float = DEFAULT_N_MIN_FACTOR,
    kappa_max: float = DEFAULT_KAPPA_MAX,
    tau_v: float = DEFAULT_TAU_V,
    uniform_speed_split: bool = USE_UNIFORM_SPEED_SPLIT,
) -> Tuple[Dict[str, float], List[PathEstimate], Dict[Tuple[str, ...], np.ndarray]]:
    if uniform_speed_split:
        return estimate_slot_uniform(slot_trips, node_length_km)

    path_groups: Dict[Tuple[str, ...], List[float]] = {}
    for trip in slot_trips:
        path_groups.setdefault(trip.path, []).append(trip.x_main)

    if not path_groups:
        return {}, [], {}

    all_links = sorted({a for path in path_groups for a in path})
    link_to_idx = {a: i for i, a in enumerate(all_links)}

    w_prior_by_path = {
        path: length_prior_weights(path, node_length_km)
        for path in path_groups
    }
    alpha_by_path: Dict[Tuple[str, ...], float] = {}
    rank_by_path: Dict[Tuple[str, ...], int] = {}
    kappa_by_path: Dict[Tuple[str, ...], float] = {}
    em_paths: List[Tuple[str, ...]] = []

    for path, x_list in path_groups.items():
        n_trips = len(x_list)
        n_links = len(path)
        D = association_matrix(path, n_trips)
        rank = int(np.linalg.matrix_rank(D))
        rank_by_path[path] = rank

        if not path_identifiable(D, n_links, n_trips, n_min_factor):
            alpha_by_path[path] = 1.0
            kappa_by_path[path] = float("inf")
            continue

        alpha_n = alpha_from_sample_count(n_trips, n_links, n_min_factor)
        full_coverage = n_links > 1 and rank == 1
        if rank >= n_links - 1 and not full_coverage:
            gram = D.T @ D
            try:
                kappa = float(np.linalg.cond(gram))
            except np.linalg.LinAlgError:
                kappa = float("inf")
        elif full_coverage:
            kappa = 1.0
        else:
            kappa = condition_number_full_coverage(n_trips, n_links)
        kappa_by_path[path] = kappa
        alpha_by_path[path] = max(
            alpha_n,
            alpha_from_condition(kappa, kappa_max, full_coverage=full_coverage),
        )
        em_paths.append(path)

    w_em_by_path, trunc_rate_by_path = run_joint_em(
        path_groups,
        all_links,
        link_to_idx,
        w_prior_by_path,
        em_paths,
    )

    weights_by_path: Dict[Tuple[str, ...], np.ndarray] = {}
    diagnostics: List[PathEstimate] = []

    for path, x_list in path_groups.items():
        n_trips = len(x_list)
        w_prior = w_prior_by_path[path]
        alpha = alpha_by_path[path]

        if path in w_em_by_path:
            trunc_rate = trunc_rate_by_path.get(path, 0.0)
            if trunc_rate > tau_v:
                alpha = 1.0
            w_em = w_em_by_path[path]
            w_star = (1.0 - alpha) * w_em + alpha * w_prior
            total = float(w_star.sum())
            weights_by_path[path] = w_star / total if total > 0 else w_prior
        else:
            trunc_rate = 0.0
            weights_by_path[path] = w_prior

        diagnostics.append(
            PathEstimate(
                path=path,
                n_trips=n_trips,
                alpha=alpha,
                rank=rank_by_path[path],
                kappa=kappa_by_path.get(path, float("inf")),
                trunc_rate=trunc_rate,
                used_prior_only=alpha >= 1.0 - 1e-12,
            )
        )

    mu_star = recompute_mu(path_groups, weights_by_path, all_links)
    mu_by_link = {all_links[i]: float(mu_star[i]) for i in range(len(all_links)) if mu_star[i] > 0.0}
    return mu_by_link, diagnostics, weights_by_path


def build_etc_segment_tensors(
    trips: Sequence[TripRecord],
    nodes: Sequence[str],
    node2idx: Dict[str, int],
    node_length_km: Dict[str, float],
    n_min_factor: float = DEFAULT_N_MIN_FACTOR,
    kappa_max: float = DEFAULT_KAPPA_MAX,
    tau_v: float = DEFAULT_TAU_V,
    smooth_rho: float = DEFAULT_SMOOTH_RHO,
    pool_days: bool = DEFAULT_POOL_DAYS,
    uniform_speed_split: bool = USE_UNIFORM_SPEED_SPLIT,
):
    days = sorted({t.day for t in trips})
    n_nodes = len(nodes)
    n_slots = SLOTS_PER_DAY
    n_days = len(days)
    diag_rows: List[dict] = []

    def write_diagnostics(slot: int, diagnostics: List[PathEstimate], day: Optional[str] = None):
        for est in diagnostics:
            row = {
                "slot": slot,
                "path": "|".join(est.path),
                "n_trips": est.n_trips,
                "alpha": est.alpha,
                "rank": est.rank,
                "kappa": est.kappa,
                "trunc_rate": est.trunc_rate,
                "used_prior_only": est.used_prior_only,
            }
            if day is not None:
                row["day"] = day
            diag_rows.append(row)

    def apply_alpha(slot_alpha: np.ndarray, slot: int, diagnostics: List[PathEstimate]):
        for est in diagnostics:
            for link in est.path:
                if link in node2idx:
                    n_idx = node2idx[link]
                    slot_alpha[slot, n_idx] = max(slot_alpha[slot, n_idx], est.alpha)

    if pool_days:
        buckets: Dict[int, List[TripRecord]] = {}
        for trip in trips:
            buckets.setdefault(trip.slot, []).append(trip)

        slot_template = np.zeros((n_slots, n_nodes), dtype=np.float32)
        slot_alpha = np.zeros((n_slots, n_nodes), dtype=np.float32)

        for slot, bucket_trips in sorted(buckets.items()):
            mu_by_link, diagnostics, _ = estimate_slot(
                bucket_trips,
                node_length_km,
                n_min_factor=n_min_factor,
                kappa_max=kappa_max,
                tau_v=tau_v,
                uniform_speed_split=uniform_speed_split,
            )
            for link, mu_val in mu_by_link.items():
                if link in node2idx:
                    slot_template[slot, node2idx[link]] = mu_val
            write_diagnostics(slot, diagnostics)
            if not uniform_speed_split:
                apply_alpha(slot_alpha, slot, diagnostics)

        for n_idx in range(n_nodes):
            series = slot_template[:, n_idx]
            if np.any(series > 0):
                slot_template[:, n_idx] = smooth_along_slots(
                    series.reshape(-1, 1), smooth_rho
                ).ravel()

        x_etc_seg = np.repeat(slot_template[np.newaxis, :, :], n_days, axis=0)
        alpha_max = np.repeat(slot_alpha[np.newaxis, :, :], n_days, axis=0)
        seg_count = np.repeat(
            (slot_template > 0).astype(np.float32)[np.newaxis, :, :], n_days, axis=0
        )
    else:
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
            mu_by_link, diagnostics, _ = estimate_slot(
                bucket_trips,
                node_length_km,
                n_min_factor=n_min_factor,
                kappa_max=kappa_max,
                tau_v=tau_v,
                uniform_speed_split=uniform_speed_split,
            )
            for link, mu_val in mu_by_link.items():
                if link in node2idx:
                    n_idx = node2idx[link]
                    x_etc_seg[d_idx, slot, n_idx] = mu_val
                    seg_count[d_idx, slot, n_idx] = 1.0
            write_diagnostics(slot, diagnostics, day=day)
            if not uniform_speed_split:
                for est in diagnostics:
                    for link in est.path:
                        if link in node2idx:
                            n_idx = node2idx[link]
                            alpha_max[d_idx, slot, n_idx] = max(
                                alpha_max[d_idx, slot, n_idx], est.alpha
                            )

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
    """按收费站 OD 聚合主线时间 T_main(式 9 / 11), 索引为 station_id(1..n_stations)。"""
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


def run_etc_trip_split(
    etc_dir: str = ETC_DIR,
    node_info_path: str = NODE_INFO_PATH,
    output_path: str = "data/etc_trip_split.npz",
    diagnostics_path: str = "data/etc_trip_split_diagnostics.csv",
    n_min_factor: float = DEFAULT_N_MIN_FACTOR,
    kappa_max: float = DEFAULT_KAPPA_MAX,
    tau_v: float = DEFAULT_TAU_V,
    smooth_rho: float = DEFAULT_SMOOTH_RHO,
    pool_days: bool = DEFAULT_POOL_DAYS,
    uniform_speed_split: bool = USE_UNIFORM_SPEED_SPLIT,
):
    trips, skip_meta, nodes, node2idx, node_length_km = load_etc_trips(
        etc_dir=etc_dir,
        node_info_path=node_info_path,
    )
    split_method = UNIFORM_SPLIT_METHOD_ID if uniform_speed_split else "em_soft_shrink"
    print(f"有效 ETC 流水: {len(trips)}")
    print(f"跨天合并 slot 池化: {pool_days}")
    print(f"拆分方法: {split_method}")
    print("跳过统计:\n", skip_meta.to_string(index=False))

    x_etc_seg, alpha_max, seg_count, days, weekdays, diagnostics_df = build_etc_segment_tensors(
        trips,
        nodes,
        node2idx,
        node_length_km,
        n_min_factor=n_min_factor,
        kappa_max=kappa_max,
        tau_v=tau_v,
        smooth_rho=smooth_rho,
        pool_days=pool_days,
        uniform_speed_split=uniform_speed_split,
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
        split_method=np.array(split_method),
        uniform_speed_split=np.array(uniform_speed_split),
        pool_days=np.array(pool_days),
        n_min_factor=np.float32(n_min_factor),
        kappa_max=np.float32(kappa_max),
        tau_v=np.float32(tau_v),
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
    parser = argparse.ArgumentParser(description="ETC 行程拆分估计(扣匝道 + EM 软收缩)")
    parser.add_argument("--etc-dir", default=ETC_DIR)
    parser.add_argument("--node-info", default=NODE_INFO_PATH)
    parser.add_argument("--output", default="data/etc_trip_split.npz")
    parser.add_argument("--diagnostics", default="data/etc_trip_split_diagnostics.csv")
    parser.add_argument("--n-min-factor", type=float, default=DEFAULT_N_MIN_FACTOR)
    parser.add_argument("--kappa-max", type=float, default=DEFAULT_KAPPA_MAX)
    parser.add_argument("--tau-v", type=float, default=DEFAULT_TAU_V)
    parser.add_argument("--smooth-rho", type=float, default=DEFAULT_SMOOTH_RHO)
    parser.add_argument(
        "--no-pool-days",
        action="store_true",
        help="不跨天合并; 按 (day, slot, path) 分别估计(旧行为)",
    )
    parser.add_argument(
        "--uniform-speed-split",
        action="store_true",
        help="无脑匀速拆分: 按主线长度占比分配 x_main, 跳过 EM+软收缩",
    )
    args = parser.parse_args()
    uniform_speed_split = args.uniform_speed_split or USE_UNIFORM_SPEED_SPLIT
    run_etc_trip_split(
        etc_dir=args.etc_dir,
        node_info_path=args.node_info,
        output_path=args.output,
        diagnostics_path=args.diagnostics,
        n_min_factor=args.n_min_factor,
        kappa_max=args.kappa_max,
        tau_v=args.tau_v,
        smooth_rho=args.smooth_rho,
        pool_days=not args.no_pool_days,
        uniform_speed_split=uniform_speed_split,
    )


if __name__ == "__main__":
    main()
