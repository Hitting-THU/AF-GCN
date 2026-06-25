"""
从 GPSprc_pts 点数据构建 GPS 段级（leg）表：
  相邻有效点 → 段速度 + 路网推断 nodes 路径（与 ETC 同构 list 字符串）

输出 GPSprc_legs/；下游 build_gps_legs_single_node.py 再筛单 node 写入 GPSprc/。
"""

import argparse
import ast
import os
import re
from collections import deque

import numpy as np
import pandas as pd

GPS_DIR = "GPSprc_pts"
OUTPUT_DIR = "GPSprc_legs"
NODE_INFO_PATH = "data/node_info.csv"
EDGE_INFO_PATH = "data/edge_info.csv"

DAY_KEY_PATTERN = re.compile(
    r"^(week\d+-(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))"
)

STRONG_EDGE_TYPES = {"main_continuity", "ramp_main", "main_ramp"}

MIN_DT_SEC = 3.0
MAX_DT_SEC = 120.0
MAX_DIST_M = 2500.0
MIN_SPEED_KMH = 5.0
MAX_SPEED_KMH = 150.0
PATH_DIST_RATIO_LO = 0.15
PATH_DIST_RATIO_HI = 1.8


def parse_day_key(filename):
    name = filename.replace(".csv", "")
    match = DAY_KEY_PATTERN.match(name)
    if match:
        return match.group(1)
    return name


def time_str_to_seconds(t_str):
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


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p = np.pi / 180.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def load_road_graph():
    node_df = pd.read_csv(NODE_INFO_PATH).sort_values("node_index")
    valid_nodes = set(node_df["node_id"])
    node_length_km = dict(zip(node_df["node_id"], node_df["length_km"]))
    node_direction = dict(zip(node_df["node_id"], node_df["direction"]))

    edge_df = pd.read_csv(EDGE_INFO_PATH)
    edge_df = edge_df[edge_df["edge_type"].isin(STRONG_EDGE_TYPES)]

    adj = {n: [] for n in valid_nodes}
    for row in edge_df.itertuples(index=False):
        if row.from_node in adj:
            adj[row.from_node].append(row.to_node)

    return valid_nodes, node_length_km, node_direction, adj


def shortest_path(start, end, adj):
    if start == end:
        return [start]
    if start not in adj or end not in adj:
        return None

    queue = deque([(start, [start])])
    visited = {start}
    while queue:
        node, path = queue.popleft()
        for nxt in adj[node]:
            if nxt in visited:
                continue
            new_path = path + [nxt]
            if nxt == end:
                return new_path
            visited.add(nxt)
            queue.append((nxt, new_path))
    return None


def path_length_km(path, node_length_km):
    return sum(node_length_km.get(n, 0.0) for n in path)


def direction_matches_path(direction, path, node_direction):
    if direction not in (2, 4) or not path:
        return True
    expected = "southbound" if direction == 2 else "northbound"
    mismatches = sum(1 for n in path if node_direction.get(n) != expected)
    return mismatches <= max(1, len(path) // 2)


def infer_nodes_path(node_start, node_end, dist_m, direction, adj, node_length_km, node_direction):
    if node_start not in adj or node_end not in adj:
        return None, 0.0, "unknown_node"

    if node_start == node_end:
        return [node_start], 1.0, "valid"

    path = shortest_path(node_start, node_end, adj)
    if path is None:
        return None, 0.0, "bad_path"

    if not direction_matches_path(direction, path, node_direction):
        return None, 0.0, "direction_mismatch"

    path_len_m = path_length_km(path, node_length_km) * 1000.0
    if path_len_m <= 0:
        return path, 0.7, "valid"

    if len(path) == 2:
        return path, 0.95, "valid"

    ratio = dist_m / path_len_m
    confidence = 0.9
    if ratio < PATH_DIST_RATIO_LO or ratio > PATH_DIST_RATIO_HI:
        return path, 0.5, "path_dist_mismatch"

    return path, confidence, "valid"


def normalize_gps_columns(df):
    cols = {c: str(c).strip() for c in df.columns}
    df = df.rename(columns=cols)
    if "CARID" not in df.columns:
        for c in df.columns:
            if c != "CARID" and c.lower() in {"", "unnamed: 0", "nan"}:
                df = df.rename(columns={c: "CARID"})
                break
    return df


def read_gps_file(path):
    df = pd.read_csv(path)
    df = normalize_gps_columns(df)
    required = {
        "CARID", "SIGNALTIME", "LONGITUDE", "LATITUDE", "SPEED",
        "DIRECTION", "node_id",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} 缺少列: {sorted(missing)}")
    return df


def assess_leg_metrics(row_prev, row_curr):
    dt_sec = float(row_curr["t_sec"] - row_prev["t_sec"])
    dist_m = haversine_m(
        row_prev["LATITUDE"], row_prev["LONGITUDE"],
        row_curr["LATITUDE"], row_curr["LONGITUDE"],
    )
    speed_kmh = (dist_m / dt_sec) * 3.6 if dt_sec > 0 else np.nan
    return dt_sec, dist_m, speed_kmh


def quality_from_metrics(dt_sec, dist_m, speed_kmh):
    if dt_sec <= 0:
        return "zero_dt"
    if dt_sec < MIN_DT_SEC:
        return "short_dt"
    if dt_sec > MAX_DT_SEC:
        return "long_dt"
    if dist_m <= 0 or dist_m > MAX_DIST_M:
        return "bad_dist"
    if np.isnan(speed_kmh) or speed_kmh < MIN_SPEED_KMH or speed_kmh > MAX_SPEED_KMH:
        return "speed_outlier"
    return "valid"


def build_legs_for_file(
    file_path,
    valid_nodes,
    node_length_km,
    node_direction,
    adj,
):
    day_key = parse_day_key(os.path.basename(file_path))
    df = read_gps_file(file_path)

    df["CARID"] = df["CARID"].astype(str).str.strip()
    df["node_id"] = df["node_id"].astype(str).str.strip()
    df = df[df["CARID"].notna() & (df["CARID"] != "") & (df["CARID"] != "nan")]
    df = df[df["node_id"].isin(valid_nodes)]
    df["t_sec"] = df["SIGNALTIME"].apply(time_str_to_seconds)
    df = df.dropna(subset=["t_sec"])
    df["DIRECTION"] = pd.to_numeric(df["DIRECTION"], errors="coerce")

    legs = []
    leg_idx = 0

    for car_id, group in df.groupby("CARID", sort=False):
        group = group.sort_values(["t_sec", "SIGNALTIME"]).reset_index(drop=True)
        if len(group) < 2:
            continue

        for i in range(1, len(group)):
            prev_row = group.iloc[i - 1]
            curr_row = group.iloc[i]

            dt_sec, dist_m, speed_kmh = assess_leg_metrics(prev_row, curr_row)
            metric_flag = quality_from_metrics(dt_sec, dist_m, speed_kmh)

            node_start = prev_row["node_id"]
            node_end = curr_row["node_id"]
            direction = int(curr_row["DIRECTION"]) if pd.notna(curr_row["DIRECTION"]) else None

            nodes, path_confidence, path_flag = infer_nodes_path(
                node_start,
                node_end,
                dist_m,
                direction,
                adj,
                node_length_km,
                node_direction,
            )

            if metric_flag != "valid":
                quality_flag = metric_flag
            elif path_flag != "valid":
                quality_flag = path_flag
            else:
                quality_flag = "valid"

            legs.append(
                {
                    "leg_id": leg_idx,
                    "day": day_key,
                    "car_id": car_id,
                    "start_time": str(prev_row["SIGNALTIME"]).strip(),
                    "end_time": str(curr_row["SIGNALTIME"]).strip(),
                    "node_start": node_start,
                    "node_end": node_end,
                    "direction": direction,
                    "nodes": str(nodes) if nodes is not None else "",
                    "dist_m": round(dist_m, 3),
                    "dt_sec": round(dt_sec, 3),
                    "speed_kmh": round(speed_kmh, 3) if np.isfinite(speed_kmh) else np.nan,
                    "speed_reported_start": prev_row["SPEED"],
                    "speed_reported_end": curr_row["SPEED"],
                    "quality_flag": quality_flag,
                    "path_confidence": path_confidence,
                }
            )
            leg_idx += 1

    return pd.DataFrame(legs)


def output_name_for_input(filename):
    stem = filename.replace(".csv", "")
    return f"{stem}_legs.csv"


def build_gps_legs(gps_dir=GPS_DIR, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    valid_nodes, node_length_km, node_direction, adj = load_road_graph()

    files = sorted(f for f in os.listdir(gps_dir) if f.endswith(".csv"))
    if not files:
        raise FileNotFoundError(f"{gps_dir} 中未找到 GPS CSV 文件。")

    summary_rows = []
    for filename in files:
        in_path = os.path.join(gps_dir, filename)
        out_path = os.path.join(output_dir, output_name_for_input(filename))

        legs_df = build_legs_for_file(
            in_path, valid_nodes, node_length_km, node_direction, adj
        )
        legs_df.to_csv(out_path, index=False, encoding="utf-8-sig")

        valid_df = legs_df[legs_df["quality_flag"] == "valid"]
        summary_rows.append(
            {
                "file": filename,
                "legs_total": len(legs_df),
                "legs_valid": len(valid_df),
                "cars": legs_df["car_id"].nunique(),
                "valid_rate": round(len(valid_df) / max(len(legs_df), 1), 4),
                "output": out_path,
            }
        )
        print(
            f"[OK] {filename}: legs={len(legs_df)}, valid={len(valid_df)}, "
            f"saved -> {out_path}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(output_dir, "build_summary.csv")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\n汇总: {summary_path}")
    print(
        f"总 legs: {summary_df['legs_total'].sum()}, "
        f"有效: {summary_df['legs_valid'].sum()}"
    )
    return summary_df


def verify_nodes_parseable(output_dir=OUTPUT_DIR):
    """抽样验证 nodes 列可被 ast.literal_eval 解析。"""
    files = sorted(f for f in os.listdir(output_dir) if f.endswith("_legs.csv"))
    for filename in files[:2]:
        df = pd.read_csv(os.path.join(output_dir, filename))
        sample = df[df["nodes"].astype(str).str.len() > 0].head(5)
        for nodes_str in sample["nodes"]:
            ast.literal_eval(nodes_str)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建 GPS 段级 legs 表（含 nodes 路径）")
    parser.add_argument("--gps-dir", default=GPS_DIR)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()
    build_gps_legs(gps_dir=args.gps_dir, output_dir=args.output_dir)
    verify_nodes_parseable(args.output_dir)
    print("nodes 字段抽样解析通过。")
