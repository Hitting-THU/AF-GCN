import argparse
import ast
import os
import re

import numpy as np
import pandas as pd

TIME_SLOT_MINUTES = 15
SLOTS_PER_DAY = 96

GPS_DIR = "GPSprc"
ETC_DIR = "ETCprc"
ETC_TRIP_SPLIT_PATH = "data/etc_trip_split_pass2.npz"
NODE_INFO_PATH = "data/node_info.csv"
DEFAULT_OUTPUT_PATH = "dataset_full.npz"
DEFAULT_ETC_SOURCE = "trip_split"

DAY_KEY_PATTERN = re.compile(
    r"^(week\d+-(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))"
)

NUM_HIST_BINS = 10
HIST_COLS = [f"hist_{i}" for i in range(NUM_HIST_BINS)]

GPS_FEATURE_COLS = [
    "mean", "median", "std", "max", "min", "count",
    *HIST_COLS,
]
ETC_FEATURE_COLS = [
    "mean", "median", "std", "count",
    *HIST_COLS,
]

# 与原始 CSV 中 DAYOFWEEK 一致：1=周一 … 7=周日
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
    if name not in WEEKDAY_NAME_TO_NUM:
        raise ValueError(f"无法从 day 键解析 weekday: {day_key}")
    return WEEKDAY_NAME_TO_NUM[name]


def global_hist_edges(values, n_bins=NUM_HIST_BINS, q_lo=0.01, q_hi=0.99):
    """用全局 1%–99% 分位确定直方图等宽分箱边界。"""
    v = pd.Series(values).dropna()
    if len(v) == 0:
        return np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
    lo = float(v.quantile(q_lo))
    hi = float(v.quantile(q_hi))
    if hi <= lo:
        hi = lo + 1e-6
    return np.linspace(lo, hi, n_bins + 1, dtype=np.float64)


def hist_proportions(values, edges):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return np.zeros(NUM_HIST_BINS, dtype=np.float32)
    counts, _ = np.histogram(arr, bins=edges)
    total = counts.sum()
    if total == 0:
        return np.zeros(NUM_HIST_BINS, dtype=np.float32)
    return (counts / total).astype(np.float32)


def aggregate_series(values, hist_edges, include_max_min=False):
    s = pd.Series(values).dropna()
    n = len(s)
    out = {
        "mean": float(s.mean()) if n else 0.0,
        "median": float(s.median()) if n else 0.0,
        "std": float(s.std()) if n > 1 else 0.0,
        "count": float(n),
    }
    if include_max_min:
        out["max"] = float(s.max()) if n else 0.0
        out["min"] = float(s.min()) if n else 0.0

    props = hist_proportions(s.values, hist_edges)
    for col, val in zip(HIST_COLS, props):
        out[col] = float(val)

    return out


def load_node_info():
    if not os.path.exists(NODE_INFO_PATH):
        raise FileNotFoundError(
            f"未找到 {NODE_INFO_PATH}，请先运行 build_graph.py 生成图结构。"
        )

    node_df = pd.read_csv(NODE_INFO_PATH)
    node_df = node_df.sort_values("node_index")
    nodes = node_df["node_id"].tolist()
    node2idx = dict(zip(node_df["node_id"], node_df["node_index"]))
    node_length = dict(zip(node_df["node_id"], node_df["length_km"]))
    return nodes, node2idx, node_length


nodes, node2idx, node_length = load_node_info()


def parse_day_key(filename):
    """统一 GPS 半天文件与 ETC 全天文件的 day 键，例如 week1-Sunday。"""
    name = filename.replace(".csv", "")
    if name.endswith("_prc"):
        return name[:-4]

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


def seconds_to_slot(total_seconds):
    if total_seconds is None:
        return None

    total_minutes = (total_seconds % 86400) / 60.0
    slot = int(total_minutes // TIME_SLOT_MINUTES)
    if slot < 0 or slot >= SLOTS_PER_DAY:
        return None
    return slot


def time_to_slot(t_str):
    return seconds_to_slot(time_str_to_seconds(t_str))


def travel_time_seconds(entrance_time, exit_time):
    entrance = str(entrance_time).strip()
    exit_str = str(exit_time).strip()
    total = (
        pd.to_timedelta(exit_str) - pd.to_timedelta(entrance)
    ).total_seconds()
    if total < 0:
        total += 86400
    return total


def load_gps():
    records = []

    for file in sorted(os.listdir(GPS_DIR)):
        if not file.endswith(".csv"):
            continue
        if file == "build_summary.csv":
            continue

        day_key = parse_day_key(file)
        df = pd.read_csv(os.path.join(GPS_DIR, file))

        if "node_id" in df.columns:
            node_col = "node_id"
        elif "node" in df.columns:
            node_col = "node"
        else:
            raise ValueError(f"{file} 缺少 node_id 或 node 列")

        df[node_col] = df[node_col].astype(str).str.strip()
        df = df[df[node_col].isin(node2idx)]

        df["slot"] = df["SIGNALTIME"].apply(time_to_slot)
        df = df.dropna(subset=["slot"])
        df["slot"] = df["slot"].astype(int)
        df["day"] = day_key
        df["node"] = df[node_col]

        records.append(df[["day", "slot", "node", "SPEED"]].rename(columns={"SPEED": "speed"}))

    if not records:
        raise FileNotFoundError(f"{GPS_DIR} 中未找到可用的 GPS CSV 文件。")

    return pd.concat(records, ignore_index=True)


def build_gps_tensor(df, gps_hist_edges):
    keys = ["day", "slot", "node"]
    cols = GPS_FEATURE_COLS
    rows = []

    for key, group in df.groupby(keys, sort=False):
        day, slot, node = key
        stats = aggregate_series(
            group["speed"],
            hist_edges=gps_hist_edges,
            include_max_min=True,
        )
        rows.append({"day": day, "slot": slot, "node": node, **stats})

    feat = pd.DataFrame(rows)
    for col in cols:
        if col not in feat.columns:
            feat[col] = 0.0
    return feat[keys + cols], cols


def pack_scalar_etc_features(mu, count, etc_hist_edges):
    """将行程拆分得到的单标量 μ 打包为与旧版一致的 14 维 ETC 特征。"""
    if mu <= 0.0 or count <= 0.0:
        return {col: 0.0 for col in ETC_FEATURE_COLS}

    out = {
        "mean": float(mu),
        "median": float(mu),
        "std": 0.0,
        "count": float(count),
    }
    props = hist_proportions(np.array([mu], dtype=np.float64), etc_hist_edges)
    for col, val in zip(HIST_COLS, props):
        out[col] = float(val)
    return out


def load_etc():
    records = []

    for file in sorted(os.listdir(ETC_DIR)):
        if not file.endswith(".csv"):
            continue

        day_key = parse_day_key(file)
        df = pd.read_csv(os.path.join(ETC_DIR, file))

        for _, row in df.iterrows():
            try:
                path = ast.literal_eval(row["nodes"])
            except (ValueError, SyntaxError, TypeError):
                continue

            path = [str(n).strip() for n in path]
            path = [n for n in path if n in node2idx]
            if not path:
                continue

            entrance_sec = time_str_to_seconds(row["ENTRANCETIME"])
            if entrance_sec is None:
                continue

            total_time = travel_time_seconds(row["ENTRANCETIME"], row["EXITTIME"])
            lengths = [node_length[n] for n in path]
            total_len = sum(lengths)

            if total_len == 0:
                weights = [1 / len(path)] * len(path)
            else:
                weights = [length / total_len for length in lengths]

            cumulative = 0.0
            for node, weight in zip(path, weights):
                seg_time = total_time * weight
                mid_sec = entrance_sec + cumulative + seg_time / 2.0
                slot = seconds_to_slot(mid_sec)
                cumulative += seg_time
                if slot is None:
                    continue

                records.append(
                    {
                        "day": day_key,
                        "slot": slot,
                        "node": node,
                        "travel_time": seg_time,
                    }
                )

    if not records:
        raise FileNotFoundError(f"{ETC_DIR} 中未找到可用的 ETC CSV 文件。")

    return pd.DataFrame(records)


def build_etc_tensor_legacy(df, etc_hist_edges):
    keys = ["day", "slot", "node"]
    cols = ETC_FEATURE_COLS
    rows = []

    for key, group in df.groupby(keys, sort=False):
        day, slot, node = key
        stats = aggregate_series(
            group["travel_time"],
            hist_edges=etc_hist_edges,
            include_max_min=False,
        )
        rows.append({"day": day, "slot": slot, "node": node, **stats})

    feat = pd.DataFrame(rows)
    for col in cols:
        if col not in feat.columns:
            feat[col] = 0.0
    return feat[keys + cols], cols


def build_etc_tensor_from_trip_split(
    trip_split_path=ETC_TRIP_SPLIT_PATH,
    target_days=None,
):
    """从 etc_trip_split.npz 读取 X_etc_seg，打包为旧版 etc_feat 表。"""
    if not os.path.exists(trip_split_path):
        raise FileNotFoundError(
            f"未找到 {trip_split_path}，请先运行 python etc_trip_split.py"
        )

    data = np.load(trip_split_path, allow_pickle=True)
    split_days = [str(d) for d in data["days"]]
    split_nodes = [str(n) for n in data["nodes"]]
    x_seg = data["X_etc_seg"]
    seg_count = data["seg_count"] if "seg_count" in data else (x_seg > 0).astype(np.float32)

    if target_days is None:
        target_days = split_days
    else:
        target_days = [str(d) for d in target_days]

    day2idx_split = {d: i for i, d in enumerate(split_days)}
    missing_days = [d for d in target_days if d not in day2idx_split]
    if missing_days:
        raise ValueError(f"trip_split 中缺少以下 day: {missing_days}")

    etc_hist_edges = global_hist_edges(x_seg[x_seg > 0])

    rows = []
    for day in target_days:
        d_idx = day2idx_split[day]
        for slot in range(SLOTS_PER_DAY):
            for node in split_nodes:
                if node not in node2idx:
                    continue
                n_idx = node2idx[node]
                mu = float(x_seg[d_idx, slot, n_idx])
                cnt = float(seg_count[d_idx, slot, n_idx])
                if mu <= 0.0:
                    continue
                stats = pack_scalar_etc_features(mu, cnt, etc_hist_edges)
                rows.append({"day": day, "slot": slot, "node": node, **stats})

    feat = pd.DataFrame(rows)
    cols = ETC_FEATURE_COLS
    if feat.empty:
        feat = pd.DataFrame(columns=["day", "slot", "node"] + cols)
    for col in cols:
        if col not in feat.columns:
            feat[col] = 0.0
    return feat[["day", "slot", "node"] + cols], cols, etc_hist_edges, data


def build_tensor(gps_feat, etc_feat, gps_cols, etc_cols, y_from_etc_mean=True):
    gps_days = set(gps_feat["day"].unique())
    etc_days = set(etc_feat["day"].unique())
    days = sorted(gps_days | etc_days)

    if not days:
        raise ValueError("GPS 与 ETC 均未生成有效 day 键。")

    missing_in_gps = sorted(etc_days - gps_days)
    missing_in_etc = sorted(gps_days - etc_days)
    if missing_in_gps:
        print("警告: 以下 day 在 ETC 中存在但 GPS 中缺失:", missing_in_gps)
    if missing_in_etc:
        print("警告: 以下 day 在 GPS 中存在但 ETC 中缺失:", missing_in_etc)

    d, t, n = len(days), SLOTS_PER_DAY, len(nodes)
    f_gps = len(gps_cols)
    f_etc = len(etc_cols)
    x_gps = np.zeros((d, t, n, f_gps), dtype=np.float32)
    x_etc = np.zeros((d, t, n, f_etc), dtype=np.float32)
    y = np.zeros((d, t, n, 1), dtype=np.float32)

    day2idx = {day: idx for idx, day in enumerate(days)}

    for _, row in gps_feat.iterrows():
        day_idx = day2idx[row["day"]]
        slot = int(row["slot"])
        node_idx = node2idx[row["node"]]
        x_gps[day_idx, slot, node_idx, :] = row[gps_cols].to_numpy(dtype=np.float32)

    for _, row in etc_feat.iterrows():
        if row["day"] not in day2idx:
            continue
        day_idx = day2idx[row["day"]]
        slot = int(row["slot"])
        node_idx = node2idx[row["node"]]
        x_etc[day_idx, slot, node_idx, :] = row[etc_cols].to_numpy(dtype=np.float32)
        if y_from_etc_mean:
            y[day_idx, slot, node_idx, 0] = row["mean"]

    return x_gps, x_etc, y, days


def build_dataset(
    output_path=DEFAULT_OUTPUT_PATH,
    etc_source=DEFAULT_ETC_SOURCE,
    etc_trip_split_path=ETC_TRIP_SPLIT_PATH,
    y_from_etc_mean=True,
):
    print("节点数 N =", len(nodes))

    gps_df = load_gps()
    print("GPS day 数:", gps_df["day"].nunique())

    gps_hist_edges = global_hist_edges(gps_df["speed"])
    gps_feat, gps_cols = build_gps_tensor(gps_df, gps_hist_edges)

    trip_split_bundle = None
    if etc_source == "trip_split":
        days_union = sorted(set(gps_feat["day"].unique()))
        etc_feat, etc_cols, etc_hist_edges, trip_split_bundle = build_etc_tensor_from_trip_split(
            trip_split_path=etc_trip_split_path,
            target_days=days_union,
        )
        print(f"ETC 来源: 行程拆分 ({etc_trip_split_path})")
        print("ETC day 数:", etc_feat["day"].nunique() if not etc_feat.empty else 0)
    elif etc_source == "legacy":
        etc_df = load_etc()
        print("ETC day 数:", etc_df["day"].nunique())
        etc_hist_edges = global_hist_edges(etc_df["travel_time"])
        etc_feat, etc_cols = build_etc_tensor_legacy(etc_df, etc_hist_edges)
        print("ETC 来源: 旧版按长度拆分聚合")
    else:
        raise ValueError(f"未知 etc_source: {etc_source}")

    print("GPS 直方图边界 (km/h):", gps_hist_edges)
    print("ETC 直方图边界 (s):", etc_hist_edges)
    print("GPS 特征列:", gps_cols)
    print("ETC 特征列:", etc_cols)

    x_gps, x_etc, y, days = build_tensor(
        gps_feat, etc_feat, gps_cols, etc_cols, y_from_etc_mean=y_from_etc_mean
    )
    weekdays = np.array([weekday_from_day_key(day) for day in days], dtype=np.int32)

    save_kwargs = dict(
        X_gps=x_gps,
        X_etc=x_etc,
        Y=y,
        days=np.array(days),
        weekdays=weekdays,
        nodes=np.array(nodes),
        gps_feature_cols=np.array(gps_cols),
        etc_feature_cols=np.array(etc_cols),
        gps_hist_edges=gps_hist_edges.astype(np.float32),
        etc_hist_edges=etc_hist_edges.astype(np.float32),
        etc_source=np.array(etc_source),
    )
    if trip_split_bundle is not None:
        if "T_OD" in trip_split_bundle:
            save_kwargs["T_OD"] = trip_split_bundle["T_OD"].astype(np.float32)
        if "mask_OD" in trip_split_bundle:
            save_kwargs["mask_OD"] = trip_split_bundle["mask_OD"].astype(np.uint8)
        if "alpha_max" in trip_split_bundle:
            save_kwargs["etc_alpha_max"] = trip_split_bundle["alpha_max"].astype(np.float32)

    np.savez(output_path, **save_kwargs)

    print("Saved:", output_path)
    print("X_gps:", x_gps.shape)
    print("X_etc:", x_etc.shape)
    print("Y:", y.shape)
    print("days:", days)
    print("非零 Y 标签数:", int(np.sum(y > 0)))
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建 GFNet 路段级特征数据集")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="输出 npz 路径",
    )
    parser.add_argument(
        "--etc-source",
        choices=("trip_split", "legacy"),
        default=DEFAULT_ETC_SOURCE,
        help="ETC 段级输入来源: trip_split=行程拆分 npz(默认 pass2); legacy=按长度拆分",
    )
    parser.add_argument(
        "--etc-trip-split",
        default=ETC_TRIP_SPLIT_PATH,
        help="行程拆分结果 npz 路径(默认 data/etc_trip_split_pass2.npz)",
    )
    parser.add_argument(
        "--no-y-from-etc",
        action="store_true",
        help="不把 ETC mean 写入 Y（后续改 GPS 标签时用）",
    )
    args = parser.parse_args()
    build_dataset(
        output_path=args.output,
        etc_source=args.etc_source,
        etc_trip_split_path=args.etc_trip_split,
        y_from_etc_mean=not args.no_y_from_etc,
    )
