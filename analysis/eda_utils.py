"""EDA 公共工具：路径、配色、数据加载与段级对齐面板。"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GPS_DIR = ROOT / "GPSprc"
ETC_DIR = ROOT / "ETCprc"
NODE_INFO_PATH = ROOT / "data" / "node_info.csv"
TRIP_SPLIT_PATH = ROOT / "data" / "etc_trip_split_uniform_perday.npz"
DIAG_PATH = ROOT / "data" / "etc_trip_split_uniform_perday_diagnostics.csv"
OUT_DIR = ROOT / "figures" / "eda"
PANEL_PATH = ROOT / "data" / "eda_segment_panel.csv"

TIME_SLOT_MINUTES = 15
SLOTS_PER_DAY = 96

DAY_KEY_PATTERN = re.compile(
    r"^(week\d+-(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))"
)

# 与 analysis/speed_distribution_plot.py 保持一致
COLOR_ETC = "#66c2a4"
COLOR_GPS = "#fd8d3c"
CMAP_ETC = "YlGnBu"
CMAP_GPS = "YlOrRd"

MAIN_NODES = [f"S{i}" for i in range(13)]
DAY_MAP = {
    1: "Mon",
    2: "Tue",
    3: "Wed",
    4: "Thu",
    5: "Fri",
    6: "Sat",
    7: "Sun",
}


def parse_day_key(filename: str) -> str:
    name = Path(filename).stem
    if name.endswith("_prc"):
        return name[:-4]
    match = DAY_KEY_PATTERN.match(name)
    if match:
        return match.group(1)
    return name


def parse_time_to_seconds(s) -> float:
    if pd.isna(s):
        return np.nan
    parts = str(s).strip().split(":")
    if len(parts) != 3:
        return np.nan
    try:
        h, m, sec = map(int, parts)
    except ValueError:
        return np.nan
    return h * 3600 + m * 60 + sec


def seconds_to_slot(total_seconds) -> int | None:
    if total_seconds is None or np.isnan(total_seconds):
        return None
    total_minutes = (total_seconds % 86400) / 60.0
    slot = int(total_minutes // TIME_SLOT_MINUTES)
    if slot < 0 or slot >= SLOTS_PER_DAY:
        return None
    return slot


def slot_to_label(slot: int) -> str:
    minutes = slot * TIME_SLOT_MINUTES
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def slot_labels(step: int = 8) -> list[str]:
    return [slot_to_label(s) for s in range(0, SLOTS_PER_DAY, step)]


TIME_BIN_2H_LABELS = [str(h) for h in range(1, 24, 2)]  # 1,3,5,...,23
NUM_TIME_BINS_2H = 12


def seconds_to_time_bin_2h(seconds) -> int | None:
    if seconds is None or (isinstance(seconds, float) and np.isnan(seconds)):
        return None
    sec = int(seconds) % 86400
    return min(sec // 7200, NUM_TIME_BINS_2H - 1)


def mu_to_speed_kmh(mu_sec: float, length_km: float) -> float:
    """段级行程时间 μ (s) → 速度 (km/h)。"""
    if mu_sec <= 0 or length_km <= 0:
        return np.nan
    return length_km / (mu_sec / 3600.0)


def load_node_tables() -> tuple[pd.DataFrame, dict[str, float], list[str]]:
    node_df = pd.read_csv(NODE_INFO_PATH).sort_values("node_index")
    length_km = dict(zip(node_df["node_id"], node_df["length_km"]))
    main_nodes = node_df.loc[node_df["node_type"] == "main", "node_id"].tolist()
    return node_df, length_km, main_nodes


def read_gps_raw() -> pd.DataFrame:
    files = sorted(GPS_DIR.glob("*.csv"))
    files = [f for f in files if f.name != "build_summary.csv"]
    if not files:
        raise FileNotFoundError(f"未找到 GPS CSV: {GPS_DIR}")

    chunks = []
    for f in files:
        df = pd.read_csv(f)
        df.columns = df.columns.str.strip()
        node_col = "node_id" if "node_id" in df.columns else "node"
        df["node"] = df[node_col].astype(str).str.strip()
        df["day"] = parse_day_key(f.name)
        df["speed"] = pd.to_numeric(df["SPEED"], errors="coerce")
        df["seconds"] = df["SIGNALTIME"].apply(parse_time_to_seconds)
        df["slot"] = df["seconds"].apply(seconds_to_slot)
        df["weekday"] = pd.to_numeric(df["DAYOFWEEK"], errors="coerce").astype("Int64")
        df["time_bin_2h"] = df["seconds"].apply(seconds_to_time_bin_2h)
        chunks.append(
            df[["day", "weekday", "slot", "node", "speed", "CARID", "seconds", "time_bin_2h"]].copy()
        )
    gps = pd.concat(chunks, ignore_index=True)
    gps = gps.dropna(subset=["slot"])
    gps["slot"] = gps["slot"].astype(int)
    return gps


def read_etc_raw() -> pd.DataFrame:
    files = sorted(ETC_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"未找到 ETC CSV: {ETC_DIR}")

    chunks = []
    for f in files:
        df = pd.read_csv(f)
        df.columns = df.columns.str.strip()
        df["day"] = parse_day_key(f.name)
        df["seconds"] = df["ENTRANCETIME"].apply(parse_time_to_seconds)
        df["slot"] = df["seconds"].apply(seconds_to_slot)
        df["weekday"] = pd.to_numeric(df["DAYOFWEEK"], errors="coerce").astype("Int64")
        ent = df["ENTRANCETIME"].apply(parse_time_to_seconds)
        ex = df["EXITTIME"].apply(parse_time_to_seconds)
        df["travel_time_sec"] = ex - ent
        df.loc[df["travel_time_sec"] <= 0, "travel_time_sec"] += 86400
        df["time_bin_2h"] = df["seconds"].apply(seconds_to_time_bin_2h)
        df["nodes_list"] = df["nodes"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else (x if isinstance(x, list) else [])
        )
        df["main_nodes"] = df["nodes_list"].apply(
            lambda xs: [str(n).strip() for n in xs if str(n).strip() in MAIN_NODES]
        )
        chunks.append(df)
    return pd.concat(chunks, ignore_index=True)


def aggregate_gps_by_segment(gps: pd.DataFrame, main_nodes: list[str]) -> pd.DataFrame:
    sub = gps[gps["node"].isin(main_nodes) & gps["speed"].between(0, 150)].copy()
    agg = (
        sub.groupby(["day", "slot", "node"], sort=False)["speed"]
        .agg(gps_mean_speed="mean", gps_count="count", gps_median_speed="median")
        .reset_index()
    )
    return agg


def load_trip_split() -> dict:
    if not TRIP_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"未找到 {TRIP_SPLIT_PATH}，请先运行: python etc_trip_split_uniform_perday.py"
        )
    data = np.load(TRIP_SPLIT_PATH, allow_pickle=True)
    return {k: data[k] for k in data.files}


def trip_split_to_long(split: dict, nodes: list[str]) -> pd.DataFrame:
    days = [str(d) for d in split["days"]]
    x_seg = split["X_etc_seg"]
    seg_count = split["seg_count"] if "seg_count" in split else (x_seg > 0).astype(np.float32)
    rows = []
    for d_idx, day in enumerate(days):
        for slot in range(SLOTS_PER_DAY):
            for n_idx, node in enumerate(nodes):
                if node not in MAIN_NODES:
                    continue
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


def build_segment_panel(save: bool = True) -> pd.DataFrame:
    node_df, length_km, main_nodes = load_node_tables()
    gps = read_gps_raw()
    gps_agg = aggregate_gps_by_segment(gps, main_nodes)
    split = load_trip_split()
    split_nodes = [str(n) for n in split["nodes"]]
    etc_long = trip_split_to_long(split, split_nodes)

    panel = gps_agg.merge(etc_long, on=["day", "slot", "node"], how="outer")
    panel["length_km"] = panel["node"].map(length_km)
    panel["etc_speed_kmh"] = panel.apply(
        lambda r: mu_to_speed_kmh(r["etc_mu"], r["length_km"])
        if pd.notna(r.get("etc_mu")) and r.get("etc_mu", 0) > 0
        else np.nan,
        axis=1,
    )
    panel["has_gps"] = panel["gps_count"].fillna(0) > 0
    panel["has_etc"] = panel["etc_mu"].fillna(0) > 0
    panel["overlap"] = panel["has_gps"] & panel["has_etc"]
    panel["direction"] = np.where(
        panel["node"].str[1:].astype(float) <= 6,
        "northbound",
        "southbound",
    )

    if save:
        PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        panel.to_csv(PANEL_PATH, index=False, encoding="utf-8-sig")

    return panel, gps, split, node_df
