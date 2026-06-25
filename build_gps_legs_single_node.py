"""
从 GPSprc_legs 导出「仅经过单个 node」的 GPS 点表，写入建模目录 GPSprc/。

列格式与早期点级 GPSprc 兼容，但 node 列来自 leg 路径推断（单段停留）。
复现需先有 GPSprc_pts/（点级 node_id）与 GPSprc_legs/（build_gps_legs.py 产出）。
"""

import argparse
import ast
import os

import pandas as pd

LEGS_DIR = "GPSprc_legs"
GPS_PTS_DIR = "GPSprc_pts"
OUTPUT_DIR = "GPSprc"

GPS_COLUMNS = [
    "CARID",
    "SIGNALTIME",
    "LONGITUDE",
    "LATITUDE",
    "SPEED",
    "ROADID",
    "DIRECTION",
    "OFFSET",
    "CARTYPE",
    "node",
    "DAYOFWEEK",
]


def legs_path_to_gps_path(legs_filename, gps_dir):
    stem = legs_filename.replace("_legs.csv", ".csv")
    return os.path.join(gps_dir, stem)


def normalize_time(series):
    return series.astype(str).str.strip()


def parse_single_node(nodes_str):
    if pd.isna(nodes_str) or str(nodes_str).strip() == "":
        return None
    try:
        nodes = ast.literal_eval(str(nodes_str))
    except (ValueError, SyntaxError):
        return None
    if not isinstance(nodes, list) or len(nodes) != 1:
        return None
    return str(nodes[0]).strip()


def load_gps_lookup(gps_path):
    df = pd.read_csv(gps_path)
    cols = {c: str(c).strip() for c in df.columns}
    df = df.rename(columns=cols)
    if "CARID" not in df.columns:
        first_col = df.columns[0]
        if first_col != "SIGNALTIME":
            df = df.rename(columns={first_col: "CARID"})
    if "CARID" not in df.columns:
        raise ValueError(f"{gps_path} 缺少 CARID 列")

    df["CARID"] = df["CARID"].astype(str).str.strip()
    df["_t"] = normalize_time(df["SIGNALTIME"])
    keep = ["CARID", "_t", "LONGITUDE", "LATITUDE", "ROADID", "OFFSET", "CARTYPE", "DAYOFWEEK"]
    keep = [c for c in keep if c in df.columns]
    df = df[keep].drop_duplicates(subset=["CARID", "_t"], keep="first")
    return df


def export_single_node_file(legs_path, gps_path, out_path):
    legs = pd.read_csv(legs_path)
    legs = legs[legs["quality_flag"] == "valid"].copy()
    legs["node"] = legs["nodes"].apply(parse_single_node)
    legs = legs[legs["node"].notna()].copy()

    if legs.empty:
        pd.DataFrame(columns=GPS_COLUMNS).to_csv(out_path, index=False, encoding="utf-8-sig")
        return 0, 0

    legs["car_id"] = legs["car_id"].astype(str).str.strip()
    legs["_t"] = normalize_time(legs["end_time"])

    gps_lookup = load_gps_lookup(gps_path)
    merged = legs.merge(
        gps_lookup,
        left_on=["car_id", "_t"],
        right_on=["CARID", "_t"],
        how="left",
        suffixes=("", "_gps"),
    )

    out = pd.DataFrame(
        {
            "CARID": merged["car_id"],
            "SIGNALTIME": merged["end_time"].apply(lambda x: f"  {str(x).strip()}"),
            "LONGITUDE": merged["LONGITUDE"],
            "LATITUDE": merged["LATITUDE"],
            "SPEED": merged["speed_kmh"].round().astype(int),
            "ROADID": merged["ROADID"],
            "DIRECTION": merged["direction"],
            "OFFSET": merged["OFFSET"],
            "CARTYPE": merged["CARTYPE"],
            "node": merged["node"],
            "DAYOFWEEK": merged["DAYOFWEEK"],
        }
    )
    out = out.dropna(subset=["LONGITUDE", "LATITUDE"])
    out = out[GPS_COLUMNS]
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    return len(legs), len(out)


def build_single_node_exports(legs_dir=LEGS_DIR, gps_dir=GPS_PTS_DIR, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)

    legs_files = sorted(f for f in os.listdir(legs_dir) if f.endswith("_legs.csv"))
    if not legs_files:
        raise FileNotFoundError(f"{legs_dir} 中未找到 *_legs.csv 文件。")

    summary_rows = []
    for legs_file in legs_files:
        legs_path = os.path.join(legs_dir, legs_file)
        gps_path = legs_path_to_gps_path(legs_file, gps_dir)
        if not os.path.exists(gps_path):
            raise FileNotFoundError(f"找不到对应 GPS 原始文件: {gps_path}")

        out_name = legs_file.replace("_legs.csv", ".csv")
        out_path = os.path.join(output_dir, out_name)

        legs_kept, rows_written = export_single_node_file(legs_path, gps_path, out_path)
        summary_rows.append(
            {
                "legs_file": legs_file,
                "output_file": out_name,
                "single_node_legs": legs_kept,
                "rows_written": rows_written,
                "match_rate": round(rows_written / max(legs_kept, 1), 4),
            }
        )
        print(
            f"[OK] {legs_file}: single_node={legs_kept}, written={rows_written} "
            f"-> {out_path}"
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(output_dir, "build_summary.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\n汇总: {summary_path}")
    print(f"总行数: {summary['rows_written'].sum()}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="从 GPS legs 导出单 node 点表到 GPSprc/（建模用 GPS 输入）"
    )
    parser.add_argument("--legs-dir", default=LEGS_DIR)
    parser.add_argument("--gps-pts-dir", default=GPS_PTS_DIR, help="点级 GPS（含 node_id），用于坐标回填")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()
    build_single_node_exports(
        legs_dir=args.legs_dir,
        gps_dir=args.gps_pts_dir,
        output_dir=args.output_dir,
    )
