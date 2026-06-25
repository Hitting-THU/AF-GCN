# road_segment_speed_heatmap.py
# 路段-速度分布热力图：ETC / GPS × 平峰 / 高峰
# 输出：4个子图在同一张图中，左列ETC（YlGnBu），右列GPS（YlOrRd）

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


GPS_DIR = Path("GPScln")
ETC_DIR = Path("ETCprc")
OUT_DIR = Path("figures_segment_speed")
OUT_DIR.mkdir(exist_ok=True)

MAIN_NODES = [f"S{i}" for i in range(13)]

SEG_LEN_KM = {
    "S0": 2.5,
    "S1": 0.758,
    "S2": 0.942,
    "S3": 2.8,
    "S4": 2.601,
    "S5": 8.435,
    "S6": 4.383,
    "S7": 4.383,
    "S8": 8.435,
    "S9": 2.601,
    "S10": 2.8,
    "S11": 0.942,
    "S12": 3.258,
}

# 纵坐标速度：12组。这里按 0-120 km/h 每10 km/h一组。
# 若作业要求从 1 开始，可改成 np.linspace(1, 121, 13)。
SPEED_BINS = np.linspace(0, 120, 13)
SPEED_LABELS = [f"{int(SPEED_BINS[i])}-{int(SPEED_BINS[i + 1])}" for i in range(len(SPEED_BINS) - 1)]

TIME_WINDOWS = {
    "平峰时段 06:00-07:00": (6 * 3600, 7 * 3600),
    "高峰时段 15:00-16:00": (15 * 3600, 16 * 3600),
}


def read_all_csv(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {folder}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def parse_time_to_seconds(s):
    s = str(s).strip()
    try:
        parts = s.split(":")
        if len(parts) == 3:
            h, m, sec = map(float, parts)
            return int(h * 3600 + m * 60 + sec)
        return np.nan
    except Exception:
        return np.nan


def add_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    df[time_col] = df[time_col].astype(str).str.strip()
    df["seconds"] = df[time_col].apply(parse_time_to_seconds)
    return df


def parse_nodes(x):
    if isinstance(x, list):
        return x
    try:
        return ast.literal_eval(str(x))
    except Exception:
        return []


def prepare_gps() -> pd.DataFrame:
    gps = read_all_csv(GPS_DIR)
    gps.columns = gps.columns.str.strip()
    gps = add_time_features(gps, "SIGNALTIME")
    gps["node_id"] = gps["node_id"].astype(str).str.strip()
    gps["speed_kmh"] = pd.to_numeric(gps["SPEED"], errors="coerce")

    gps = gps[
        gps["node_id"].isin(MAIN_NODES)
        & gps["speed_kmh"].between(0, 120, inclusive="both")
        & gps["seconds"].notna()
    ].copy()
    return gps


def prepare_etc() -> pd.DataFrame:
    etc = read_all_csv(ETC_DIR)
    etc.columns = etc.columns.str.strip()
    etc = add_time_features(etc, "ENTRANCETIME")

    etc["nodes"] = etc["nodes"].apply(parse_nodes)
    etc["main_nodes"] = etc["nodes"].apply(
        lambda xs: [x for x in xs if isinstance(x, str) and x in MAIN_NODES]
    )

    etc["entrance_sec"] = etc["ENTRANCETIME"].apply(parse_time_to_seconds)
    etc["exit_sec"] = etc["EXITTIME"].apply(parse_time_to_seconds)
    etc["travel_time_sec"] = etc["exit_sec"] - etc["entrance_sec"]
    etc.loc[etc["travel_time_sec"] <= 0, "travel_time_sec"] += 24 * 3600

    etc["distance_km"] = etc["main_nodes"].apply(
        lambda xs: sum(SEG_LEN_KM.get(x, 0) for x in xs)
    )
    etc["speed_kmh"] = etc["distance_km"] / (etc["travel_time_sec"] / 3600)

    # ETC一条记录可能经过多个主线路段，所以展开到“路段-速度”层面。
    etc_exploded = etc.explode("main_nodes").rename(columns={"main_nodes": "node_id"})
    etc_exploded = etc_exploded[
        etc_exploded["node_id"].isin(MAIN_NODES)
        & etc_exploded["speed_kmh"].between(0, 120, inclusive="both")
        & etc_exploded["seconds"].notna()
    ].copy()
    return etc_exploded


def make_segment_speed_heat(df: pd.DataFrame, start_sec: int, end_sec: int) -> pd.DataFrame:
    """返回 12×13 的频数矩阵：行=速度组，列=路段。"""
    sub = df[(df["seconds"] >= start_sec) & (df["seconds"] < end_sec)].copy()
    sub["speed_bin"] = pd.cut(
        sub["speed_kmh"],
        bins=SPEED_BINS,
        labels=SPEED_LABELS,
        include_lowest=True,
        right=False,
    )

    heat = (
        sub.groupby(["speed_bin", "node_id"], observed=False)
        .size()
        .unstack(fill_value=0)
        # .reindex(index=SPEED_LABELS, columns=MAIN_NODES, fill_value=0)
        .reindex(index=SPEED_LABELS[::-1], columns=MAIN_NODES, fill_value=0)
    )
    return heat


def plot_segment_speed_heatmaps(etc: pd.DataFrame, gps: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", font="SimHei")
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), sharex=True, sharey=True)

    # 左边两个子图：ETC；右边两个子图：GPS。
    plot_defs = [
        ("平峰时段 06:00-07:00", "ETC", etc, "YlGnBu", axes[0, 0]),
        ("平峰时段 06:00-07:00", "GPS", gps, "YlOrRd", axes[0, 1]),
        ("高峰时段 15:00-16:00", "ETC", etc, "YlGnBu", axes[1, 0]),
        ("高峰时段 15:00-16:00", "GPS", gps, "YlOrRd", axes[1, 1]),
    ]

    for time_name, data_name, df, cmap, ax in plot_defs:
        start_sec, end_sec = TIME_WINDOWS[time_name]
        heat = make_segment_speed_heat(df, start_sec, end_sec)

        sns.heatmap(
            heat,
            ax=ax,
            cmap=cmap,
            xticklabels=MAIN_NODES,
            yticklabels=SPEED_LABELS[::-1],
            cbar=True,
            cbar_kws={"label": "频数"},
        )

        ax.set_box_aspect(1)
        ax.set_title(f"{data_name} 路段-速度分布热力图（{time_name}）")
        ax.set_xlabel("主线路段")
        ax.set_ylabel("速度 km/h（12组）")
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", rotation=0)

    plt.suptitle("平峰 / 高峰时段 ETC 与 GPS 路段-速度分布热力图", y=1.02, fontsize=16)
    plt.tight_layout()

    out_png = OUT_DIR / "segment_speed_heatmaps_etc_gps_peak_offpeak.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print("Done. Figure saved to:", out_png)

def plot_speed_histograms(etc: pd.DataFrame, gps: pd.DataFrame) -> None:
    """绘制两个时间切片下 ETC / GPS 的速度分布直方图（不分路段）"""

    sns.set_theme(style="whitegrid", font="SimHei")
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)

    plot_defs = [
        ("平峰时段 06:00-07:00", "ETC", etc, axes[0, 0], "#66c2a4"),  # YlGnBu中间色
        ("平峰时段 06:00-07:00", "GPS", gps, axes[0, 1], "#fd8d3c"),  # YlOrRd中间色
        ("高峰时段 15:00-16:00", "ETC", etc, axes[1, 0], "#66c2a4"),
        ("高峰时段 15:00-16:00", "GPS", gps, axes[1, 1], "#fd8d3c"),
    ]

    for time_name, data_name, df, ax, color in plot_defs:
        start_sec, end_sec = TIME_WINDOWS[time_name]

        sub = df[
            (df["seconds"] >= start_sec) &
            (df["seconds"] < end_sec)
        ]

        speeds = sub["speed_kmh"].dropna()
        speeds = speeds[(speeds > 0) & (speeds <= 120)]

        bins = np.linspace(0, 120, 30)

        ax.hist(speeds, bins=bins, color=color, edgecolor=color, alpha=0.85)

        ax.set_title(f"{data_name} 速度分布（{time_name}）")
        ax.set_xlabel("速度 km/h")
        ax.set_ylabel("频数")

    plt.suptitle("平峰 / 高峰时段 ETC 与 GPS 速度分布直方图", fontsize=16)
    plt.tight_layout()

    out_png = OUT_DIR / "speed_histograms_etc_gps_peak_offpeak.png"
    plt.savefig(out_png, dpi=300)
    plt.close()
    print("Done. Histogram saved to:", out_png)
    
def plot_speed_histograms_12blocks(etc: pd.DataFrame, gps: pd.DataFrame) -> None:
    """分别绘制 ETC 和 GPS 的速度分布直方图，每个图12个子图（4行3列），每2小时一个子图"""

    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    sns.set_theme(style="whitegrid", font="SimHei")
    plt.rcParams["axes.unicode_minus"] = False

    # DATA_DICT = {"ETC": etc, "GPS": gps}
    DATA_DICT = {"GPS": gps}
    COLORS = {"ETC": "#66c2a4", "GPS": "#fd8d3c"}

    time_labels = [f"{h:02d}:00-{h+2:02d}:00" for h in range(0, 24, 2)]
    time_ranges = [(h*3600, (h+2)*3600) for h in range(0, 24, 2)]

    for data_name, df in DATA_DICT.items():
        fig, axes = plt.subplots(4, 3, figsize=(15, 12), sharex=True, sharey=True)
        axes = axes.flatten()

        for i, ((start_sec, end_sec), label) in enumerate(zip(time_ranges, time_labels)):
            sub = df[(df["seconds"] >= start_sec) & (df["seconds"] < end_sec)]
            speeds = sub["speed_kmh"].dropna()
            speeds = speeds[(speeds > 0) & (speeds <= 120)]
            bins = np.linspace(0, 120, 30)

            axes[i].hist(speeds, bins=bins, color=COLORS[data_name], edgecolor=COLORS[data_name], alpha=0.85)
            axes[i].set_title(label)
            axes[i].set_xlabel("速度 km/h")
            axes[i].set_ylabel("频数")

        plt.suptitle(f"{data_name} 速度分布直方图（每2小时）", fontsize=16)
        plt.tight_layout()
        out_png = f"figures_segment_speed/speed_histograms_12blocks_{data_name}.png"
        plt.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Done. {data_name} histogram saved to:", out_png)


if __name__ == "__main__":
    gps_df = prepare_gps()
    etc_df = prepare_etc()
    # plot_segment_speed_heatmaps(etc_df, gps_df)
    # plot_speed_histograms(etc_df, gps_df)
    plot_speed_histograms_12blocks(etc_df, gps_df)