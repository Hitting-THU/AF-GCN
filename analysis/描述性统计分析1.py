# descriptive_analysis_4_2.py
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


GPS_DIR = Path("GPSprc2")
ETC_DIR = Path("ETCprc")
OUT_DIR = Path("figures_4_2")
OUT_DIR.mkdir(exist_ok=True)

MAIN_NODES = [f"S{i}" for i in range(13)]
DAY_MAP = {
    1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
    5: "Friday", 6: "Saturday", 7: "Sunday"
}
DAY_ORDER = list(DAY_MAP.values())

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


def add_time_features(df, time_col):
    df[time_col] = df[time_col].astype(str).str.strip()
    df["seconds"] = df[time_col].apply(parse_time_to_seconds)
    df["hour"] = (df["seconds"] // 3600).astype("Int64")
    df["time_slot"] = (df["seconds"] // 900).astype("Int64")       # 15 min, 0–95
    df["time_bin_2h"] = (df["seconds"] // 7200).astype("Int64")    # 2 h, 0–11
    df["day_name"] = df["DAYOFWEEK"].map(DAY_MAP)
    return df


def parse_nodes(x):
    if isinstance(x, list):
        return x
    try:
        return ast.literal_eval(str(x))
    except Exception:
        return []


def prepare_gps():
    gps = read_all_csv(GPS_DIR)
    gps.columns = gps.columns.str.strip()
    gps = add_time_features(gps, "SIGNALTIME")
    gps["node_id"] = gps["node_id"].astype(str).str.strip()
    gps["SPEED"] = pd.to_numeric(gps["SPEED"], errors="coerce")
    gps["direction_group"] = gps["DIRECTION"].map({
        4: "northbound", 4.0: "northbound",
        2: "southbound", 2.0: "southbound"
    })
    gps = gps[gps["node_id"].isin(MAIN_NODES)]
    return gps


def prepare_etc():
    etc = read_all_csv(ETC_DIR)
    etc.columns = etc.columns.str.strip()
    etc = add_time_features(etc, "ENTRANCETIME")

    etc["nodes"] = etc["nodes"].apply(parse_nodes)
    etc["main_nodes"] = etc["nodes"].apply(
        lambda xs: [x for x in xs if isinstance(x, str) and x.startswith("S")]
    )

    etc["entrance_sec"] = etc["ENTRANCETIME"].apply(parse_time_to_seconds)
    etc["exit_sec"] = etc["EXITTIME"].apply(parse_time_to_seconds)
    etc["travel_time_sec"] = etc["exit_sec"] - etc["entrance_sec"]
    etc.loc[etc["travel_time_sec"] <= 0, "travel_time_sec"] += 24 * 3600

    etc["distance_km"] = etc["main_nodes"].apply(
        lambda xs: sum(SEG_LEN_KM.get(x, 0) for x in xs)
    )
    etc["speed_kmh"] = etc["distance_km"] / (etc["travel_time_sec"] / 3600)

    etc["direction_group"] = etc["direction"].map({
        4: "northbound", 4.0: "northbound",
        2: "southbound", 2.0: "southbound"
    })

    return etc


gps = prepare_gps()
etc = prepare_etc()

sns.set_theme(style="whitegrid", font="SimHei")
plt.rcParams["axes.unicode_minus"] = False


# =========================================================
# 1. 覆盖热力图：GPS / ETC，路段 × 2小时
# =========================================================

gps_heat = (
    gps.groupby(["node_id", "time_bin_2h"]).size()
    .unstack(fill_value=0)
    .reindex(index=MAIN_NODES, columns=range(12), fill_value=0)
)

# 使用 12 个 2 小时区间，标签为 1,3,5,...,23
time_labels_2h = [str(h) for h in range(1, 24, 2)]

plt.figure(figsize=(9, 8))
ax = sns.heatmap(gps_heat, cmap="YlOrRd", xticklabels=time_labels_2h)
ax.set_box_aspect(1)
ax.set_title("GPS 数据覆盖热力图")
ax.set_xlabel("小时（起始小时，2小时间隔）")
ax.set_ylabel("主线路段")
plt.tight_layout()
plt.savefig(OUT_DIR / "gps_coverage_heatmap.png", dpi=300)
plt.close()


etc_exploded = etc.explode("main_nodes").rename(columns={"main_nodes": "node_id"})
etc_exploded = etc_exploded[etc_exploded["node_id"].isin(MAIN_NODES)]

etc_heat = (
    etc_exploded.groupby(["node_id", "time_bin_2h"]).size()
    .unstack(fill_value=0)
    .reindex(index=MAIN_NODES, columns=range(12), fill_value=0)
)

plt.figure(figsize=(9, 8))
ax = sns.heatmap(etc_heat, cmap="YlGnBu", xticklabels=time_labels_2h)
ax.set_box_aspect(1)
ax.set_title("ETC 数据覆盖热力图")
ax.set_xlabel("小时（起始小时，2小时间隔）")
ax.set_ylabel("主线路段")
plt.tight_layout()
plt.savefig(OUT_DIR / "etc_coverage_heatmap.png", dpi=300)
plt.close()


# =========================================================
# 2. 星期统计双系列柱状图
# GPS：每条 GPS 记录算一条
# ETC：每条 ETC 记录算一条
# =========================================================

gps_week = gps.groupby("day_name").size().reindex(DAY_ORDER, fill_value=0)
etc_week = etc.groupby("day_name").size().reindex(DAY_ORDER, fill_value=0)

x = np.arange(len(DAY_ORDER))
width = 0.38

fig, ax1 = plt.subplots(figsize=(11, 6))
ax2 = ax1.twinx()

ax1.bar(x - width / 2, gps_week.values, width, label="GPS")
ax2.bar(x + width / 2, etc_week.values, width, label="ETC", alpha=0.7)

ax1.set_xticks(x)
ax1.set_xticklabels(DAY_ORDER, rotation=30)
ax1.set_ylabel("GPS 记录数")
ax2.set_ylabel("ETC 记录数")
ax1.set_title("星期维度数据量统计：GPS vs ETC")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

plt.tight_layout()
plt.savefig(OUT_DIR / "weekday_count_dual_axis_bar.png", dpi=300)
plt.close()


# =========================================================
# 3. 不同时间数据覆盖分布提琴图（按天）
# 分别为 GPS 与 ETC 各一张图，横坐标为周一到周日，纵坐标为 time_slot (0-95)
# GPS: 每条记录对应一个路段；ETC: 对 explode 后的主线路段计数
# =========================================================

# GPS 提琴图：x=day, y=time_slot
plt.figure(figsize=(12, 6))
sns.violinplot(
    data=gps.dropna(subset=["time_slot"]),
    x="day_name",
    y="time_slot",
    order=DAY_ORDER,
    inner="quartile",
    cut=0
)
plt.ylim(0, 95)
plt.title("GPS: 不同星期的时间片分布（15分钟粒度，0-95）")
plt.xlabel("星期")
plt.ylabel("time_slot (0-95)")
plt.tight_layout()
plt.savefig(OUT_DIR / "gps_time_slot_violin_by_day.png", dpi=300)
plt.close()

# ETC 提琴图：使用 explode 后的主线路段记录的 time_slot
plt.figure(figsize=(12, 6))
sns.violinplot(
    data=etc_exploded.dropna(subset=["time_slot"]),
    x="day_name",
    y="time_slot",
    order=DAY_ORDER,
    inner="quartile",
    cut=0
)
plt.ylim(0, 95)
plt.title("ETC: 不同星期的时间片分布（15分钟粒度，0-95）")
plt.xlabel("星期")
plt.ylabel("time_slot (0-95)")
plt.tight_layout()
plt.savefig(OUT_DIR / "etc_time_slot_violin_by_day.png", dpi=300)
plt.close()


# =========================================================
# 4. GPS 速度分布直方图
# 横轴：速度（1-120 km/h，分为120组），纵轴：频率
# =========================================================

gps_speeds = gps["SPEED"].dropna()
gps_speeds = gps_speeds[(gps_speeds > 0) & (gps_speeds <= 120)]
bins_60 = np.linspace(0.5, 120.5, 60)

plt.figure(figsize=(10, 5))
plt.hist(gps_speeds, bins=bins_60, color="orange", edgecolor="darkorange")
plt.title("GPS 速度分布直方图")
plt.xlabel("速度 km/h")
plt.ylabel("频率")
plt.xlim(1, 120)
plt.tight_layout()
plt.savefig(OUT_DIR / "gps_speed_distribution_histogram.png", dpi=300)
plt.close()


# =========================================================
# 5. ETC 速度分布直方图
# 计算速度后，横轴：速度（1-120 km/h，分为120组），纵轴：频率
# =========================================================

etc_speeds = etc["speed_kmh"].dropna()
etc_speeds = etc_speeds[(etc_speeds > 0) & (etc_speeds <= 120)]

plt.figure(figsize=(10, 5))
plt.hist(etc_speeds, bins=bins_60, color="lightskyblue", edgecolor="darkblue")
plt.title("ETC 速度分布直方图")
plt.xlabel("速度 km/h")
plt.ylabel("频率")
plt.xlim(1, 120)
plt.tight_layout()
plt.savefig(OUT_DIR / "etc_speed_distribution_histogram.png", dpi=300)
plt.close()


# =========================================================
# 6. GPS 速度二维联合分布：2 × 2（工作日/周末 × 南向/北向）
# x: time_slot (0–95 分为24组)
# y: speed (0–120 分为24组)
# z: 频率
# =========================================================

gps_joint = gps[
    (gps["SPEED"].notna()) &
    (gps["SPEED"] >= 0) &
    (gps["SPEED"] <= 120) &
    (gps["time_slot"].between(0, 95)) &
    (gps["direction_group"].notna())
].copy()

gps_joint["day_type"] = np.where(
    gps_joint["DAYOFWEEK"].isin([1, 2, 3, 4, 5]),
    "weekday",
    "weekend"
)

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)

plot_defs = [
    ("weekday", "northbound", axes[0, 0]),
    ("weekday", "southbound", axes[0, 1]),
    ("weekend", "northbound", axes[1, 0]),
    ("weekend", "southbound", axes[1, 1]),
]

for day_type, direction, ax in plot_defs:
    sub = gps_joint[
        (gps_joint["day_type"] == day_type) &
        (gps_joint["direction_group"] == direction)
    ]

    h = ax.hist2d(
        sub["time_slot"],
        sub["SPEED"],
        bins=[24, 24],
        range=[[0, 96], [0, 120]],
        cmap="YlOrRd"
    )

    ax.set_box_aspect(1)
    
    # 【关键修改2】每个子图画一个颜色条，简单一句就行
    # 默认就会自动放在右侧，并自动调整子图大小来容纳颜色条
    plt.colorbar(h[3], ax=ax)

    ax.set_title(f"{day_type} - {direction}")
    ax.set_xlabel("time_slot (分为24组)")
    ax.set_ylabel("speed km/h (分为24组)")

# 删掉原来外面的那句 fig.colorbar(...)
plt.suptitle("GPS 速度二维联合分布", y=1.02)
plt.tight_layout()
plt.savefig(OUT_DIR / "gps_speed_2d_joint_distribution.png", dpi=300)
plt.close()


# =========================================================
# 7. ETC 速度二维联合分布：2 × 2（工作日/周末 × 南向/北向）
# x: time_slot (0–95 分为24组)
# y: speed (0–120 分为24组)
# z: 频率
# =========================================================

etc_joint = etc[
    (etc["speed_kmh"].notna()) &
    (etc["speed_kmh"] >= 0) &
    (etc["speed_kmh"] <= 120) &
    (etc["time_slot"].between(0, 95)) &
    (etc["direction_group"].notna())
].copy()

etc_joint["day_type"] = np.where(
    etc_joint["DAYOFWEEK"].isin([1, 2, 3, 4, 5]),
    "weekday",
    "weekend"
)

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)

plot_defs = [
    ("weekday", "northbound", axes[0, 0]),
    ("weekday", "southbound", axes[0, 1]),
    ("weekend", "northbound", axes[1, 0]),
    ("weekend", "southbound", axes[1, 1]),
]

for day_type, direction, ax in plot_defs:
    sub = etc_joint[
        (etc_joint["day_type"] == day_type) &
        (etc_joint["direction_group"] == direction)
    ]

    h = ax.hist2d(
        sub["time_slot"],
        sub["speed_kmh"],
        bins=[24, 24],
        range=[[0, 96], [0, 120]],
        cmap="YlGnBu"
    )

    ax.set_box_aspect(1)
    plt.colorbar(h[3], ax=ax)

    ax.set_title(f"{day_type} - {direction}")
    ax.set_xlabel("time_slot (分为24组)")
    ax.set_ylabel("speed km/h (分为24组)")

plt.suptitle("ETC 速度二维联合分布", y=1.02)
plt.tight_layout()
plt.savefig(OUT_DIR / "etc_speed_2d_joint_distribution.png", dpi=300)
plt.close()


# =========================================================
# 输出基础统计表，方便写报告
# =========================================================

summary = {
    "gps_records": len(gps),
    "etc_records": len(etc),
    "gps_speed_missing": int(gps["SPEED"].isna().sum()),
    "etc_speed_missing": int(etc["speed_kmh"].isna().sum()),
    "gps_speed_q01": gps["SPEED"].quantile(0.01),
    "gps_speed_q99": gps["SPEED"].quantile(0.99),
    "etc_speed_q01": etc["speed_kmh"].quantile(0.01),
    "etc_speed_q99": etc["speed_kmh"].quantile(0.99),
}

pd.Series(summary).to_csv(OUT_DIR / "basic_summary.csv", encoding="utf-8-sig")

print("Done. Figures and summary saved to:", OUT_DIR)