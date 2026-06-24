import argparse

import numpy as np
from collections import Counter

DEFAULT_INPUT_PATH = "dataset_full.npz"

# 思路2：train 覆盖 7 种 weekday；val 用 week1-Sunday；test 用 week9-Monday
TRAIN_DAYS = [
    "week2-Monday",
    "week3-Tuesday",
    "week4-Wednesday",
    "week5-Thursday",
    "week6-Friday",
    "week7-Saturday",
    "week8-Sunday",
]
VAL_DAYS = ["week1-Sunday"]
TEST_DAYS = ["week9-Monday"]

SPLIT_PLAN = {
    "train": TRAIN_DAYS,
    "val": VAL_DAYS,
    "test": TEST_DAYS,
}


def parse_weekday(day_key):
    return str(day_key).split("-", 1)[1]


def day_indices(days, day_list):
    day_to_idx = {str(day): i for i, day in enumerate(days)}
    missing = [day for day in day_list if day not in day_to_idx]
    if missing:
        raise ValueError(f"以下 day 不在数据集中: {missing}")
    return [day_to_idx[day] for day in day_list]


def summarize_split(name, indices, days):
    selected_days = [str(days[i]) for i in indices]
    weekday_counts = Counter(parse_weekday(day) for day in selected_days)
    print(f"{name} ({len(indices)} days): {selected_days}")
    print(f"  星期分布: {dict(weekday_counts)}")


def split_dataset(input_path=DEFAULT_INPUT_PATH, output_dir="."):
    data = np.load(input_path, allow_pickle=True)

    X_gps = data["X_gps"]
    X_etc = data["X_etc"]
    Y = data["Y"]
    days = data["days"]
    weekdays = data["weekdays"] if "weekdays" in data else None

    all_assigned = set(TRAIN_DAYS) | set(VAL_DAYS) | set(TEST_DAYS)
    all_available = {str(day) for day in days}
    if all_assigned != all_available:
        raise ValueError(
            "划分方案与数据集中的 days 不一致。\n"
            f"  缺少: {sorted(all_available - all_assigned)}\n"
            f"  多余: {sorted(all_assigned - all_available)}"
        )

    print(f"输入: {input_path}")
    print("train 覆盖 7 种 weekday，val/test 使用重复 weekday 的另一周\n")

    for name, day_list in SPLIT_PLAN.items():
        indices = np.array(day_indices(days, day_list), dtype=int)
        payload = {
            "X_gps": X_gps[indices],
            "X_etc": X_etc[indices],
            "Y": Y[indices],
            "days": days[indices],
            "day_indices": indices,
        }
        if weekdays is not None:
            payload["weekdays"] = weekdays[indices]
        if "feature_mode" in data:
            payload["feature_mode"] = data["feature_mode"]
        if "gps_feature_cols" in data:
            payload["gps_feature_cols"] = data["gps_feature_cols"]
        if "etc_feature_cols" in data:
            payload["etc_feature_cols"] = data["etc_feature_cols"]

        out_path = f"{output_dir.rstrip('/')}/{name}.npz"
        np.savez(out_path, **payload)
        summarize_split(name, indices, days)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按固定 day 列表切分 train/val/test")
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="全量数据集 npz")
    parser.add_argument("--output-dir", default=".", help="输出目录")
    args = parser.parse_args()
    split_dataset(input_path=args.input, output_dir=args.output_dir)
