import os
import numpy as np
import pandas as pd


OUT_DIR = "data"
os.makedirs(OUT_DIR, exist_ok=True)


# =========================
# 1. 节点信息
# =========================

nodes = [
    # 北行主线
    ("S0", "main", "northbound", "三元里", "白云新城", 2.212),
    ("S1", "main", "northbound", "白云新城", "新市", 0.694),
    ("S2", "main", "northbound", "新市", "黄石南", 1.961),
    ("S3", "main", "northbound", "黄石南", "黄石北", 1.700),
    ("S4", "main", "northbound", "黄石北", "平沙", 3.150),
    ("S5", "main", "northbound", "平沙", "蚌湖", 7.400),
    ("S6", "main", "northbound", "蚌湖", "机场", 4.260),

    # 南行主线
    ("S7", "main", "southbound", "机场", "蚌湖", 4.260),
    ("S8", "main", "southbound", "蚌湖", "平沙", 7.400),
    ("S9", "main", "southbound", "平沙", "黄石北", 3.150),
    ("S10", "main", "southbound", "黄石北", "黄石南", 1.700),
    ("S11", "main", "southbound", "黄石南", "新市", 1.961),
    ("S12", "main", "southbound", "新市", "三元里", 2.908),

    # 北行匝道
    ("R0", "ramp", "northbound", "三元里", "三元里", 0.000),
    ("R1", "ramp", "northbound", "白云新城", "白云新城", 0.354),
    ("R2", "ramp", "northbound", "新市", "新市", 0.376),
    ("R3", "ramp", "northbound", "黄石南", "黄石南", 0.316),
    ("R4", "ramp", "northbound", "黄石北", "黄石北", 0.362),
    ("R5", "ramp", "northbound", "平沙", "平沙", 0.624),
    ("R6", "ramp", "northbound", "蚌湖", "蚌湖", 1.106),
    ("R7", "ramp", "northbound", "机场", "机场", 0.000),

    # 南行匝道
    ("R8", "ramp", "southbound", "三元里", "三元里", 0.000),
    ("R9", "ramp", "southbound", "新市", "新市", 0.376),
    ("R10", "ramp", "southbound", "黄石南", "黄石南", 0.316),
    ("R11", "ramp", "southbound", "黄石北", "黄石北", 0.362),
    ("R12", "ramp", "southbound", "平沙", "平沙", 0.624),
    ("R13", "ramp", "southbound", "蚌湖", "蚌湖", 1.106),
    ("R14", "ramp", "southbound", "机场", "机场", 0.000),
]

node_df = pd.DataFrame(
    nodes,
    columns=[
        "node_id",
        "node_type",
        "direction",
        "from_station",
        "to_station",
        "length_km"
    ]
)

node_df["node_index"] = range(len(node_df))

node_to_idx = dict(zip(node_df["node_id"], node_df["node_index"]))


# =========================
# 2. 强连接边：真实拓扑邻接
# =========================

strong_edges = [
    # 北行主线连续关系
    ("S0", "S1", 1.0, "main_continuity"),
    ("S1", "S2", 1.0, "main_continuity"),
    ("S2", "S3", 1.0, "main_continuity"),
    ("S3", "S4", 1.0, "main_continuity"),
    ("S4", "S5", 1.0, "main_continuity"),
    ("S5", "S6", 1.0, "main_continuity"),

    # 南行主线连续关系
    ("S7", "S8", 1.0, "main_continuity"),
    ("S8", "S9", 1.0, "main_continuity"),
    ("S9", "S10", 1.0, "main_continuity"),
    ("S10", "S11", 1.0, "main_continuity"),
    ("S11", "S12", 1.0, "main_continuity"),

    # 北行匝道与主线
    ("R0", "S0", 1.0, "ramp_main"),
    ("S0", "R0", 1.0, "main_ramp"),
    ("R1", "S1", 1.0, "ramp_main"),
    ("S1", "R1", 1.0, "main_ramp"),
    ("R2", "S2", 1.0, "ramp_main"),
    ("S2", "R2", 1.0, "main_ramp"),
    ("R3", "S3", 1.0, "ramp_main"),
    ("S3", "R3", 1.0, "main_ramp"),
    ("R4", "S4", 1.0, "ramp_main"),
    ("S4", "R4", 1.0, "main_ramp"),
    ("R5", "S5", 1.0, "ramp_main"),
    ("S5", "R5", 1.0, "main_ramp"),
    ("R6", "S6", 1.0, "ramp_main"),
    ("S6", "R6", 1.0, "main_ramp"),
    ("R7", "S6", 1.0, "ramp_main"),
    ("S6", "R7", 1.0, "main_ramp"),

    # 南行匝道与主线
    ("R8", "S12", 1.0, "ramp_main"),
    ("S12", "R8", 1.0, "main_ramp"),
    ("R9", "S11", 1.0, "ramp_main"),
    ("S11", "R9", 1.0, "main_ramp"),
    ("R10", "S10", 1.0, "ramp_main"),
    ("S10", "R10", 1.0, "main_ramp"),
    ("R11", "S9", 1.0, "ramp_main"),
    ("S9", "R11", 1.0, "main_ramp"),
    ("R12", "S8", 1.0, "ramp_main"),
    ("S8", "R12", 1.0, "main_ramp"),
    ("R13", "S7", 1.0, "ramp_main"),
    ("S7", "R13", 1.0, "main_ramp"),
    ("R14", "S7", 1.0, "ramp_main"),
    ("S7", "R14", 1.0, "main_ramp"),
]


# =========================
# 3. 弱连接边：南北对称主线路段
# =========================
# 注意：
# S0/S1 北行在南行中被合并为 S12，
# 因此这里让 S0-S12、S1-S12 都建立弱邻接。

weak_edges = [
    ("S0", "S12", 0.1, "opposite_direction_weak"),
    ("S12", "S0", 0.1, "opposite_direction_weak"),

    ("S1", "S12", 0.1, "opposite_direction_weak"),
    ("S12", "S1", 0.1, "opposite_direction_weak"),

    ("S2", "S11", 0.1, "opposite_direction_weak"),
    ("S11", "S2", 0.1, "opposite_direction_weak"),

    ("S3", "S10", 0.1, "opposite_direction_weak"),
    ("S10", "S3", 0.1, "opposite_direction_weak"),

    ("S4", "S9", 0.1, "opposite_direction_weak"),
    ("S9", "S4", 0.1, "opposite_direction_weak"),

    ("S5", "S8", 0.1, "opposite_direction_weak"),
    ("S8", "S5", 0.1, "opposite_direction_weak"),

    ("S6", "S7", 0.1, "opposite_direction_weak"),
    ("S7", "S6", 0.1, "opposite_direction_weak"),
]

all_edges = strong_edges + weak_edges

# all_edges = strong_edges

# =========================
# 4. 生成邻接矩阵
# =========================

N = len(node_df)
A = np.zeros((N, N), dtype=np.float32)

edge_rows = []

for from_node, to_node, weight, edge_type in all_edges:
    i = node_to_idx[from_node]
    j = node_to_idx[to_node]

    A[i, j] = weight

    edge_rows.append({
        "from_node": from_node,
        "to_node": to_node,
        "from_index": i,
        "to_index": j,
        "weight": weight,
        "edge_type": edge_type
    })

edge_df = pd.DataFrame(edge_rows)


# =========================
# 5. 保存文件
# =========================

node_df.to_csv(os.path.join(OUT_DIR, "node_info.csv"), index=False, encoding="utf-8-sig")
edge_df.to_csv(os.path.join(OUT_DIR, "edge_info.csv"), index=False, encoding="utf-8-sig")

np.save(os.path.join(OUT_DIR, "adj.npy"), A)

adj_df = pd.DataFrame(A, index=node_df["node_id"], columns=node_df["node_id"])
adj_df.to_csv(os.path.join(OUT_DIR, "adj.csv"), encoding="utf-8-sig")


print("图结构生成完成")
print("节点数 N =", N)
print("边数 =", len(edge_df))
print("邻接矩阵形状 =", A.shape)
print("文件已保存到 data/ 文件夹")