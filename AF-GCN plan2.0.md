# AFGCM（Attention-based Fusion GCN + GRU）完整实现方案

---

# 一、模型总体思路

本模型旨在在尽可能保留 GPS 与 ETC 数据原始语义的前提下，实现多源交通数据融合预测。

核心思想：

1. GPS 与 ETC 不在原始层强行对齐
2. 各自独立编码（保留各自特性）
3. 在“表示层（embedding）”进行对齐与融合
4. 使用 GCN 建模空间依赖
5. 使用 GRU 建模时间依赖
6. 使用 Attention 实现自适应融合

整体结构：

GPS → Spatial Encoder (GCN) → Temporal Encoder (GRU) → H_gps
ETC → 特征构造 + Spatial Encoder → Temporal Encoder → H_etc

H_gps, H_etc → Attention Fusion → H → Prediction

---

# 二、数据处理方案（核心部分）

---

## 2.1 GPS 数据处理（保留统计特征）

### 原始数据特点

* 点级数据（高频）
* 包含速度、位置、方向
* 噪声较多但覆盖广

---

### Step 1：映射到路段节点

GPS → node_id（S0–S12）

---

### Step 2：时间聚合（必须做）

对每个：

(day, time_slot, segment)

计算统计特征：

F_gps 包括：

* mean_speed
* median_speed
* std_speed
* point_count
* max_speed
* min_speed

---

### Step 3：构造输入张量

X_gps:

(B, T, N, F_gps)

说明：

* T = 时间窗口（如12）
* N = 路段数
* F_gps ≈ 5~8

---

### 可选增强（建议）

* 加入时间特征：

  * time_of_day（sin/cos）
  * day_of_week

---

## 2.2 ETC 数据处理（关键修改）

### 原始数据特点

* 路径级数据（非点级）
* 高精度（接近真实行程时间）
* 稀疏

---

## 方案：基于行程时间的路段分配（替代路径编码）

---

### Step 1：路径构建

已有：

nodes = ['R4', 'S4', 'S5', 'S6', 'R7']

---

### Step 2：计算路径特征

每条ETC记录：

* total_travel_time
* total_length（路径总长度）

---

### Step 3：按长度分配行程时间（核心修改）

对于路径中的每个 segment_i：

travel_time_i = total_travel_time × (length_i / total_length)

将该时间分配给对应 segment

---

### Step 4：时间对齐

将ETC记录分配到：

exit_time 所属 time_slot

---

### Step 5：构造路段级特征

对每个：

(day, time_slot, segment)

统计：

F_etc 包括：

* mean_travel_time
* median_travel_time
* std_travel_time
* sample_count

---

### Step 6：构造输入张量

X_etc:

(B, T, N, F_etc)

---

###2.3 数据格式（建模用）

每个数据集 `.npz` 包含：

X_gps: (D, T, N, 6)
X_etc: (D, T, N, 4)
Y:     (D, T, N, 1)

含义：

- D：天数（样本数）
- T：96（15min时间片）
- N：路段节点数（S + R）
- Y：该时间片该路段平均通行时间（秒）

特征：

X_gps[..., :] = [mean, median, std, max, min, count]（速度）
X_etc[..., :] = [mean, median, std, count]（通行时间）

---

# 三、标签构造

---

## 3.1 预测目标定义

模型预测目标为：

每个 (day, time_slot, segment) 的真实行程时间：

Y ∈ R^(B, T, N, 1)

---

## 3.2 标签构造方法

### 主来源：ETC 数据

使用经过“按长度分配”的 ETC 路段行程时间：

对每个：

(day, time_slot, segment)

计算：

* mean_travel_time（作为监督标签 Y）

---

### 辅助来源：GPS 数据

利用 GPS 速度估算行程时间：

travel_time ≈ segment_length / mean_speed

用于：

* 数据补全（ETC缺失时）
* 特征增强（不作为主标签）

---

### 3.3 缺失处理策略

当 ETC 在某些 (day, time_slot, segment) 不存在时：

* 可使用 GPS 估计值填充
  或
* 进行 mask（训练时忽略）

---

# 四、图结构（GCN）

---

## 4.1 邻接矩阵

A: (N, N)

使用：路网拓扑连接；南北对称主线路段弱连接（邻接矩阵值为0.1）

---

## 4.2 归一化

A_hat = D^{-1/2} (A + I) D^{-1/2}

---

# 五、模型结构

---

## 5.1 Spatial Encoder（GCN）

分别处理 GPS / ETC：

H_gps_spatial = GCN(X_gps, A_hat)
H_etc_spatial = GCN(X_etc, A_hat)

---

## 5.2 Temporal Encoder（GRU）

输入：

(B, T, N, D)

reshape：

(B*N, T, D)

GRU：

H_gps_temp = GRU(H_gps_spatial)
H_etc_temp = GRU(H_etc_spatial)

再 reshape 回：

(B, T, N, D)

---

## 5.3 Attention Fusion

H = concat(H_gps, H_etc)

α = sigmoid(MLP(H))

融合：

H_fused = α * H_gps + (1 - α) * H_etc

---

## 5.4 Prediction

Y_hat = Linear(H_fused)

输出：

(B, T_out, N, 1)

---

# 六、训练设计

---

## Loss

MAE（推荐）：

Loss = |Y_hat - Y|

---

## 数据划分

统一 index：

train / val / test

GPS 与 ETC 必须共享 index

---

# 七、实验设计

---

## 对比模型

初步计划设置以下模型，另外考虑建立只含ETC的模型进行对比：

| 模型          | 作用             |
| ------------- | ---------------- |
| Random Forest | 非线性表格模型   |
| LightGBM      | 强表格模型       |
| MLP           | 深度学习非图模型 |
| AF-GCN        | 本文主模型       |
