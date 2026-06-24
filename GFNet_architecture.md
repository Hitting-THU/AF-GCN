# GFNet 模型架构详细说明

> **用途**：本文档描述广州机场高速行程时间预测模型 **GFNet（Gated Fusion Network，门控融合网络）** 的完整结构、张量维度、设计细节与训练配置，可直接作为画图模型（架构图 / 流程图）的 Prompt 输入。

---

## 1. 模型定位与研究背景

### 1.1 任务定义

- **研究对象**：广州机场高速公路（南线），按收费站相邻区间划分为 **28 个路段节点**
- **预测目标**：每个路段在 **下一 15 分钟时间片** 内的 **平均行程时间**（单位：秒）
- **输入**：过去 **12 个时间片**（共 3 小时）的多源交通观测 + 路网图结构 + 时间/星期上下文 + 节点静态属性
- **输出**：28 个节点各自的 ETC 行程时间预测值（秒）

### 1.2 核心设计思想

GFNet 面向 **GPS（覆盖广、噪声大）** 与 **ETC（精度高、稀疏）** 两类异构数据源，采用以下原则：

1. **不在原始数据层强行对齐** — GPS 与 ETC 各自独立编码，保留语义差异
2. **在表示层（embedding）融合** — 通过 Attention 自适应加权合并双分支隐状态
3. **显式处理缺失观测** — Mask-aware GRU 将观测 mask 作为额外输入通道
4. **空间传播可控** — 门控 GCN 以残差形式引入邻域信息，初始门控值较小，避免图卷积过早主导

### 1.3 模型名称

- **简称**：GFNet
- **全称**：Gated Fusion Network（门控融合网络）
- **实现文件**：`train_gfnet.py`（类名 `GFNet`）

---

## 2. 输入数据规格

### 2.1 滑动窗口

| 符号 | 含义 | 默认值 |
|------|------|--------|
| `INPUT_LEN` (T) | 历史时间步数 | 12（每步 15 min，共 3 h） |
| `PRED_LEN` | 预测步数 | 1（下一时间片） |
| `N` | 路段节点数 | 28 |
| `SLOTS_PER_DAY` | 每天时间片数 | 96 |

### 2.2 动态特征张量

**GPS 输入 `X_gps`**：形状 `(B, T, N, F_gps)`，`F_gps = 16`

| 索引 | 特征名 | 说明 |
|------|--------|------|
| 0 | mean | 平均速度 (km/h) |
| 1 | median | 中位速度 |
| 2 | std | 速度标准差 |
| 3 | max | 最大速度 |
| 4 | min | 最小速度 |
| 5 | count | GPS 点数量（**用于构造 mask**） |
| 6–15 | hist_0 … hist_9 | 速度分布直方图（10  bin 占比） |

**ETC 输入 `X_etc`**：形状 `(B, T, N, F_etc)`，`F_etc = 14`

| 索引 | 特征名 | 说明 |
|------|--------|------|
| 0 | mean | 平均行程时间 (s) |
| 1 | median | 中位行程时间 |
| 2 | std | 标准差 |
| 3 | count | ETC 样本数（**用于构造 mask**） |
| 4–13 | hist_0 … hist_9 | 行程时间分布直方图 |

**监督标签 `Y`**：形状 `(B, 1, N, 1)`，ETC 路段级平均行程时间（秒）；无效位置为 NaN 或 ≤0。

### 2.3 上下文输入

| 输入 | 形状 | 说明 |
|------|------|------|
| `slot_ids` | `(B, T)` | 历史窗口内各时间片在一天中的索引，0–95 |
| `weekday_idx` | `(B,)` | 星期 Embedding 索引，0=周一 … 6=周日 |
| `A_hat` | `(N, N)` | 对称归一化邻接矩阵（路网图） |

### 2.4 路网图

- **节点**：28 个（主线 S0–S12、匝道 R0–R14），含类型 main/ramp、方向 northbound/southbound、长度 length_km
- **边**：主线连续段、匝道—主线接驳等拓扑边，存储于 `data/adj.npy`
- **归一化**：\(\hat{A} = D^{-1/2}(A + I)D^{-1/2}\)

### 2.5 节点静态特征（每节点 25 维，广播到所有时间步）

| 组件 | 维度 | 说明 |
|------|------|------|
| node_embed | 16 | 可学习节点 ID Embedding |
| type_embed | 4 | 节点类型 Embedding（main=0, ramp=1） |
| dir_embed | 4 | 方向 Embedding（northbound=0, southbound=1） |
| length_norm | 1 | 路段长度 / 最大长度 |

---

## 3. 总体架构（自左向右）

**画图约定**：整张结构图 **从左往右** 展开，画布 **宽:高 = 16:9**（横版）。原先「左 GPS / 右 ETC」的并列双流，在横版布局中改为 **上半 GPS / 下半 ETC** 两条并行编码带，二者在右侧汇入融合模块。

数据流（主方向 →）：**输入与共享编码（左）→ 上下双流 Mask-aware GRU（中左）→ Attention 融合 → 门控 GCN → ETC 预测头（右）**

```
┌────────────────────────────────────────────────────────────────────────────────────────────┐
│  GFNet 总体架构 · 横版 16:9 · 主数据流：左 ──────────────────────────────────────→ 右      │
└────────────────────────────────────────────────────────────────────────────────────────────┘

  【左：输入与共享上下文】              【中左：上下双流编码】           【右：融合→空间→输出】

  slot_ids, weekday_idx ──┐
  NodeStatic (25d)       ─┼──┐
                          │  │
  X_gps (B,T,N,16) ───────┼──┼──► ╔══════════════════════════════════╗
                          │  │    ║ 上半 · GPS 分支（浅蓝）            ║
                          │  └──► ║ TemporalContext + static + concat ║──► H_gps
                          │       ║ mask_gps → MaskAwareGRU (52→128)   ║    (B,N,128)
                          │       ╚══════════════════════════════════╝
                          │                    │
  X_etc (B,T,N,14) ───────┼──┐                 │
                          │  │                 │
                          └──┼──► ╔══════════════════════════════════╗
                             └──► ║ 下半 · ETC 分支（浅橙）            ║──► H_etc
                                  ║ 同上共享编码逻辑，49d + mask_etc  ║    (B,N,128)
                                  ║ → MaskAwareGRU (50→128)           ║
                                  ╚══════════════════════════════════╝
                                               │
                                               ▼
                         AttentionFusion ──► GatedGCN ◄── Â
                         α=σ(MLP([Hg;He]))      │              (N,N)
                         H=α·Hg+(1-α)·He       ▼
                                              Dropout → ETC Head → y_etc (B,1,N,1)
```

**布局对照**（便于从旧版竖图迁移）：

| 旧版（竖向、上→下） | 横版 16:9（左→右） |
|---------------------|-------------------|
| 左半 = GPS 分支 | **上半** = GPS 分支 |
| 右半 = ETC 分支 | **下半** = ETC 分支 |
| 上下堆叠 Fusion/GCN/Head | 置于 **右侧**，沿水平方向串联 |

---

## 4. 模块详细设计

### 4.1 TemporalContextEncoder（时间上下文编码器）

**功能**：为每个历史时间步生成周期性与星期特征。

**输入**：
- `slot_ids`: `(B, T)` — 时间片索引
- `weekday_idx`: `(B,)` — 星期索引

**输出**：`(B, T, 10)`

**计算**：
- 周期性时间编码：\(\text{angle} = 2\pi \cdot \text{slot\_id} / 96\)
  - `time_enc = [sin(angle), cos(angle)]`，维度 2
- 星期 Embedding：`Embedding(7, 8)`，广播到 `(B, T, 8)`
- 拼接：`[time_enc(2) ; weekday_emb(8)]` → **10 维**

**设计意图**：15 分钟粒度的日内周期 + 周周期，帮助模型区分早晚高峰与工作日/周末。

---

### 4.2 NodeStaticEncoder（节点静态编码器）

**功能**：将路段拓扑属性编码为可学习向量，对所有样本、所有时间步共享（按 batch 广播）。

**输出**：`(B, N, 25)`

**组成**：
```
static_i = [ Embed_node(i)[16] ;
             Embed_type(type_i)[4] ;
             Embed_dir(dir_i)[4] ;
             length_norm_i[1] ]
```

**设计意图**：主线/匝道、北行/南行、路段长度差异大，静态属性提供空间先验。

---

### 4.3 特征拼接与 Mask 构造

对 GPS / ETC 分支分别执行：

1. **拼接动态 + 上下文 + 静态**：
   - GPS: `51 = 16 + 10 + 25`
   - ETC: `49 = 14 + 10 + 25`
2. **观测 mask**（关键设计）：
   - `mask_gps = (count_gps > 0).float()`，形状 `(B, T, N, 1)`
   - `mask_etc = (count_etc > 0).float()`，形状 `(B, T, N, 1)`
3. mask 区分「无观测」与「真实零值」，避免 GRU 将缺失当作有效信号。

---

### 4.4 MaskAwareGRUEncoder（掩码感知 GRU 编码器）

**功能**：对每个节点独立地，用 GRU 聚合 12 步历史序列。

**输入**：
- `x`: `(B, T, N, F_in)` — 已拼接特征
- `mask`: `(B, T, N, 1)`

**内部**：
- 拼接 mask 通道：`inp = [x ; mask]` → GRU 输入维度 `F_in + 1`
- GPS 分支 GRU：`GRU(52 → 128, num_layers=1, batch_first=True)`
- ETC 分支 GRU：`GRU(50 → 128, num_layers=1, batch_first=True)`
- 重排：`(B, T, N, *) → (B*N, T, *)`，逐节点跑 GRU，取最后隐状态
- Dropout(0.2)

**输出**：`(B, N, 128)` — 每个节点一个 128 维时间聚合表示

**设计意图**：
- 节点级独立 GRU（非全局共享序列），适配「每路段一条时间线」
- mask 通道让 GRU 感知哪些时间片有真实观测

---

### 4.5 AttentionFusion（注意力融合层）

**功能**：自适应融合 GPS 与 ETC 双分支隐状态。

**输入**：`H_gps (B,N,128)`, `H_etc (B,N,128)`

**结构**：
```
concat = [H_gps ; H_etc]                    # (B, N, 256)
α = Sigmoid( Linear(ReLU(Linear(concat))) ) # (B, N, 128)，逐维门控
H = α ⊙ H_gps + (1 - α) ⊙ H_etc            # (B, N, 128)
```

**MLP 细节**：
- `Linear(256 → 128) → ReLU → Dropout(0.2) → Linear(128 → 128) → Sigmoid`

**输出**：融合隐状态 `H` 与融合权重 `α`（可用于可视化分析 GPS/ETC 贡献）

**设计意图**：不同路段、不同时段 GPS/ETC 可信度不同，Attention 比固定加权或简单 concat 更灵活。

---

### 4.6 GatedGCN（门控图卷积层）

**功能**：在融合表示上引入路网空间邻域信息，门控控制 GCN 贡献强度。

**输入**：
- `H`: `(B, N, 128)`
- `Â`: `(N, N)` 归一化邻接矩阵

**计算**：
```
msg = ReLU( Linear( Â @ H ) )     # 消息聚合，(B, N, 128)
gate = Sigmoid( Linear(H → 1) )  # 逐节点标量门控，(B, N, 1)
H' = H + gate ⊙ msg               # 残差更新
```

**初始化技巧**：`gate.bias` 初始化为 **-2.0**，使初始 `sigmoid(gate) ≈ 0.12`，GCN 影响从小开始，训练稳定。

**输出**：`(B, N, 128)`

**设计意图**：相邻路段交通状态相关；门控残差避免图卷积在训练初期破坏已学到的时序融合表示。

---

### 4.7 预测头

| 结构 | 输出 | 说明 |
|------|------|------|
| `Dropout(0.2) → Linear(128→1)` | `y_etc (B,1,N,1)` | ETC 路段平均行程时间（秒） |

---

## 5. 损失函数与训练策略

### 5.1 Masked MAE

\[
\mathcal{L} = \text{MAE}_{\text{masked}} = \frac{\sum | \hat{y}_{\text{etc}} - y | \cdot m}{\sum m + \epsilon}
\]

- 有效 mask：`Y > 0` 且非 NaN

### 5.2 ETC 样本可信度加权（训练时可选）

对 ETC 损失按输入窗口内 ETC 样本量加权：

\[
w = \min\left(1,\ \left(\frac{\text{count}}{c_0}\right)^{p}\right)
\]

| 超参 | 默认值 | 说明 |
|------|--------|------|
| `c0` | 30.0 | 可信度尺度 |
| `power` | 1.0 | 幂次 |
| `agg` | mean | 窗口内 count 聚合方式（last/mean/max） |
| `w_min` | 0.0 | 最小权重下限 |

**选模准则**：验证集 **无权重** Masked MAE 最小（避免验证指标与训练权重不一致）。

---

## 6. 超参数一览

### 6.1 模型结构超参

| 参数 | 值 | 说明 |
|------|-----|------|
| `HIDDEN_DIM` | 128 | GRU 隐层 / 融合 / GCN 维度 |
| `WEEKDAY_EMBED_DIM` | 8 | 星期 Embedding 维度 |
| `NODE_EMBED_DIM` | 16 | 节点 ID Embedding 维度 |
| `NODE_TYPE_EMBED_DIM` | 4 | 节点类型 Embedding |
| `NODE_DIR_EMBED_DIM` | 4 | 方向 Embedding |
| `DROPOUT` | 0.2 | GRU 后 / Fusion / GCN / Head |
| `USE_GCN` | True | 是否启用门控 GCN |

### 6.2 训练超参

| 参数 | 值 | 说明 |
|------|-----|------|
| `BATCH_SIZE` | 64 | 批大小 |
| `LR` | 5e-3 | Adam 初始学习率 |
| `EPOCHS` | 200 | 最大 epoch |
| `EARLY_STOPPING_PATIENCE` | 50 | 早停耐心 |
| `LR_SCHED_FACTOR` | 0.5 | 学习率衰减因子 |
| `LR_SCHED_PATIENCE` | 5 | 验证 loss  plateau 后衰减 |
| `LR_SCHED_MIN_LR` | 1e-6 | 最小学习率 |
| Optimizer | Adam | — |
| Scheduler | ReduceLROnPlateau | 监控 Val ETC MAE |

### 6.3 数据划分

| 子集 | 天数 | 用途 |
|------|------|------|
| train | 7 天（week2–week8，覆盖周一至周日） | 训练 |
| val | 1 天（week1-Sunday） | 选模 |
| test | 1 天（week9-Monday） | 最终评估 |

---

## 7. 张量维度速查表

| 阶段 | 张量 | 形状 |
|------|------|------|
| 输入 | X_gps | (B, 12, 28, 16) |
| 输入 | X_etc | (B, 12, 28, 14) |
| 输入 | slot_ids | (B, 12) |
| 输入 | weekday_idx | (B,) |
| 输入 | Â | (28, 28) |
| 上下文 | time+weekday ctx | (B, 12, 10) |
| 静态 | node static | (B, 28, 25) |
| 拼接后 | x_gps enriched | (B, 12, 28, 51) |
| 拼接后 | x_etc enriched | (B, 12, 28, 49) |
| GRU 输出 | H_gps, H_etc | (B, 28, 128) |
| 融合 | H, α | (B, 28, 128) |
| GCN 输出 | H' | (B, 28, 128) |
| 输出 | y_etc | (B, 1, 28, 1) |
| 标签 | Y | (B, 1, 28, 1) |

---

## 8. 架构图视觉风格建议（供画图模型参考）

### 8.1 推荐布局

- **画布比例**：**16:9 横版**（宽 > 高），整体 **从左往右** 画主数据流
- **双流位置**：GPS 分支在 **上半区**（蓝色系），ETC 分支在 **下半区**（橙色系）；两带 **水平并行** 向右延伸（对应旧版竖图中的「左 GPS / 右 ETC」并列关系）
- **阶段分区（左→右）**：
  1. **最左**：`X_gps`、`X_etc` 与共享的 TemporalContext / NodeStatic
  2. **中左**：上下两条 Mask-aware GRU 编码带 → `H_gps`、`H_etc`
  3. **中右**：Attention Fusion（黄）→ GatedGCN（绿）
  4. **最右**：ETC Head → `y_etc`
- **附加元素**：路网图 `Â` 以小型拓扑示意 **从下方或侧向** 连入 GatedGCN（勿挤占主水平流线）
- **箭头**：主干水平向右；共享模块向 **上、下两分支** 各引一条短竖线或斜线

### 8.2 模块形状与颜色编码

| 模块 | 建议形状 | 建议颜色 |
|------|----------|----------|
| 输入张量 | 圆角矩形 | 浅灰 |
| GPS 分支 | 圆角矩形 | 浅蓝 #E3F2FD |
| ETC 分支 | 圆角矩形 | 浅橙 #FFF3E0 |
| 共享编码器 | 圆角矩形 | 浅紫 #F3E5F5 |
| Attention Fusion | 菱形或六边形 | 黄色 #FFF9C4 |
| GatedGCN | 圆角矩形 + 小门控符号 σ | 浅绿 #E8F5E9 |
| 预测头 | 圆角矩形 | 深灰边框 |
| 预测输出 | 加粗边框 | 红色标注「Output」 |

### 8.3 需在图中标注的关键公式

1. Mask：`m = (count > 0)`
2. Fusion：`H = α·H_gps + (1-α)·H_etc`
3. GatedGCN：`H' = H + σ(gate)·GCN(H)`

### 8.4 需标注的维度（沿水平主箭头旁）

- 左：`(B,12,28,16)` / `(B,12,28,14)` → 中：GRU → `(B,28,128)` ×2 → 右：Fusion → GCN → `(B,1,28,1)`

---

## 9. 画图 Prompt 模板（可直接复制）

### 9.1 中文 Prompt（架构总图）

```
请绘制一张深度学习模型架构图，模型名为 GFNet（Gated Fusion Network，门控融合网络），
用于高速公路路段行程时间预测。风格：学术论文配图，白底，扁平化，清晰箭头，中文+英文标注。

【画布与主方向】
- 横版画布，宽:高 = 16:9
- 主数据流从左往右：输入 → 双流编码 → 融合 → GCN → 输出
- 勿采用自上而下的竖版布局

【最左 · 输入与共享模块】
X_gps、X_etc；共享 TemporalContext（sin/cos + 星期 Embedding，10 维）
与 NodeStatic（节点 ID+类型+方向+长度，25 维），向上下两分支各引一条连线。

【中左 · 上下双流编码（对应旧版左右并列）】
- 上半区 · GPS 分支（蓝色）：X_gps 拼接上下文与静态 → 51 维 + mask_gps(count>0)
  → Mask-aware GRU（52→128）→ H_gps (B×28×128)
- 下半区 · ETC 分支（橙色）：X_etc 拼接 → 49 维 + mask_etc
  → Mask-aware GRU（50→128）→ H_etc (B×28×128)

【中右 · 融合 - 黄色】
Attention Fusion：α = Sigmoid(MLP([H_gps; H_etc]))，H = α·H_gps + (1-α)·H_etc

【中右至最右 · 空间与输出 - 绿色/灰】
Gated GCN：H' = H + σ(gate)·ReLU(Linear(ÂH))，Â 为 28×28 路网邻接矩阵（可从下方接入）
→ Dropout → ETC Head → y_etc (B×1×28×1)，单位秒

图右下角小字注明：28 路段节点，12 步历史（15min/步），双源异构融合，Mask-aware 稀疏观测。
```

### 9.2 English Prompt (for international diagram tools)

```
Draw a clean academic neural network architecture diagram for "GFNet (Gated Fusion Network)"
for highway segment travel time prediction. White background, flat design.

Canvas: landscape 16:9 aspect ratio. Primary data flow LEFT → RIGHT (not top-down).

Far LEFT: inputs X_gps, X_etc; shared TemporalContext (sin/cos + weekday emb, 10-d)
and NodeStatic (25-d), with connectors splitting to upper and lower lanes.

MIDDLE-LEFT — two horizontal parallel encoder lanes (replaces old left/right side-by-side):
- UPPER lane (blue): GPS branch. X_gps + context + static → 51-d + mask → Mask-aware GRU (52→128) → H_gps.
- LOWER lane (orange): ETC branch. X_etc + context + static → 49-d + mask → Mask-aware GRU (50→128) → H_etc.

MIDDLE-RIGHT (yellow): Attention Fusion. α=Sigmoid(MLP([H_gps;H_etc])), H=α·H_gps+(1-α)·H_etc.

RIGHT (green): Gated GCN with adjacency Â (28×28), then ETC prediction head → travel time in seconds.
Attach Â from below the GCN block. Label tensor shapes on horizontal arrows.

Footer: 28 segments, 12-step history (15 min each), dual-source fusion, mask-aware sparse obs.
```

### 9.3 简化版 Prompt（单页 PPT 用）

```
简洁横版 GFNet 图（16:9，左→右）：上蓝 GPS、下橙 ETC 双流各经 Mask-GRU，
右侧 Attention 融合 → 门控 GCN（路网 Â 从下方接入）→ 行程时间输出。
配色蓝橙黄绿；标注 H=α·H_gps+(1-α)·H_etc、H'=H+gate·GCN(H)。适合 PPT 横屏。
```

---

## 10. Mermaid 源码（备用，部分画图工具可识别）

> 使用 `flowchart LR` 表示 **从左往右** 主数据流；GPS/ETC 子图在流程上 **上下叠放**（`direction TB` 仅用于子图内部）。

```mermaid
flowchart LR
    subgraph Input["Far Left · Inputs"]
        direction TB
        XG["X_gps"]
        XE["X_etc"]
        TC["TemporalContext"]
        NS["NodeStatic"]
    end

    subgraph Encoders["Middle · Upper/Lower Lanes"]
        direction TB
        subgraph GPS_Branch["Upper · GPS (blue)"]
            direction LR
            CG["concat 51d + mask"] --> GRUG["MaskAwareGRU 52→128"] --> HG["H_gps"]
        end
        subgraph ETC_Branch["Lower · ETC (orange)"]
            direction LR
            CE["concat 49d + mask"] --> GRUE["MaskAwareGRU 50→128"] --> HE["H_etc"]
        end
    end

    subgraph Output["Right · Fusion → GCN → Head"]
        direction LR
        AF["AttentionFusion"] --> GG["GatedGCN"] --> YE["ETC Head → y_etc"]
    end

    ADJ["Â adjacency"]

    XG --> CG
    XE --> CE
    TC --> CG
    TC --> CE
    NS --> CG
    NS --> CE
    HG --> AF
    HE --> AF
    ADJ --> GG
```

**导出为图片时**：建议画布设为 **1920×1080** 或同等 **16:9** 比例，避免 Mermaid 默认竖长排版。

---

## 11. 与其他模型的关系（可选背景）

| 模型 | 关系 |
|------|------|
| AFGCM (`train_afgcn.py`) | 前序版本：GCN+GRU+Attention，无 Mask GRU、无门控 GCN、无节点静态特征 |
| GFNet (`train_gfnet.py`) | **当前主模型**，在上述基础上增强稀疏处理与空间传播控制 |
| RF / LGBM / MLP | 表格基线，不使用图结构与序列建模 |

---

*文档版本：架构描述以 ETC 单任务训练为准（双流编码 + Attention 融合）；生成日期：2026-06-04。*
