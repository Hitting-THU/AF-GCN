# GFNet 最优扫描配置：lr_3e-03

> 扫描序号 **[16/40]**，测试集表现优于对照表 MLP 的 MAE（18.52 s）

## 超参数

| 参数 | 值 |
|------|-----|
| 初始学习率 `--lr` | **3e-3**（默认 5e-3） |
| 随机种子 `--seed` | 42 |
| Batch size | 64 |
| GPS 辅任务权重 λ | 0.0 |
| 门控 GCN | 开启 |
| ETC 可信度权重 c0 / power / agg | 30.0 / 1.0 / mean |
| Early stopping patience | 50 |

## 训练结果

| 指标 | 值 |
|------|-----|
| 最优 epoch | **87** |
| 验证集 ETC MAE（选模） | **14.10 s** |
| Mean α（epoch 87） | 0.4672 |
| 训练时长 | ~32 s |

## 测试集指标（week9-Monday, n=2004）

| 指标 | 本配置 | 对照最好 | 是否超越 |
|------|--------|----------|----------|
| MAE | **18.31 s** | 18.52 s (MLP) | ✓ |
| RMSE | 35.19 s | 32.55 s (MLP) | ✗ |
| MAPE | 13.45 % | 13.44 % (GFNet 默认) | ≈（差 0.01%） |

## 文件位置

| 文件 | 路径 |
|------|------|
| 权重 checkpoint | `experiments/gfnet_sweep/checkpoints/lr_3e-03.pt` |
| **完整训练日志**（137 epoch，含逐 epoch Loss/α/LR） | `experiments/gfnet_sweep/logs/lr_3e-03_full_train.log` |
| 扫描摘要日志（仅首尾，无逐 epoch） | `experiments/gfnet_sweep/logs/lr_3e-03.log` |
| 扫描汇总 CSV | `experiments/gfnet_sweep/results.csv` |

## 复现命令

```bash
# 训练（完整日志）
python train_gfnet.py --lr=0.003 --seed=42 --batch_size=64 --etc_weight_c0=30 \
  --checkpoint=experiments/gfnet_sweep/checkpoints/lr_3e-03.pt \
  2>&1 | tee experiments/gfnet_sweep/logs/lr_3e-03_full_train.log

# 测试（需修改 test_gfnet.py 或手动指定 checkpoint）
```

## 训练曲线要点

- Epoch 1–10：Val MAE 从 132 s 快速降至 ~39 s
- Epoch 10–40：Val MAE 稳定在 15–19 s 区间
- Epoch 40：LR 首次衰减 3e-3 → 1.5e-3
- Epoch 87：Val MAE 达到最优 **14.0955 s**，α ≈ 0.467
- Epoch 137：Early stopping 触发（patience=50）
