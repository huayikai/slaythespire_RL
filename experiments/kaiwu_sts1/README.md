# 开悟注意力结构迁移到杀戮尖塔 1

从训练仓库根目录运行 `python -m experiments.kaiwu_sts1.train`。使用现有 `sts_rl` 环境和训练依赖，实验自行保存模型和日志。

## 模型

采用 AlphaDefect 的实体级注意力。玩家、手牌、怪物、药水、充能球、地图节点和当前选项各自作为独立输入。抽牌堆、弃牌堆、消耗堆、永久牌组和遗物分别池化。玩家和怪物使用 AlphaDefect 的状态和意图编码。地图节点额外融合地图 CNN 提取的邻域特征。

沿用开悟的目标查询思路。战斗与经营各自生成查询向量，与合法动作的候选向量做点积。候选向量使用注意力更新后的发起实体和目标实体，以及动作类型。

两类决策都使用当前观测。塔 1 的动作、目标和模型参数重新训练。训练复用同步 PPO、合法动作掩码、GAE 和断点机制。

## 奖励

以 AlphaDefect 公开仓库的 `tools/remote/ironclad/train_config.json` 为基准，采用该固定配置的奖励系数。

| 项目 | 奖励 |
| --- | ---: |
| 每上升一层 | +0.02 |
| 进入第二幕、第三幕 | +0.10、+0.50 |
| A20 第三幕第一场、第二场 Boss 获胜 | +1.50、+2.00 |
| 通关目标达成 | +2.00 |
| 弃掉且离开房间前未补充的每瓶药水 | −0.10 |

默认目标是通关前三幕。指定 `--final-act` 时，通关奖励在击败心脏时发放。全局训练按固定配置使用零血量塑形、零药水使用费用、零遗物和卡组塑形。未补充的弃药扣分按塔 1 的回地图或终局步骤结算。使用 `--practice-fraction 0.5` 可以启用战斗练习。练习胜负奖惩为 +1 / −1，另加净血量变化除以开战最大生命。Boss 胜利加 0.5，失败时最多按削减敌方血量加 0.5。战斗练习使用塔 1 已有的实战快照池。

## 开始训练

```bash
conda activate sts_env
CUDA_VISIBLE_DEVICES=2 python -m experiments.kaiwu_sts1.train \
  --device cuda --character ironclad --ascension 0 --seed 42 \
  --d-model 256 --layers 2 --heads 4 \
  --num-envs 64 --env-threads 8 --rollout-steps 256 --minibatch 512 \
  --out runs/a0_kaiwu_entity_d256_s42_5m --total-steps 5000000
```

训练输出包含 `config.json`、`metrics.jsonl`、`latest.pt` 和 TensorBoard 日志。`--total-steps` 按完整采样批次取整。实体级注意力从随机初始化开始。断点续训使用实体级版本的 `latest.pt`，指定更大的累计步数和新的输出目录。

```bash
CUDA_VISIBLE_DEVICES=2 python -m experiments.kaiwu_sts1.train --device cuda \
  --resume runs/a0_kaiwu_entity_d256_s42_5m/latest.pt \
  --out runs/a0_kaiwu_entity_d256_s42_10m --total-steps 10000000
```

## 本地检查

```bash
python -m experiments.kaiwu_sts1.test_rewards
python -m experiments.kaiwu_sts1.train --device cpu --num-envs 4 --env-threads 2 \
  --d-model 256 --rollout-steps 64 --minibatch 64 --max-episode-steps 32 --total-steps 512 \
  --practice-fraction 0.5 --action-preview --no-tensorboard --out .local-validation/kaiwu-smoke
```
