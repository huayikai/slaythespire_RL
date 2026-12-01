# 开悟结构 v2（DAG 地图 + FiLM 多头 Query-Key）迁移到杀戮尖塔 1

从训练仓库根目录运行 `python -m experiments.kaiwu_sts1.train`。共用升级后的 `slaythespire_env`（`OBS_VERSION=5`、`ACTION_PREVIEW_VERSION=2`、防僵持 `loop_cut/stall_turns`）和 `sts1_ppo` 训练内核，便于与 `alphadefect` 跑公平的 A/B 对照。

## 模型结构（`KaiwuPolicy`）

- **实体编码与变长打包注意力**：默认 `d=256, layers=4, heads=4, FFN=4*d`，与 `AlphaDefectPolicy` 共用实体级状态/意图残差编码、5 个牌堆/遗物池化槽、预投影静态先验与变长打包注意力（`_attend_packed`）。
- **14 步反向有向图（DAG）地图编码**：用沿真实 3-bit 连边反向递推（row 14 → row 0）的 Mean + Max 聚合层与 8 维精确路线 DP 统计（最小/最大精英与篝火数、商店/事件数、燃烧精英可达性、距最近篝火步数）取代原 2D 欧氏 CNN。每个 `MAP_NODE` 候选直接带入 15 层完整前瞻向量，Transformer 端仅放 1 个当前地图摘要 token，彻底消除 105 节点 padding 膨胀。
- **FiLM 条件调制 + 多头 Query-Key 打分（方案 A）**：候选键由 `[source, target, action_kind + choice_action_kind + action_preview]` 编码后，经全局 `state` 生成的零初始化 FiLM $(\gamma, \beta)$ 条件调制；再与 `query(state)` 按 `score_heads=8` 拆分为多头缩放点积，由状态动态门控 `gate(state)` 加权输出动作 logits。

## 奖励与课程（与非 `kaiwu` 版对齐）

- 直接复用 `RewardConfig.alphadefect(act1_boss=0.5, heart=2.0)`：每层 `+0.02`，一幕 Boss `+0.5`（稳过 ~90% 后可 `--init-from` 切到 `--act1-boss-reward 0.1`），二幕 Boss `+0.5`，三幕 Boss `+1.5`（A20 第二 Boss `+2.0`），通关 `+2.0`，**无战损罚、无弃药罚**；默认 `--no-final-act` 主攻三幕。
- 默认开启 `--practice-fraction 0.5`、`--practice-boss-fraction 0.20`、`--practice-act-weights 0.35 0.55 0.10 0`（对齐原版从零起训比例），练习奖励为胜/负 `+1 / -1` + 终局净血量变化率 + Boss 胜 `+0.5` / 败最多 `+0.5` 削血分。
- 默认开启 `--action-preview`、`--dual-gae`、`--gamma 1.0`、`--fight-end-center`、`--loop-cut`、`--stall-turns 8`、`--eval-stall-turns 20`、`--optimizer muon`、`--ema-decay 0.999`、`--bf16` 及周期固定种子 EMA 评测。

## 服务器训练示例

```bash
conda activate sts_env
CUDA_VISIBLE_DEVICES=0 python -m experiments.kaiwu_sts1.train \
  --device cuda --character ironclad --ascension 0 --no-final-act --seed 42 \
  --d-model 256 --layers 4 --heads 4 --score-heads 8 \
  --num-envs 128 --env-threads 8 --rollout-steps 256 --minibatch 2048 --epochs 2 \
  --optimizer muon --lr 3e-4 --muon-lr 6e-4 --ema-decay 0.999 --bf16 \
  --practice-fraction 0.5 --practice-boss-fraction 0.20 --practice-act-weights 0.35 0.55 0.10 0 \
  --save-every 50 --eval-every 100 --eval-episodes 256 --eval-seed 200001 \
  --out runs/a0_kaiwu_dag_film_qk_s42_100m --total-steps 100000000
```

断点续训与切换阶段：

```bash
# 同阶段续训
CUDA_VISIBLE_DEVICES=0 python -m experiments.kaiwu_sts1.train --device cuda \
  --resume runs/a0_kaiwu_dag_film_qk_s42_100m/latest.pt \
  --out runs/a0_kaiwu_dag_film_qk_s42_200m --total-steps 200000000

# 稳过一幕后切阶段（降一幕 Boss 奖励、加重二三幕 Boss 练习、走降噪阶梯）
CUDA_VISIBLE_DEVICES=0 python -m experiments.kaiwu_sts1.train --device cuda \
  --init-from runs/a0_kaiwu_dag_film_qk_s42_100m/latest.pt \
  --act1-boss-reward 0.1 --practice-boss-fraction 0.30 --practice-act-weights 0.20 0.40 0.40 0 \
  --lr 1.5e-4 --muon-lr 3e-4 --grad-accum 2 \
  --out runs/a0_kaiwu_stage2 --total-steps 100000000
```

## 本地检查

```bash
python -m experiments.kaiwu_sts1.test_rewards
python -m experiments.kaiwu_sts1.train --device cpu --no-tensorboard \
  --num-envs 4 --env-threads 2 --d-model 64 --layers 2 --heads 4 --score-heads 8 \
  --rollout-steps 32 --minibatch 32 --max-episode-steps 60 --total-steps 256 \
  --eval-every 2 --eval-episodes 4 --out .local-validation/kaiwu-smoke
```
