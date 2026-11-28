# 杀戮尖塔 1 · 实体策略 PPO

使用已编译的 `slaythespire_env` 批量环境。训练入口有 `entity` 和 `mlp` 两种策略，共用采样、动作掩码、优势估计、奖励和评估。`entity` 参考 AlphaDefect 的实体注意力编码、逐候选打分及战斗内外分头，按杀戮尖塔 1 的公开观测和合法动作编号重新实现。两种模型都从随机权重开始。

## 服务器启动

将本目录传到服务器，在此前构建并验证过 `slaythespire_env` 的 Conda 环境里运行。环境构建脚本会注册 `sts_rl` 的导入路径；需要手动指定时，设置 `PYTHONPATH` 指向环境仓库的 `bindings` 目录。

```bash
conda activate sts_env
cd ~/slaythespire_RL
python -c 'from sts_rl import native; print(native.OBS_VERSION, native.N_ACTIONS)'
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python -c 'from sts1_ppo.train import resolve_device; print(resolve_device("auto"))'
```

第一条检查应输出 `3 146`。服务器已有可用的 CUDA 版 PyTorch 时，满足最低版本的安装会保留现有版本。`--device auto` 实测 CUDA 能执行后选用 GPU，否则使用 CPU。正式训练可显式传 `--device cuda`，在 GPU 不可用时尽早报错。所有 `--out` 目录需要是新目录。

## 先跑两次更新

```bash
python -m sts1_ppo.verify
python -m sts1_ppo.train --out runs/smoke --device cpu \
  --num-envs 4 --env-threads 1 --rollout-steps 32 --total-steps 256 \
  --d-model 32 --layers 1 --minibatch 32 --epochs 2 \
  --max-episode-steps 40 --eval-episodes 4
python -m sts1_ppo.evaluate runs/smoke/latest.pt --device cpu --episodes 4
```

短练习刻意将一局限制在 40 步，以触发截断和自动重置。胜率通常为零，检查训练指标有限、胜负与截断有区分、检查点可读即可。

## A0 对照与评估

```bash
python -m sts1_ppo.train --model entity --seed 42 --total-steps 5000000 --out runs/a0_entity_s42
python -m sts1_ppo.train --model mlp    --seed 42 --total-steps 5000000 --out runs/a0_mlp_s42
python -m sts1_ppo.evaluate runs/a0_entity_s42/latest.pt --episodes 100 --seed 202601
python -m sts1_ppo.evaluate runs/a0_mlp_s42/latest.pt --episodes 100 --seed 202601
```

默认铁甲战士 A0、可进入第四幕。两组对照用相同的 `--seed`、`--eval-seed`、`--num-envs` 和环境设置。正式比较可换几组训练种子。其他常用参数见 `python -m sts1_ppo.train --help`，例如 `--ascension 20`、`--reward '{"floor":0.01}'`、`--env-threads 8`、`--no-content-prior`。按整批更新，实际采样步数向上取整到 `num_envs × rollout_steps` 的倍数。

每次训练保存 `config.json`、`metrics.jsonl`、`latest.pt` 和 `tensorboard/` 事件文件。独立评估可用 `--ascension 20` 检查策略在更高难度上的表现。

## TensorBoard

在服务器上的项目目录运行，`runs` 下的不同实验可以放在同一张图上比较。

```bash
tensorboard --logdir runs --host 127.0.0.1 --port 6006
```

在本地另开终端转发端口，之后在浏览器打开 `http://localhost:6006`。

```bash
ssh -N -L 6006:127.0.0.1:6006 用户名@服务器地址
```

曲线横轴是累计环境步数。`train` 统计最近 100 局已结束的采样对局，`eval` 统计每次固定种子的贪心评估，默认每 50 次更新评估 32 局。通过率以该组全部结束局为分母，包含截断局，另记 `truncation_rate`。

| 曲线 | 含义 |
| --- | --- |
| `act1_clear_rate`、`act2_clear_rate`、`act3_clear_rate` | 第一、二、三幕累计通过率。在 A20 第三幕需打赢双 Boss。 |
| `act1_boss_reach_rate` 至 `act3_boss_reach_rate` | 到达各幕 Boss 战的比例。 |
| `final_clear_rate`、`heart_win_rate`、`act4_reach_rate` | 默认终局通过指击败心脏，`--no-final-act` 时以打通第三幕为终局。`win_rate` 是环境结局给出的胜率。 |
| `mean_floor`、`median_floor`、`p90_floor`、`max_floor` | 每局结束时到达楼层的均值、中位数、第 90 百分位和最大值。 |
| `episodes`、`mean_return`、`mean_length` | 统计局数、平均回报、平均决策步数。 |
| `ppo/*`、`speed/*` | 总损失、策略损失、价值损失、熵、近似 KL、裁剪比例、梯度范数、解释方差、学习率和吞吐。 |

## 实现边界

- `model.py` 使用一代的公开字段、实体 ID 及 C++ 已公开的内容属性。抽牌堆使用环境现有的公开牌堆列表，模型忽略可能被测试模式复用为随机数计数器的观测列。地图选择读取候选房间、连边和整张公开地图。牌和药水有目标时引用敌人实体，选牌候选按环境提供的卡牌和公开选牌信息编码。
- `train.py` 使用同步裁剪 PPO 和逐步广义优势估计。终止的下一状态价值为零，截断从 `final_obs` 计算下一状态价值，二者均切断跨局递推。AlphaDefect 的战斗外优势链、课程、搜索、蒸馏和特权价值输入属于后续实验。
- 这是独立训练入口。它依赖你服务器已有的环境绑定，可与原有 PPO 脚本并行使用。当前检查点支持独立评估，恢复训练入口尚未实现。包内不需要二代项目或其权重。
