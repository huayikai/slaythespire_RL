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

第一条检查应输出 `4 146`。服务器已有可用的 CUDA 版 PyTorch 时，满足最低版本的安装会保留现有版本。`--device auto` 实测 CUDA 能执行后选用 GPU，否则使用 CPU。正式训练可显式传 `--device cuda`，在 GPU 不可用时尽早报错。所有 `--out` 目录需要是新目录。

## 先跑两次更新

```bash
python -m sts1_ppo.verify
python -m sts1_ppo.train --out runs/smoke --device cpu \
  --num-envs 4 --env-threads 1 --rollout-steps 32 --total-steps 256 \
  --d-model 32 --layers 1 --minibatch 32 --epochs 2 \
  --max-episode-steps 40 --eval-episodes 4
python -m sts1_ppo.evaluate runs/smoke/latest.pt --device cpu --episodes 4
```

### AlphaDefect 论文网络

新训练默认使用 `--model alphadefect`。按论文图 3 和附录 B，默认采用 6 层预归一化 Transformer、宽度 256、4 个注意力头、前馈宽度 1024，并使用五个牌堆／遗物池化槽、战斗与运营双头。铁甲战士使用论文对应版本的二次编码和 12 决策步候选预测头。原实体基线可通过 `--model entity` 指定。

先重新编译环境仓库，确认 `native.CRITIC_INPUT_VERSION == 3`。训练时价值头和战斗结果辅助头额外接收真实抽牌顺序、按敌人槽位记录的下一招、当前已生成的完整遭遇队列和 Boss、按环境存储顺序排列的五类遗物池，以及剩余事件候选池。下一招通过在战斗副本上结束当前回合得到。策略只读取公开观测。STS1 在进入下一幕时才生成该幕遭遇，并在进入问号房时抽事件。

跨采样批次的战斗结束后，前面批次的战斗帧补上胜负和剩余战损标签，用于战斗结果辅助训练。`ppo/delayed_outcome_samples` 记录本次更新补到的样本数。

战斗多选时，训练、评估和观战中的策略只可添加未选的牌，或在满足选牌条件时确认。原生环境仍提供选取、取消和确认，供原版回放使用。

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

## 断点续训

`latest.pt` 在每隔 `--save-every` 次 PPO 更新和训练结束时保存。用原实验的 `latest.pt` 启动续训，并给这一段指定一个新的输出目录：

```bash
CUDA_VISIBLE_DEVICES=1 python -m sts1_ppo.train --device cuda \
  --resume runs/a0_entity_s42/latest.pt \
  --out runs/a0_entity_s42_resume --total-steps 20000000
```

`--total-steps` 是当前训练阶段的累计目标。省略时沿用检查点中的目标，目标必须大于已保存步数。续训继承模型、环境和 PPO 参数，可调整设备、线程数、步数目标、保存频率、日志与评估设置。新目录中的日志接着记录原有步数和更新次数。

新版检查点恢复模型、Adam 优化器、随机数状态、累计对局数和最近 100 局统计。同一设备类型可恢复其采样随机数状态。续训时，环境使用由原训练种子和检查点步数派生的新种子，所有并行槽位从新对局开始。旧版检查点也可以续训，模型和计数接着走，优化器、随机数状态和对局统计会重新初始化。

## 从已有权重开始新阶段

课程学习需要调整难度、奖励或 PPO 参数时，用 `--init-from` 启动新阶段。例如把 A0 的策略迁移到 A1：

```bash
CUDA_VISIBLE_DEVICES=1 python -m sts1_ppo.train --device cuda \
  --init-from runs/a0_entity_s42_resume/latest.pt --ascension 1 \
  --out runs/a1_entity_s42 --total-steps 5000000
```

新阶段加载模型权重，优化器和步数从头开始。模型结构沿用源检查点，其他训练配置可以通过命令行覆盖。每个新阶段默认训练 100 万步。

## 公开动作预览和双时间尺度 GAE

两个功能默认关闭，可以独立开启。动作预览需要先在训练机器的 `slaythespire_env` 目录里用当前 Python 重新执行 `python scripts/build.py`。

```bash
CUDA_VISIBLE_DEVICES=1 python -m sts1_ppo.train --device cuda \
  --init-from runs/a0_entity_s42/latest.pt \
  --action-preview --dual-gae --gamma 1.0 \
  --out runs/a0_entity_preview_dual_gae --total-steps 20000000
```

- `--action-preview` 给实体策略的合法候选动作增加公开特征。支持四职业的基础打击和防御、部分常见铁甲战士攻击以及中和。特征包括单段直接伤害造成的目标掉血、该段伤害是否耗尽目标当前生命、牌面格挡，以及现在结束回合时可见攻击意图超过当前格挡的伤害。结束回合特征按当前状态计算，回合末触发、敌方行动顺序和随机效果会使实际掉血不同。无预览的候选带有不可用标记。
- `--dual-gae` 分开计算并归一化两类优势。战斗沿逐动作轨迹递推，在下一张地图或新战斗处切断递推并补上状态价值。局外在相邻局外决策间累加奖励，再按局外决策次数应用 `--macro-gae-lambda`。采样批次若切在战斗中间，就用批次末观测的价值估计补上余下收益。局外熵系数由 `--macro-entropy-coef` 控制，默认 0.05，战斗熵仍用 `--entropy-coef`。
- 启用新选项时，可以用 `--init-from` 加载旧权重。新增的动作预览投影从零初始化，新阶段会重新计算步数并重建优化器。之后用 `--resume` 恢复同一阶段时，自动继承两个开关。

上例用 `--gamma 1.0` 对齐 AlphaDefect 的战斗折扣设置。做单变量对照时，可以保持各组的 `--gamma` 相同，并用 `--macro-entropy-coef` 将局外熵系数设为与原实验相同的值。

## 进度奖励

`--progress-reward` 使用一套针对通关和资源回收的奖励。每前进一层奖励 0.01，一至三幕的精英胜利分别奖励 0.02 / 0.04 / 0.06，Boss 胜利分别奖励 0.10 / 0.20 / 0.30。A20 第三幕两个 Boss 各按第三幕计算。使用烟雾弹逃跑不给战斗胜利奖励。击败第三幕和心脏的里程碑沿用检查点配置。每净增加 1 金币奖励 0.0001，花钱不扣分。每个战斗动作净掉 1 点生命扣 0.002 分，治疗和战斗外扣血不计入此项。诅咒、牌组张数和用时不计分。

开启新奖励时用 `--init-from` 从已有权重开新阶段，后续用 `--resume` 继续并继承该阶段配置。评测会输出奖励页已领取、已跳过的金币条目数和领取率 `reward_gold_claim_rate`，以及每局平均战斗净掉血 `mean_combat_hp_loss`。

## 战斗课程学习

使用下面的课程配置前，更新两个仓库，并在训练使用的 Python 环境中重编 `slaythespire_env`。

```bash
CUDA_VISIBLE_DEVICES=2 python -m sts1_ppo.train --device cuda \
  --out "runs/a0_entity_alpha_curriculum_s42_30m_$(date +%Y%m%d_%H%M%S)" \
  --model entity --character ironclad --ascension 0 --seed 42 \
  --action-preview --progress-reward --combat-practice --practice-mode-embedding \
  --num-envs 64 --full-run-fraction 0.75 --practice-boss-fraction 0.20 \
  --practice-act-weights 0.80 0.15 0.05 0 \
  --practice-boss-damage-coef 0.5 --practice-hp-loss-coef 0 \
  --dual-gae --gamma 1 --entropy-coef 0.01 --macro-entropy-coef 0.05 \
  --rollout-steps 256 --minibatch 1024 --epochs 2 --lr 0.00011 --target-kl 0.02 \
  --max-episode-steps 5000 --total-steps 30000000 \
  --save-every 50 --eval-every 100 --eval-episodes 256 --eval-seed 200001
```

- 48 个槽位打整局，16 个槽位打战斗练习。共享编码器读取练习模式嵌入，再计算动作分数和价值。
- Boss 独立抽样。四个幕权重依次对应第一幕至第四幕。优先重打真实开战快照，指定幕的 Boss 池为空时，用该幕估算牌组和资源开战。有重复练习结果的 Boss 快照按平滑胜率加权，并保留均匀抽样。
- 单场赢得 1 分、输扣 1 分。Boss 败局按打掉的敌方血量比例最多加回 0.5 分。上例的战损惩罚只用于整局奖励。
- 双时间尺度 GAE 分别处理战斗和局外优势。局外优势将两次局外决策之间的奖励汇总，并采用独立的熵系数。
- `practice/*` 记录池大小、练习步数占比、战损和按幕统计的 Boss 练习胜率。固定种子评估使用整局模式。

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
- `train.py` 使用同步裁剪 PPO。终止的下一状态价值为零，时间上限截断从 `final_obs` 计算下一状态价值，二者均切断跨局递推。
- 这是独立训练入口。它依赖服务器已有的环境绑定，可与原有 PPO 脚本并行使用。包内不需要二代项目或其权重。

## 原版游戏观战

使用训练得到的 `latest.pt` 在原版游戏中查看实时建议或让模型接管。参见 [模型观战说明](LIVE_PLAY.md)。
