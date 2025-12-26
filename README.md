# DQN 栅格路径规划复现（论文对齐版）

复现论文《Path Planning of Autonomous Mobile Robot in Comprehensive Unknown Environment Using Deep Reinforcement Learning》(IEEE IoT J, 2024)。实现 8 邻接栅格世界、复合奖励、DQN 训练，以及经典基线 A* / RRT（APF 已移除）。输出指标/可视化与论文公式和图示对齐。

## 快速上手
```bash
pip install -r requirements.txt
```

主要脚本：`train.py`（训练+基线）、`test.py`（推理+基线）、`dqn_agent.py`（DQN）、`drl_runner.py`（训练/回放）、`iddqn_env.py`（环境/奖励）、`maps.py`（预设/随机地图）、`planners.py`（A*/RRT）、`metrics_plot.py`（指标/绘图）、`bezier.py`（平滑）。

## 训练
单图训练（结果在 `outputs/run_<timestamp>/`）：
```bash
python train.py --episodes 800 --seed 0 --map fixed1
```

四张预设图 + 基线：
```bash
python train.py --all-presets --episodes 1200 --compare-baselines --seed 0 --device cuda
```

随机图示例：
 ```bash
 python train.py --map random --grid-size 60 --episodes 1200 \
  --compare-baselines --map-base-density 0.35 --map-shape-scale 2 --device cuda
 ```

## 推理 / 可视化
```bash
python test.py --checkpoint outputs/run_<timestamp>/fixed1_dqn.pth --map fixed1
```
附带基线（仅 A*/RRT）：
```bash
python test.py --checkpoint outputs/run_<timestamp>/fixed1_dqn.pth --map fixed1 --compare-baselines --rrt-iters 2000
```
输出：原始/平滑路径图、`metrics.json`，开启基线时还会生成 `metrics_summary.csv` 及合并路径图。

## 关键参数（train.py）
- 训练：`--episodes` 1200，`--max-steps` 200，`--batch-size` 64，`--replay-size` 10000
- 优化/探索：`--lr` 0.0025，`--gamma` 0.99，`--target-update` 4（tau<=0 时生效），`--tau` 0.01（软更新），`--eps-init` 0.9，`--eps-final` 0.01，`--eps-decay` 300，`--no-double` 关闭 Double DQN
- 奖励：`--lambda-goal` 10.0，`--lambda-dist` -0.35，`--lambda-safe` -1.0，`--boundary-penalty` -10.0，`--safe-radius` 0.6，`--goal-radius` sqrt(2)/2
- 可选塑形（默认关闭以对齐论文）：`--step-cost` 0，`--collision-penalty` 0，`--collision-terminate`
- 地图：`--map fixed1|fixed2|fixed3|fixed4|random|random<seed>`，`--grid-size` (默认 60)，`--map-shape-scale`，`--map-base-density`，`--map-speckle-prob`
- 基线：`--compare-baselines`，`--rrt-iters`
- 早停：`--stop-avg-reward <阈值>` 设置最近 `--stop-avg-window` 轮平均奖励达到阈值即提前停止（默认 None 不早停；窗口默认 50）
- 其他：`--device cpu|cuda`，`--log-every`，`--save-tag`
备注：`--baseline-episodes` 仅为兼容旧命令，当前不再训练额外 DQN 基线。

## 地图说明
- 预设图 `fixed1..4`：在 60×60 栅格上放置带“闸口”的障碍带，起点固定在左下 `(1,1)`，终点默认右上 `(grid_size-2, grid_size-2)`。
- 随机图：`--map random` 使用加厚的 tetromino 形状，可用 `random42` 固定种子；`--map-base-density` 控制障碍率，`--map-shape-scale` 控制块尺寸，`--map-speckle-prob 0` 关闭椒盐噪声；终点固定在右上角附近（保留安全半径）。
- 地图生成时会清理起终点邻域以保证可通行。

## 输出内容
- `metrics.json`：按地图存储 DQN 及基线的详细指标（APL/PCS/MPTA/MDTC/runtime）。
- `metrics_summary.csv`：摘要表（开启基线时包含 DQN/A*/RRT）。
- 路径图：`*_dqn_path_raw.png`、`*_dqn_path_smooth.png`，基线路径、合并路径图（开启基线时）。
- 模型：`<map>_dqn.pth`，包含 `agent_state_dict` 与超参（加载到对应设备即可推理）。

## 设计对齐要点
- 状态：位置 + 全局射线扫描 `[x, y, TD, OD, 8*sensor_rays]`，射线遇障碍/边界截断。
- 奖励：复合形式 R=r1+r2+r3+r4，对应论文公式（默认不加步长/碰撞额外项）。
- 目标网络：默认软更新（tau=0.01）；设置 `--tau 0` 切回硬更新并用 `--target-update`。
- 终点约定：训练/评估统一使用右上目标（预留一圈安全边界，坐标约为 `(grid_size-2, grid_size-2)`）。
