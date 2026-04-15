# PPO RC Car Starter

这是一个适合新手入门的最小项目骨架：

- 用 `PyBullet` 做物理仿真
- 用 `Gymnasium` 封装强化学习环境
- 用 `Stable-Baselines3` 直接调用 `PPO`
- 用 PyBullet 自带的 `husky` 轮式机器人代替第一版“小车”

## 1. 安装依赖

建议先创建虚拟环境，再安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 训练

```bash
mkdir -p models logs
python train.py
```

训练完成后会生成：

- `models/ppo_simple_car.zip`

## 3. 可视化测试

```bash
python eval.py
```

不会弹出 PyBullet 窗口，而是后台评估 20 局，并保存一个视频到：

- `videos/eval_episode.mp4`

## 4. 现在这个环境里有什么

- 动作空间：3 个离散动作
  - `0` 前进
  - `1` 左转前进
  - `2` 右转前进
- 观测空间：
  - 7 条前向射线测距
  - 到目标点的距离
  - 目标方向角
  - 当前速度
- 终止条件：
  - 撞到障碍物或墙
  - 到达目标
  - 超过最大步数

## 5. 奖励函数

当前奖励比较简单：

- 存活小奖励
- 朝目标前进会加分
- 碰撞大惩罚
- 到达目标大奖励

这已经足够做第一版验证。

## 6. 下一步建议

当你把第一版跑通后，可以按这个顺序升级：

1. 先观察训练曲线是否变好
2. 增加障碍物数量和随机性
3. 调整奖励函数
4. 改成连续动作控制
5. 换成你自己的 RC 小车 URDF

## 7. 你最该先读的文件

- `envs/car_env.py`
- `train.py`
- `eval.py`

先把这 3 个文件读懂，再去深挖 PPO 原理，效率最高。
