from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from envs import SimpleCarEnv


def main():
    Path("models").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    env = Monitor(SimpleCarEnv(render_mode=None, max_steps=400))

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
    )

    model.learn(total_timesteps=200_000)
    model.save("models/ppo_simple_car")
    env.close()


if __name__ == "__main__":
    main()
