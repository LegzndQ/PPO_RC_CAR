from pathlib import Path
from statistics import mean

import imageio.v2 as imageio
from stable_baselines3 import PPO

from envs import SimpleCarEnv


def main():
    output_dir = Path("videos")
    output_dir.mkdir(exist_ok=True)
    video_path = output_dir / "eval_episode.mp4"

    env = SimpleCarEnv(render_mode="rgb_array", max_steps=400)
    model = PPO.load("models/ppo_simple_car")

    episode_count = 20
    rewards = []
    lengths = []
    success_count = 0
    collision_count = 0
    timeout_count = 0
    recorded_frames = []

    for episode_idx in range(episode_count):
        obs, info = env.reset()
        episode_reward = 0.0
        episode_length = 0
        episode_frames = [env.render()]

        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_length += 1
            episode_frames.append(env.render())

            if terminated or truncated:
                rewards.append(episode_reward)
                lengths.append(episode_length)

                if info["reached_goal"]:
                    success_count += 1
                    outcome = "success"
                elif info["collision"]:
                    collision_count += 1
                    outcome = "collision"
                else:
                    timeout_count += 1
                    outcome = "timeout"

                if not recorded_frames and outcome == "success":
                    recorded_frames = episode_frames

                print(
                    f"Episode {episode_idx + 1:02d} | "
                    f"outcome={outcome:9s} | "
                    f"reward={episode_reward:7.2f} | "
                    f"steps={episode_length:3d} | "
                    f"goal_distance={info['goal_distance']:.2f}"
                )
                break

    if not recorded_frames:
        print("\nNo successful episode was found, saving the last evaluated episode instead.")
        recorded_frames = episode_frames

    imageio.mimwrite(video_path, recorded_frames, fps=15, quality=7)

    print("\nEvaluation summary")
    print(f"Episodes        : {episode_count}")
    print(f"Success rate    : {success_count / episode_count:.1%}")
    print(f"Collision rate  : {collision_count / episode_count:.1%}")
    print(f"Timeout rate    : {timeout_count / episode_count:.1%}")
    print(f"Average reward  : {mean(rewards):.2f}")
    print(f"Average steps   : {mean(lengths):.2f}")
    print(f"Saved video     : {video_path}")
    env.close()


if __name__ == "__main__":
    main()
