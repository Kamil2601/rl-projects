import gymnasium as gym
import numpy as np
import ptan
import torch

import flappy_bird_gymnasium
import models


def load_weights(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.eval()


def run_evaluation(
    checkpoint_path: str,
    episodes: int = 5,
    hidden_dim: int = 128,
    n_layers: int = 2,
    use_lidar: bool = False,
    device_name: str | None = None,
) -> None:
    device = torch.device(
        device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    env = gym.make("FlappyBird-v0", use_lidar=use_lidar, render_mode="human")
    input_dim = 180 if use_lidar else 12
    n_actions = env.action_space.n

    net = models.DQNv1(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_actions=n_actions,
    ).to(device)
    load_weights(net, checkpoint_path, device)

    selector = ptan.actions.ArgmaxActionSelector()
    agent = ptan.agent.DQNAgent(net, selector, device=device)

    rewards = []
    lengths = []

    try:
        for ep in range(1, episodes + 1):
            obs, info = env.reset()
            total_reward = 0.0
            steps = 0

            while True:
                obs_batch = np.expand_dims(obs, axis=0)
                actions, _ = agent(obs_batch)
                action = int(actions[0])

                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                steps += 1

                if terminated or truncated:
                    score = info.get("score", None)
                    rewards.append(total_reward)
                    lengths.append(steps)
                    print(
                        f"Episode {ep}/{episodes}: reward={total_reward:.2f}, "
                        f"steps={steps}, score={score}"
                    )
                    break
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting evaluation.")
    finally:
        env.close()

    if rewards:
        print(
            f"Average reward: {np.mean(rewards):.2f} | "
            f"Average steps: {np.mean(lengths):.1f}"
        )


if __name__ == "__main__":
    checkpoint = "./saved_models/dqn_flappybird.pth"
    episodes = 5
    hidden_dim = 128
    n_layers = 2
    use_lidar = False
    device_name = "cpu"

    run_evaluation(
        checkpoint_path=checkpoint,
        episodes=episodes,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        use_lidar=use_lidar,
        device_name=device_name,
    )