import flappy_bird_gymnasium
import gymnasium
import random

env = gymnasium.make("FlappyBird-v0", render_mode="human", use_lidar=False)

obs, _ = env.reset()

print(obs)

while True:
    # Next action:
    # (feed the observation to your agent here)
    action = int(random.random() > 0.95)  # Random action for demonstration

    # Processing:
    obs, reward, terminated, _, info = env.step(action)

    # Checking if the player is still alive
    if terminated:
        break

env.close()