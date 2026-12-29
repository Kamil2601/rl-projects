import models
import ptan
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import flappy_bird_gymnasium
from utils import unpack_batch

GAMMA = 0.99
REPLAY_SIZE = 50_000
REPLAY_START_SIZE = 2_000
BATCH_SIZE = 32
LR = 1e-4
EPS_START = 1
EPS_END = 0.02
EPS_DECAY = 0.99995
TGT_NET_SYNC = 500


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")


env = gym.make("FlappyBird-v0", use_lidar=False)

net = models.DQNv1(input_dim=12, hidden_dim=128, n_layers=2, n_actions=2).to(device)
tgt_net = ptan.agent.TargetNet(net)


selector = ptan.actions.ArgmaxActionSelector()
selector = ptan.actions.EpsilonGreedyActionSelector(
    epsilon=EPS_START, selector=selector
)
agent = ptan.agent.DQNAgent(net, selector, device=device)

exp_source = ptan.experience.ExperienceSourceFirstLast(env, agent, gamma=GAMMA, steps_count=1)
buffer = ptan.experience.ExperienceReplayBuffer(exp_source, buffer_size=REPLAY_SIZE)

optimizer = torch.optim.Adam(net.parameters(), LR)

step = 0
episode = 0
solved = False

max_episode_length = 0
max_reward = None

while True:
    step += 1
    # print(f"Step: {step}, Epsilon: {selector.epsilon:.4f}")
    buffer.populate(1)

    for reward, steps in exp_source.pop_rewards_steps():
        episode += 1
        print(
            f"{step}: episode {episode} done, reward={reward:.2f}, "
            f"epsilon={selector.epsilon:.2f}, "
            f"steps={steps}"
        )
        solved = reward > 100

        if steps > max_episode_length:
            max_episode_length = steps
            print(f"New max episode length: {max_episode_length}")
        if max_reward is None or reward > max_reward:
            max_reward = reward
            print(f"New max reward: {max_reward}")

    if solved:
        print("Whee!")
        break

    if len(buffer) < REPLAY_START_SIZE:
        continue

    if len(buffer) < 2 * BATCH_SIZE:
        continue
    
    batch = buffer.sample(BATCH_SIZE)
    states_v, actions_v, tgt_q_v = unpack_batch(batch, tgt_net.target_model, GAMMA, device=device)
    optimizer.zero_grad()
    q_v = net(states_v)
    q_v = q_v.gather(1, actions_v.unsqueeze(-1)).squeeze(-1)
    loss_v = F.mse_loss(q_v, tgt_q_v)
    loss_v.backward()
    optimizer.step()
    selector.epsilon = max(selector.epsilon * EPS_DECAY, EPS_END)

    if step % TGT_NET_SYNC == 0:
        tgt_net.sync()




torch.save(net.state_dict(), "saved_models/dqn_flappybird.pth")

# Końcówka treningu:
# 441249: episode 4862 done, reward=8.40, epsilon=0.02, steps=86
# 441335: episode 4863 done, reward=8.40, epsilon=0.02, steps=86
# 441457: episode 4864 done, reward=12.90, epsilon=0.02, steps=122
# 441579: episode 4865 done, reward=12.90, epsilon=0.02, steps=122
# 441629: episode 4866 done, reward=3.90, epsilon=0.02, steps=50
# 442600: episode 4867 done, reward=118.50, epsilon=0.02, steps=971
# New max episode length: 971
# New max reward: 118.49999999999802
# Whee!