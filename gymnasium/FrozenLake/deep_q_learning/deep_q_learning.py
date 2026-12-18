from dataclasses import dataclass
import collections
import time
import typing as tt

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter 


State = int
Action = int
BatchTensors = tt.Tuple[
    torch.Tensor,  # current states (batch, n_states)
    torch.Tensor,  # actions (batch,)
    torch.Tensor,  # rewards (batch,)
    torch.Tensor,  # done_trunc (batch,)
    torch.Tensor,  # next states (batch, n_states)
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Experience:
    state: State
    action: Action
    reward: float
    done_trunc: bool
    new_state: State


class ExperienceBuffer:
    def __init__(self, capacity: int):
        self.buffer: tt.Deque[Experience] = collections.deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def append(self, experience: Experience) -> None:
        self.buffer.append(experience)

    def sample(self, batch_size: int) -> tt.List[Experience]:
        indices = np.random.choice(len(self), batch_size, replace=False)
        return [self.buffer[idx] for idx in indices]


@dataclass
class DQNConfig:
    input_dim: int
    hidden_dim: int
    n_actions: int
    device: torch.device | str = DEVICE


class DQN(nn.Module):
    def __init__(self, config: DQNConfig):
        super().__init__()
        self.input_dim = config.input_dim
        self.hidden_dim = config.hidden_dim
        self.n_actions = config.n_actions
        self.device = config.device

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.n_actions),
            # nn.ReLU(),
            # nn.Linear(self.hidden_dim, self.n_actions),
        ).to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.to(torch.float32))

    def batch_to_tensors(self, batch: tt.List[Experience]) -> BatchTensors:
        states = nn.functional.one_hot(
            torch.tensor([e.state for e in batch]), num_classes=self.input_dim
        ).float()
        actions = torch.tensor([e.action for e in batch], dtype=torch.int64)
        rewards = torch.tensor([e.reward for e in batch], dtype=torch.float32)
        dones = torch.tensor([e.done_trunc for e in batch], dtype=torch.bool)
        new_states = nn.functional.one_hot(
            torch.tensor([e.new_state for e in batch]), num_classes=self.input_dim
        ).float()

        return (
            states.to(self.device),
            actions.to(self.device),
            rewards.to(self.device),
            dones.to(self.device),
            new_states.to(self.device),
        )

    def state_to_input_tensor(self, state: State) -> torch.Tensor:
        state_tensor = (
            nn.functional.one_hot(torch.tensor(state), num_classes=self.input_dim)
            .float()
            .unsqueeze(0)
        )
        return state_tensor.to(self.device)


class DQNAgent:
    def __init__(
        self, env: gym.Env, exp_buffer: ExperienceBuffer, dqn_config: DQNConfig
    ):
        self.env = env
        self.exp_buffer = exp_buffer
        self.dqn = DQN(config=dqn_config)
        self.target_dqn = DQN(config=dqn_config)
        self.state_action_count = Counter()

        self.update_target_network()
        self.reset()

    def reset(self):
        self.state, _ = self.env.reset()
        return self.state

    def update_target_network(self):
        self.target_dqn.load_state_dict(self.dqn.state_dict())

    def select_action(self, state: State, epsilon: float) -> Action:
        if np.random.rand() < epsilon:
            return self.env.action_space.sample()
        else:
            state_tensor = self.dqn.state_to_input_tensor(state)
            with torch.no_grad():
                q_values = self.dqn(state_tensor)
                action = torch.argmax(q_values).item()
            return action

    def play_step(self, epsilon: float) -> tt.Tuple[State, int, bool]:
        action = self.select_action(self.state, epsilon)
        new_state, reward, done, truncated, _ = self.env.step(action)

        done_trunc = done or truncated

        self.state_action_count.update([(self.state, action)])

        experience = Experience(
            state=self.state,
            action=action,
            reward=reward,
            done_trunc=done or truncated,
            new_state=new_state,
        )
        self.exp_buffer.append(experience)

        if done_trunc:
            self.reset()
        else:
            self.state = new_state

        return new_state, reward, done_trunc


def calc_loss(
    batch: tt.List[Experience],
    net: DQN,
    tgt_net: DQN,
    gamma: float = 0.99,
) -> torch.Tensor:
    states_t, actions_t, rewards_t, dones_t, new_states_t = net.batch_to_tensors(batch)

    state_action_values = net(states_t).gather(1, actions_t.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        next_state_values = tgt_net(new_states_t).max(1)[0]
        next_state_values[dones_t] = 0.0
        next_state_values = next_state_values.detach()

    expected_state_action_values = next_state_values * gamma + rewards_t
    return nn.MSELoss()(state_action_values, expected_state_action_values)


LEARNING_RATE = 1e-3
EPSILON_START = 1.0
EPSILON_FINAL = 0.02
EPSILON_DECAY_LAST_STEP = 30000
MAX_STEPS = 100000
REPLAY_START_SIZE = 1000
SYNC_TARGET_STEPS = 200
BATCH_SIZE = 64
PRINT_PER_STEPS = 1000
REPLAY_BUFFER_CAPACITY = 20_000
GAMMA = 0.99



def main():
    config = DQNConfig(input_dim=16, hidden_dim=64, n_actions=4, device=DEVICE)

    exp_buffer = ExperienceBuffer(capacity=REPLAY_BUFFER_CAPACITY)

    env = gym.make("FrozenLake-v1", is_slippery=False)

    agent = DQNAgent(env=env, exp_buffer=exp_buffer, dqn_config=config)

    optimizer = optim.Adam(agent.dqn.parameters(), lr=LEARNING_RATE)


    losses = collections.deque(maxlen=100)
    episode_rewards = collections.deque(maxlen=100)


    for step in range(MAX_STEPS):
        epsilon = max(EPSILON_FINAL, EPSILON_START - step / EPSILON_DECAY_LAST_STEP)

        new_state, reward, done = agent.play_step(epsilon)

        if done:
            episode_rewards.append(1.0 if reward > 0 else 0.0)

        if len(agent.exp_buffer) < REPLAY_START_SIZE:
            continue

        if step % SYNC_TARGET_STEPS == 0:
            agent.update_target_network()

        optimizer.zero_grad()
        batch = agent.exp_buffer.sample(BATCH_SIZE)
        loss_t = calc_loss(batch, agent.dqn, agent.target_dqn, gamma=GAMMA)
        loss_t.backward()
        optimizer.step()

        losses.append(loss_t.item())

        if step % PRINT_PER_STEPS == 0:
            win_rate = np.mean(episode_rewards) * 100 if episode_rewards else 0.0
            print(
                f"Step: {step}, "
                f"Epsilon: {epsilon:.2f}, "
                f"Win rate (last {len(episode_rewards)} eps): {win_rate:.1f}%, "
                f"Avg loss: {np.mean(losses):.6f}"
            )
            # print(f"State-action count {agent.state_action_count}")

            if win_rate >= 95.0 and len(episode_rewards) >= 100:
                print("Solved!")
                break

    torch.save(agent.dqn.state_dict(), "saved_models/dqn_frozenlake.pth")

if __name__ == "__main__":
    main()

