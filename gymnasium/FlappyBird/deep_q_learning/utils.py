

import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import typing as tt
from ptan.experience import ExperienceFirstLast, ExperienceSourceFirstLast


@torch.no_grad()
def unpack_batch(batch: tt.List[ExperienceFirstLast], net: nn.Module, gamma: float, device: torch.device) -> tt.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    states = []
    actions = []
    rewards = []
    done_masks = []
    last_states = []
    for exp in batch:
        states.append(exp.state)
        actions.append(exp.action)
        rewards.append(exp.reward)
        done_masks.append(exp.last_state is None)
        if exp.last_state is None:
            last_states.append(exp.state)
        else:
            last_states.append(exp.last_state)

    states_v = torch.as_tensor(np.stack(states)).to(device)
    actions_v = torch.tensor(actions).to(device)
    rewards_v = torch.tensor(rewards).to(device)
    last_states_v = torch.as_tensor(np.stack(last_states)).to(device)
    last_state_q_v = net(last_states_v).to(device)
    best_last_q_v = torch.max(last_state_q_v, dim=1)[0].to(device)
    best_last_q_v[done_masks] = 0.0
    return states_v, actions_v, best_last_q_v * gamma + rewards_v
