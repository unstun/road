import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int, action_dim: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        self.states = torch.zeros((capacity, state_dim), dtype=torch.float32, device=device)
        self.next_states = torch.zeros((capacity, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((capacity, 1), dtype=torch.int64, device=device)
        self.rewards = torch.zeros((capacity, 1), dtype=torch.float32, device=device)
        self.dones = torch.zeros((capacity, 1), dtype=torch.float32, device=device)

    def push(self, state, action, reward, next_state, done):
        idx = self.ptr
        self.states[idx] = torch.as_tensor(state, device=self.device)
        self.next_states[idx] = torch.as_tensor(next_state, device=self.device)
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.dones[idx] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )

    def ready(self, batch_size: int) -> bool:
        return self.size >= batch_size


def mlp(in_dim: int, hidden: Tuple[int, ...], out_dim: int) -> nn.Module:
    layers = []
    last = in_dim
    for h in hidden:
        layers.append(nn.Linear(last, h))
        layers.append(nn.ReLU())
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden: Tuple[int, ...] = (128, 128, 128),
        lr: float = 2.5e-3,
        gamma: float = 0.99,
        epsilon_i: float = 0.9,
        epsilon_f: float = 0.01,
        epsilon_d: float = 300.0,
        target_update: int = 4,
        tau: float = 0.01,
        double: bool = True,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.double = double
        self.target_update = target_update
        self.tau = tau
        self.train_step = 0

        self.online = mlp(state_dim, hidden, action_dim).to(self.device)
        self.target = mlp(state_dim, hidden, action_dim).to(self.device)
        self.target.load_state_dict(self.online.state_dict())

        self.opt = optim.Adam(self.online.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        self.epsilon_i = epsilon_i
        self.epsilon_f = epsilon_f
        self.epsilon_d = epsilon_d
        self.action_dim = action_dim

    def epsilon(self, episode: int) -> float:
        # Logistic decay: eps_k = eps_f + (eps_i - eps_f)/(1 + exp(k / eps_d))
        return float(self.epsilon_f + (self.epsilon_i - self.epsilon_f) / (1.0 + math.exp(episode / self.epsilon_d)))

    def act(self, state: np.ndarray, episode: int, explore: bool = True) -> int:
        eps = self.epsilon(episode) if explore else 0.0
        if explore and np.random.rand() < eps:
            return np.random.randint(self.action_dim)
        with torch.no_grad():
            s = torch.as_tensor(state, device=self.device).unsqueeze(0)
            q = self.online(s)
            return int(torch.argmax(q, dim=1).item())

    def update(self, buffer: ReplayBuffer, batch_size: int) -> Dict[str, float]:
        if not buffer.ready(batch_size):
            return {}

        states, actions, rewards, next_states, dones = buffer.sample(batch_size)
        q_values = self.online(states).gather(1, actions)

        with torch.no_grad():
            if self.double:
                next_actions = torch.argmax(self.online(next_states), dim=1, keepdim=True)
                next_q = self.target(next_states).gather(1, next_actions)
            else:
                next_q = torch.max(self.target(next_states), dim=1, keepdim=True).values
            target_q = rewards + (1.0 - dones) * self.gamma * next_q

        loss = self.loss_fn(q_values, target_q)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=5.0)
        self.opt.step()

        self.train_step += 1
        if self.tau and self.tau > 0.0:
            # Soft update: θ- = τ θ + (1-τ) θ-
            with torch.no_grad():
                for tp, op in zip(self.target.parameters(), self.online.parameters()):
                    tp.data.mul_(1.0 - self.tau).add_(op.data, alpha=self.tau)
        elif self.target_update and self.target_update > 0 and self.train_step % self.target_update == 0:
            # Hard update fallback
            self.target.load_state_dict(self.online.state_dict())

        return {"loss": float(loss.item())}
