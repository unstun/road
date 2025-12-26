import time
from typing import Dict, List, Optional

import numpy as np
import torch

from bezier import smooth_path
from dqn_agent import DQNAgent, ReplayBuffer
from iddqn_env import ACTION_DELTAS, GridWorldEnv
from metrics_plot import kpis


def rollout(agent: DQNAgent, env: GridWorldEnv, max_steps: int, explore: bool) -> np.ndarray:
    """Roll out policy; if explore=False, use near-greedy (large episode index)."""
    s = env.reset()
    path = [env.pos.copy()]
    ep_idx = 0 if explore else 10_000
    for _ in range(max_steps):
        a = agent.act(s, episode=ep_idx, explore=explore)
        res = env.step(a)
        path.append(env.pos.copy())
        s = res.state
        if res.done:
            break
    return np.array(path, dtype=np.float32)


def train_and_rollout(
    env: GridWorldEnv,
    episodes: int,
    max_steps: int,
    batch_size: int,
    replay_size: int,
    agent_kwargs: Dict,
    log_every: int = 0,
    label: str = "dqn",
    stop_avg_reward: Optional[float] = None,
    stop_avg_window: int = 50,
) -> Dict:
    t0 = time.perf_counter()
    state_dim = len(env._get_state())
    action_dim = len(ACTION_DELTAS)
    agent = DQNAgent(state_dim=state_dim, action_dim=action_dim, **agent_kwargs)
    device = torch.device(agent_kwargs.get("device", "cpu"))
    buffer = ReplayBuffer(replay_size, state_dim, action_dim, device=device)
    reward_curve: List[float] = []
    for ep in range(episodes):
        s = env.reset()
        ep_reward = 0.0
        for _ in range(max_steps):
            a = agent.act(s, ep, explore=True)
            res = env.step(a)
            buffer.push(s, a, res.reward, res.state, res.done)
            agent.update(buffer, batch_size)
            s = res.state
            ep_reward += res.reward
            if res.done:
                break
        reward_curve.append(ep_reward)
        if log_every and ((ep + 1) % log_every == 0 or ep == 0 or ep == episodes - 1):
            elapsed = time.perf_counter() - t0
            eta = elapsed / (ep + 1) * (episodes - ep - 1)
            print(f"[{label}] ep {ep + 1}/{episodes} reward={ep_reward:.2f} elapsed={elapsed:.1f}s eta={eta:.1f}s")
        if stop_avg_reward is not None and len(reward_curve) >= stop_avg_window:
            window_mean = float(np.mean(reward_curve[-stop_avg_window:]))
            if window_mean >= stop_avg_reward:
                break
    train_time = time.perf_counter() - t0

    rollout_t0 = time.perf_counter()
    path = rollout(agent, env, max_steps=max_steps, explore=False)
    rollout_time = time.perf_counter() - rollout_t0

    path_s = smooth_path(path, samples_per_curve=8)
    metrics = {
        "raw": kpis(path, env, runtime_sec=rollout_time),
        "smooth": kpis(path_s, env, runtime_sec=rollout_time),
        "episodes": len(reward_curve),
        "train_time_sec": train_time,
        "inference_time_sec": rollout_time,
        "reward_curve": reward_curve,
    }
    return {
        "path": path,
        "path_smooth": path_s,
        "metrics": metrics,
        "agent_state_dict": agent.online.state_dict(),
        "agent_kwargs": agent_kwargs,
        "episodes": len(reward_curve),
    }
