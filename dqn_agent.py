"""
dqn_agent.py
============
Deep Q-Network (DQN) agent for the PatientEnv environment.

Place this file at:  DROWSINESS-DETECTION/dqn_agent.py

Run standalone to train and save model weights:
    python dqn_agent.py
"""

import random
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

from patient_env import PatientEnv, STATE_DIM, ACTION_DIM

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
EPISODES        = 600
MAX_STEPS       = 200
BATCH_SIZE      = 64
GAMMA           = 0.99
LR              = 1e-3
BUFFER_CAPACITY = 20_000
TARGET_UPDATE   = 10        # sync target network every N episodes
EPSILON_START   = 1.0
EPSILON_END     = 0.05
EPSILON_DECAY   = 0.995
HIDDEN          = 128
MODEL_SAVE_PATH = "dqn_patient.pth"


# ---------------------------------------------------------------------------
# Q-Network  (same architecture mirrored in streamlit_app.py)
# ---------------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM,
                 hidden: int = HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Replay Buffer
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity: int = BUFFER_CAPACITY):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(np.array(states),      dtype=torch.float32),
            torch.tensor(actions,               dtype=torch.long).unsqueeze(1),
            torch.tensor(rewards,               dtype=torch.float32).unsqueeze(1),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones,                 dtype=torch.float32).unsqueeze(1),
        )

    def __len__(self):
        return len(self.buffer)


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------
class DQNAgent:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = QNetwork().to(self.device)
        self.target_net = QNetwork().to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.buffer    = ReplayBuffer()
        self.epsilon   = EPSILON_START
        self.loss_fn   = nn.MSELoss()

    # ------------------------------------------------------------------
    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randint(0, ACTION_DIM - 1)

        tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_vals = self.policy_net(tensor)
        return int(q_vals.argmax(dim=1).item())

    # ------------------------------------------------------------------
    def update(self) -> float | None:
        """Sample mini-batch and do one gradient step. Returns loss."""
        if len(self.buffer) < BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(BATCH_SIZE)
        states      = states.to(self.device)
        actions     = actions.to(self.device)
        rewards     = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones       = dones.to(self.device)

        # Current Q-values
        current_q = self.policy_net(states).gather(1, actions)

        # Target Q-values (Bellman)
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target_q   = rewards + GAMMA * max_next_q * (1 - dones)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    # ------------------------------------------------------------------
    def sync_target(self):
        """Hard update: copy policy_net weights to target_net."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    # ------------------------------------------------------------------
    def decay_epsilon(self):
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train():
    env   = PatientEnv(seed=0)
    agent = DQNAgent()

    print(f"Training DQN for {EPISODES} episodes  |  device={agent.device}")
    print("-" * 60)

    reward_history = []

    for episode in range(1, EPISODES + 1):
        state       = env.reset()
        total_reward = 0.0
        total_loss   = 0.0
        loss_count   = 0

        for _ in range(MAX_STEPS):
            action                          = agent.select_action(state)
            next_state, reward, done, _info = env.step(action)

            agent.buffer.push(state, action, reward, next_state, done)
            state        = next_state
            total_reward += reward

            loss = agent.update()
            if loss is not None:
                total_loss += loss
                loss_count += 1

            if done:
                break

        agent.decay_epsilon()

        # Sync target network
        if episode % TARGET_UPDATE == 0:
            agent.sync_target()

        reward_history.append(total_reward)
        avg_loss = total_loss / loss_count if loss_count > 0 else 0.0

        # Print progress every 50 episodes
        if episode % 50 == 0 or episode == 1:
            avg_reward = np.mean(reward_history[-50:])
            print(
                f"Episode {episode:4d}/{EPISODES} | "
                f"Reward: {total_reward:+8.2f} | "
                f"Avg(50): {avg_reward:+8.2f} | "
                f"Loss: {avg_loss:.4f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    # Save weights
    torch.save(agent.policy_net.state_dict(), MODEL_SAVE_PATH)
    print(f"\n✅ Model saved → {MODEL_SAVE_PATH}")
    return agent


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    train()