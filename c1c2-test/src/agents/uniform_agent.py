"""
Agent 2: Uniform RL Baseline.

Same MLP architecture as the C1/C2 agent, but with standard uniform
learning -- no surprise modulation, no error structure analysis,
no curiosity-weighted action selection.

Uses experience replay (same as C1/C2) for fair comparison.
"""

import numpy as np
import torch
import torch.nn as nn
from collections import deque


class UniformWorldModel(nn.Module):
    """Same architecture as C1/C2 WorldModel for fair comparison."""
    def __init__(self, state_dim: int = 175, action_dim: int = 25,
                 hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        layers = []
        in_dim = state_dim + action_dim
        for i in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, state_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, state, action_onehot):
        x = torch.cat([state, action_onehot], dim=-1)
        return self.net(x)


class UniformAgent:
    """
    Standard MLP agent with uniform backprop and experience replay.

    Differences from C1/C2:
    - Fixed learning rate (no delta-gating)
    - No error structure analysis
    - Random action selection (no curiosity)
    - Trains on EVERY example equally (no mastery skipping)
    """

    def __init__(self, state_dim=175, action_dim=25, hidden_dim=64,
                 lr=0.01, replay_size=500, batch_size=32, replay_trains=4):
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.model = UniformWorldModel(state_dim, action_dim, hidden_dim)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        # Experience replay
        self.replay_buffer = deque(maxlen=replay_size)
        self.batch_size = batch_size
        self.replay_trains = replay_trains

        self.total_updates = 0
        self.error_history = deque(maxlen=200)
        self.log = []

    def predict(self, state: np.ndarray, action: int) -> np.ndarray:
        """Predict next state using residual learning: state + predicted_delta."""
        state_t = torch.FloatTensor(state).unsqueeze(0)
        action_onehot = torch.zeros(1, self.action_dim)
        action_onehot[0, action] = 1.0

        with torch.no_grad():
            predicted_delta = self.model(state_t, action_onehot)
        return state + predicted_delta.numpy().flatten()

    def select_action(self) -> int:
        """Random action selection -- no curiosity."""
        return int(np.random.randint(0, self.action_dim))

    def learn(self, state: np.ndarray, action: int, next_state: np.ndarray):
        """
        Standard uniform backprop with experience replay.
        Trains on every example, no delta-gating.
        """
        # Store experience
        self.replay_buffer.append((state.copy(), action, next_state.copy()))

        # Train on mini-batch from replay
        if len(self.replay_buffer) >= min(self.batch_size, 10):
            batch_size = min(self.batch_size, len(self.replay_buffer))
            indices = np.random.choice(len(self.replay_buffer),
                                        size=batch_size, replace=False)
            batch = [self.replay_buffer[i] for i in indices]

            states = torch.FloatTensor(np.array([b[0] for b in batch]))
            actions_list = [b[1] for b in batch]
            next_states = torch.FloatTensor(np.array([b[2] for b in batch]))

            action_onehots = torch.zeros(len(batch), self.action_dim)
            for i, a in enumerate(actions_list):
                action_onehots[i, a] = 1.0

            target_deltas = next_states - states

            for _ in range(self.replay_trains):
                predicted_deltas = self.model(states, action_onehots)
                loss = self.loss_fn(predicted_deltas, target_deltas)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            delta = loss.item()
        else:
            delta = 0.0

        self.total_updates += 1
        self.error_history.append(delta)
        self.log.append({
            'step': self.total_updates,
            'action': action,
            'delta': delta,
        })

    def get_stats(self) -> dict:
        """Return agent statistics for comparison."""
        return {
            'total_updates': self.total_updates,
            'mean_delta': float(np.mean(self.error_history)) if self.error_history else 0,
        }
