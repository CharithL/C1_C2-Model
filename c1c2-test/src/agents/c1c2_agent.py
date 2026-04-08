"""
The C1/C2 Prediction-Error-Gated Causal Learning Agent.

Three mechanisms that differ from standard RL:
1. Learning rate proportional to prediction error (delta-gated)
2. Error structure analysis (Ljung-Box, clustering)
3. Curiosity-weighted action selection (act where uncertain)

Uses experience replay for stable learning (standard in all modern RL).
"""

import numpy as np
import torch
import torch.nn as nn
from collections import deque
from ..error_analysis import analyze_error_structure


class WorldModel(nn.Module):
    """
    Predicts state DELTA from (current_state, action).
    Small MLP -- identical architecture for uniform and C1/C2 agents.
    Residual learning: predict what CHANGES, not the absolute next state.
    """
    def __init__(self, state_dim: int = 175, action_dim: int = 25,
                 hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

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


class C1C2Agent:
    """
    The full C1/C2 agent with experience replay.

    Key differences from uniform agent:
    - per_example_lr: learning rate scales with prediction error
    - error_buffer: maintains rolling window for structure analysis
    - expansion_count: tracks C1 expansions triggered
    - curiosity_scores: per-action uncertainty estimates
    - replay_buffer: stores experiences for mini-batch training
    """

    def __init__(self, state_dim=175, action_dim=25, hidden_dim=64,
                 base_lr=0.01, delta_threshold=0.005,
                 error_window=50, expansion_trigger=3,
                 replay_size=500, batch_size=32, replay_trains=4):

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.base_lr = base_lr
        self.delta_threshold = delta_threshold
        self.error_window = error_window
        self.expansion_trigger = expansion_trigger

        # The world model
        self.model = WorldModel(state_dim, action_dim, hidden_dim)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=base_lr)

        # PRIORITIZED experience replay (key C1/C2 mechanism)
        # Experiences with high prediction error are sampled more often
        self.replay_buffer = deque(maxlen=replay_size)
        self.replay_priorities = deque(maxlen=replay_size)  # delta per experience
        self.batch_size = batch_size
        self.replay_trains = replay_trains

        # ---- MECHANISM 1: Prediction Error Tracking ----
        self.error_buffer = deque(maxlen=error_window)
        self.per_action_errors = {a: deque(maxlen=20) for a in range(action_dim)}
        self.mastered_count = 0
        self.total_updates = 0

        # ---- MECHANISM 2: Error Structure Analysis ----
        self.c1_expansions = 0
        self.c2_updates = 0
        self.last_analysis_step = 0
        self.analysis_interval = error_window

        # ---- MECHANISM 3: Curiosity Scores ----
        self.curiosity_scores = np.ones(action_dim) / action_dim

        # Logging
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
        """
        MECHANISM 3: Curiosity-weighted action selection.
        Choose actions where prediction error is expected to be HIGH.
        """
        temperature = 0.5
        scores = self.curiosity_scores - np.max(self.curiosity_scores)
        probs = np.exp(scores / temperature)
        probs = probs / probs.sum()
        return int(np.random.choice(self.action_dim, p=probs))

    def learn(self, state: np.ndarray, action: int, next_state: np.ndarray):
        """
        MECHANISM 1: Prediction-error-gated learning with experience replay.
        """
        # Store experience with initial high priority
        self.replay_buffer.append((state.copy(), action, next_state.copy()))
        self.replay_priorities.append(1.0)  # Start high, update after training

        # Compute prediction error for this example
        state_t = torch.FloatTensor(state).unsqueeze(0)
        next_state_t = torch.FloatTensor(next_state).unsqueeze(0)
        action_onehot = torch.zeros(1, self.action_dim)
        action_onehot[0, action] = 1.0

        with torch.no_grad():
            predicted_delta = self.model(state_t, action_onehot)
            target_delta = next_state_t - state_t
            delta = torch.mean((predicted_delta - target_delta) ** 2).item()

        self.error_buffer.append(delta)
        self.per_action_errors[action].append(delta)

        # Update curiosity scores (always)
        self.curiosity_scores[action] = (
            0.9 * self.curiosity_scores[action] + 0.1 * delta
        )

        # ---- delta-GATED LEARNING ----
        if delta < self.delta_threshold:
            self.mastered_count += 1
            effective_lr = 0.0
        else:
            # Surprised: do replay-based training
            scale = torch.sigmoid(torch.tensor(10.0 * (delta - self.delta_threshold)))
            effective_lr = self.base_lr * scale.item()

            for param_group in self.optimizer.param_groups:
                param_group['lr'] = effective_lr

            # Train on mini-batches from replay buffer
            self._replay_train()
            self.c2_updates += 1

        self.total_updates += 1

        # ---- MECHANISM 2: Periodic Error Structure Analysis ----
        if (self.total_updates - self.last_analysis_step >= self.analysis_interval
                and len(self.error_buffer) >= self.error_window):
            self._analyze_and_maybe_expand()
            self.last_analysis_step = self.total_updates

        # Log
        self.log.append({
            'step': self.total_updates,
            'action': action,
            'delta': delta,
            'effective_lr': effective_lr,
            'mastered': delta < self.delta_threshold,
            'mode': 'C2'
        })

    def _replay_train(self):
        """
        PRIORITIZED replay: sample experiences proportional to their
        prediction error. Surprising experiences get replayed more.
        This is the C1/C2 mechanism applied to replay.
        """
        n = len(self.replay_buffer)
        if n < 10:
            return

        batch_size = min(self.batch_size, n)

        # Compute sampling probabilities from priorities
        priorities = np.array(self.replay_priorities)
        # Add small constant to ensure all experiences have nonzero probability
        probs = (priorities + 0.01) ** 0.6  # Alpha=0.6 prioritization
        probs = probs / probs.sum()

        indices = np.random.choice(n, size=batch_size, replace=False, p=probs)
        batch = [self.replay_buffer[i] for i in indices]

        states = torch.FloatTensor(np.array([b[0] for b in batch]))
        actions = [b[1] for b in batch]
        next_states = torch.FloatTensor(np.array([b[2] for b in batch]))

        action_onehots = torch.zeros(len(batch), self.action_dim)
        for i, a in enumerate(actions):
            action_onehots[i, a] = 1.0

        target_deltas = next_states - states

        for _ in range(self.replay_trains):
            predicted_deltas = self.model(states, action_onehots)
            loss = nn.MSELoss()(predicted_deltas, target_deltas)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # Update priorities for sampled experiences
        with torch.no_grad():
            new_preds = self.model(states, action_onehots)
            per_sample_errors = torch.mean((new_preds - target_deltas) ** 2, dim=1)
            for i, idx in enumerate(indices):
                self.replay_priorities[idx] = per_sample_errors[i].item()

    def _analyze_and_maybe_expand(self):
        """
        MECHANISM 2: Structured error detection -> C1 expansion.
        """
        errors = np.array(self.error_buffer)

        result = analyze_error_structure(
            errors,
            per_action_errors=dict(self.per_action_errors)
        )

        if result['is_structured']:
            self._expand_model(result)
            self.c1_expansions += 1
            if self.log:
                self.log[-1]['mode'] = 'C1_EXPANSION'

    def _expand_model(self, analysis_result: dict):
        """Expand the model's capacity when structured errors are detected."""
        current_hidden = self.model.hidden_dim
        new_hidden = current_hidden + 16

        old_state = self.model.state_dict()
        self.model = WorldModel(
            self.state_dim, self.action_dim,
            hidden_dim=new_hidden
        )

        new_state = self.model.state_dict()
        for key in old_state:
            if key in new_state:
                old_shape = old_state[key].shape
                new_shape = new_state[key].shape
                if old_shape == new_shape:
                    new_state[key] = old_state[key]
                else:
                    slices = tuple(slice(0, min(o, n)) for o, n in
                                   zip(old_shape, new_shape))
                    new_state[key][slices] = old_state[key][slices]

        self.model.load_state_dict(new_state)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.base_lr
        )

        print(f"  [C1 EXPANSION] Hidden dim: {current_hidden} -> {new_hidden}")
        print(f"  Triggered by: {analysis_result['trigger_reasons']}")

    def get_stats(self) -> dict:
        """Return agent statistics for comparison."""
        return {
            'total_updates': self.total_updates,
            'mastered_count': self.mastered_count,
            'mastered_fraction': (self.mastered_count / max(1, self.total_updates)),
            'c1_expansions': self.c1_expansions,
            'c2_updates': self.c2_updates,
            'mean_delta': float(np.mean(self.error_buffer)) if self.error_buffer else 0,
            'curiosity_entropy': float(-np.sum(
                self.curiosity_scores * np.log(self.curiosity_scores + 1e-10)
            )),
        }
