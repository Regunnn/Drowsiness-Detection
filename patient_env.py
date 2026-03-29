"""
patient_env.py
==============
Custom OpenAI Gym-style RL environment for the Drowsiness Detection project.

Place this file at:  DROWSINESS-DETECTION/patient_env.py

State  : [ear, mar, fatigue_score, blink_rate, fatigue_trend]  (shape: 5,)
Actions: 0=Do nothing | 1=Short break | 2=Long rest | 3=Alert supervisor | 4=Force pause
"""

import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STATE_DIM  = 5
ACTION_DIM = 4
MAX_STEPS  = 200

# Observation clip bounds  (must match streamlit_app.py  _OBS_LOW / _OBS_HIGH)
OBS_LOW  = np.array([0.15,  0.00,   0.0,  0.0, -5.0], dtype=np.float32)
OBS_HIGH = np.array([0.35,  0.80,   2.0, 30.0,  5.0], dtype=np.float32)

ACTION_LABELS = {
    0: "Ignore",
    1: "Warning",
    2: "Suggest break",
    3: "Alarm",
}


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
class PatientEnv:
    """
    Simulates a patient/operator whose fatigue evolves over time.

    Observation vector
    ------------------
    idx 0  ear           Eye Aspect Ratio        [0.15, 0.35]
    idx 1  mar           Mouth Aspect Ratio       [0.00, 0.80]
    idx 2  fatigue_score Accumulated fatigue      [0,   100]
    idx 3  blink_rate    Blinks per minute        [0,    30]
    idx 4  fatigue_trend Rate of change           [-5,    5]
    """

    # ------------------------------------------------------------------
    def __init__(self, max_steps: int = MAX_STEPS, seed: int | None = None):
        self.max_steps = max_steps
        self.rng       = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> np.ndarray:
        """Reset environment to a random starting state."""
        self.step_count    = 0
        # Use compact fatigue score {0,1,2}
        self.fatigue_score = int(self.rng.integers(0, 3))
        self.ear           = float(self.rng.uniform(0.22, 0.32))
        self.mar           = float(self.rng.uniform(0.01, 0.10))
        self.blink_rate    = float(self.rng.uniform(5, 20))
        self.fatigue_trend = 0.0
        self._prev_fatigue = float(self.fatigue_score)
        return self._get_obs()

    # ------------------------------------------------------------------
    def step(self, action: int):
        """
        Apply action and advance one time-step.

        Returns
        -------
        next_state : np.ndarray  shape (5,)
        reward     : float
        done       : bool
        info       : dict
        """
        assert 0 <= action < ACTION_DIM, f"Invalid action {action}"

        self._prev_fatigue = float(self.fatigue_score)

        # Simple physiology drift: ear slowly decreases, mar slowly increases
        self.ear += float(self.rng.normal(-0.002, 0.005))
        self.mar += float(self.rng.normal(0.002, 0.008))

        # Action effects (mitigation)
        if action == 1:  # warning (small effect)
            self.ear += 0.003
            self.mar -= 0.005
        elif action == 2:  # suggest break (meaningful)
            self.ear += 0.01
            self.mar -= 0.02
        elif action == 3:  # alarm (strong)
            self.ear += 0.015
            self.mar -= 0.03

        # Clamp physiological signals
        self.ear = float(np.clip(self.ear, OBS_LOW[0], OBS_HIGH[0]))
        self.mar = float(np.clip(self.mar, OBS_LOW[1], OBS_HIGH[1]))

        # Blink rate nudging
        self.blink_rate = float(np.clip(self.blink_rate + self.rng.normal(0, 0.5), OBS_LOW[3], OBS_HIGH[3]))

        # Compute compact fatigue score (0..2) from thresholds
        EAR_THRESHOLD = 0.21
        MAR_THRESHOLD = 0.05
        fs = 0
        if self.ear < EAR_THRESHOLD:
            fs += 1
        if self.mar > MAR_THRESHOLD:
            fs += 1
        self.fatigue_score = int(fs)

        # Ear trend (simple delta)
        delta = float(self.ear - (self._prev_fatigue if isinstance(self._prev_fatigue, float) else 0.0))
        self.fatigue_trend = float(np.clip(delta, OBS_LOW[4], OBS_HIGH[4]))

        # Reward per user-specified strict design
        if self.fatigue_score >= 2 and action == 2:
            reward = 10.0
        elif self.fatigue_score >= 2 and action == 0:
            reward = -10.0
        elif self.fatigue_score == 0 and action == 0:
            reward = 2.0
        else:
            reward = -2.0

        # Done when max steps reached
        self.step_count += 1
        done = self.step_count >= self.max_steps

        info = {
            "fatigue_score": self.fatigue_score,
            "action_label":  ACTION_LABELS[action],
            "step":          self.step_count,
        }

        return self._get_obs(), reward, done, info

    # ------------------------------------------------------------------
    def _get_obs(self) -> np.ndarray:
        obs = np.array(
            [self.ear, self.mar, float(self.fatigue_score), self.blink_rate, self.fatigue_trend],
            dtype=np.float32,
        )
        return np.clip(obs, OBS_LOW, OBS_HIGH)

    # ------------------------------------------------------------------
    def render(self):
        print(
            f"Step {self.step_count:3d} | "
            f"Fatigue: {self.fatigue_score} | "
            f"EAR: {self.ear:.3f} | MAR: {self.mar:.3f} | "
            f"Blink: {self.blink_rate:.1f}/min | Trend: {self.fatigue_trend:+.2f}"
        )


# ---------------------------------------------------------------------------
# Quick sanity-check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    env = PatientEnv(seed=42)
    state = env.reset()
    print("Initial state:", state)
    for step in range(5):
        action = np.random.randint(0, ACTION_DIM)
        next_state, reward, done, info = env.step(action)
        print(f"  Action={ACTION_LABELS[action]:<22}  reward={reward:+.2f}  done={done}")
        env.render()
        if done:
            break