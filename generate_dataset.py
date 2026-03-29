"""
generate_dataset.py
===================
Generates 10,000+ synthetic (state, action, reward, next_state, done) transitions
from PatientEnv using a random policy.  Saves results to dataset.pkl.

Place this file at:  DROWSINESS-DETECTION/generate_dataset.py

Run:
    python generate_dataset.py
"""

import pickle
import numpy as np
from patient_env import PatientEnv, ACTION_DIM

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
NUM_TRANSITIONS = 12_000      # slightly over 10 000 for safety margin
SAVE_PATH       = "dataset.pkl"
SEED            = 123


# ---------------------------------------------------------------------------
# Collection loop
# ---------------------------------------------------------------------------
def generate(num_transitions: int = NUM_TRANSITIONS, seed: int = SEED) -> list[dict]:
    env     = PatientEnv(seed=seed)
    rng     = np.random.default_rng(seed)
    dataset = []

    state = env.reset()

    print(f"Collecting {num_transitions} transitions …")

    while len(dataset) < num_transitions:
        # Mix of random and slightly-biased actions (more realistic exploration)
        if rng.random() < 0.7:
            action = int(rng.integers(0, ACTION_DIM))          # fully random
        else:
            # Bias toward rest actions when fatigue is high
            fatigue = state[2]
            if fatigue > 70:
                action = int(rng.choice([2, 3, 4]))            # rest/alert/pause
            elif fatigue > 50:
                action = int(rng.choice([1, 2, 3]))            # break / rest
            else:
                action = int(rng.choice([0, 1]))               # continue / short break

        next_state, reward, done, info = env.step(action)

        dataset.append({
            "state":      state.copy(),
            "action":     action,
            "reward":     reward,
            "next_state": next_state.copy(),
            "done":       done,
        })

        if done:
            state = env.reset()
        else:
            state = next_state

        if len(dataset) % 2000 == 0:
            print(f"  … {len(dataset)} / {num_transitions} collected")

    print(f"✅ {len(dataset)} transitions collected.")
    return dataset


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
def save(dataset: list[dict], path: str = SAVE_PATH):
    with open(path, "wb") as f:
        pickle.dump(dataset, f)
    print(f"✅ Dataset saved → {path}  ({len(dataset)} transitions)")


# ---------------------------------------------------------------------------
# Quick stats
# ---------------------------------------------------------------------------
def print_stats(dataset: list[dict]):
    rewards  = [d["reward"]  for d in dataset]
    actions  = [d["action"]  for d in dataset]
    fatigues = [d["state"][2] for d in dataset]

    print("\n── Dataset statistics ───────────────────────────────────")
    print(f"  Total transitions : {len(dataset)}")
    print(f"  Reward  mean/std  : {np.mean(rewards):.3f} / {np.std(rewards):.3f}")
    print(f"  Fatigue mean/std  : {np.mean(fatigues):.1f} / {np.std(fatigues):.1f}")
    print("  Action distribution:")
    from collections import Counter
    for act, count in sorted(Counter(actions).items()):
        bar = "█" * (count // 100)
        print(f"    Action {act}: {count:5d}  {bar}")
    print("─" * 55)


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    dataset = generate()
    print_stats(dataset)
    save(dataset)