"""
rl_visualizer.py
================
Reusable Streamlit visualization helpers for the DQN / RL layer.

Place this file at:  DROWSINESS-DETECTION/rl_visualizer.py

Import from streamlit_app.py:
    from rl_visualizer import render_rl_panel, update_rl_history, init_rl_history
"""

from __future__ import annotations

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from dqn_agent import DQN_ACTION_LABELS  # reuse label dict if available

# ── Fallback labels (in case imported standalone) ─────────────────────────
try:
    from dqn_agent import DQN_ACTION_LABELS as _LABELS  # noqa: F811
except ImportError:
    _LABELS = {
        0: "✅ Continue working",
        1: "☕ Take a short break",
        2: "😴 Take rest",
        3: "🚨 Alert supervisor",
        4: "⛔ System pause recommended",
    }

ACTION_COLORS_HEX = ["#2ECC71", "#F39C12", "#E67E22", "#E74C3C", "#8E44AD"]
ACTION_SHORT      = ["None", "Short\nBreak", "Long\nRest", "Alert", "Pause"]


# ---------------------------------------------------------------------------
# Session-state helpers
# ---------------------------------------------------------------------------
def init_rl_history():
    """Call once at the top of streamlit_app.py to initialise RL history."""
    defaults = {
        "rl_fatigue_hist": [],
        "rl_action_hist":  [],
        "rl_time_hist":    [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def update_rl_history(t: float, fatigue: float, action: int):
    """
    Append one data-point to the RL history.

    Parameters
    ----------
    t       : elapsed time in seconds
    fatigue : current fatigue score (0–100)
    action  : DQN action index (0–4)
    """
    st.session_state.rl_fatigue_hist.append(fatigue)
    st.session_state.rl_action_hist.append(action)
    st.session_state.rl_time_hist.append(t)


# ---------------------------------------------------------------------------
# Main panel renderer
# ---------------------------------------------------------------------------
def render_rl_panel(
    placeholder,                    # st.empty() / st.container()
    window: int = 60,               # how many recent frames to show
):
    """
    Render a two-panel matplotlib figure into *placeholder*:
      - Top    : Fatigue score over time (with threshold bands)
      - Bottom : Action bar/scatter over time

    Call this inside the detection loop after update_rl_history().
    """
    fat  = st.session_state.rl_fatigue_hist[-window:]
    act  = st.session_state.rl_action_hist[-window:]
    ts   = st.session_state.rl_time_hist[-window:]

    if len(fat) < 2:
        return                          # not enough data yet

    fig = plt.figure(figsize=(9, 4), facecolor="#0E1117")
    gs  = gridspec.GridSpec(2, 1, hspace=0.55, figure=fig)

    # ── Top: Fatigue trend ──────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#0E1117")

    ax1.fill_between(ts, 0,  30, color="#2ECC71", alpha=0.08)
    ax1.fill_between(ts, 30, 70, color="#F39C12", alpha=0.08)
    ax1.fill_between(ts, 70, 100, color="#E74C3C", alpha=0.08)

    ax1.plot(ts, fat, color="#00D4FF", linewidth=1.8, label="Fatigue")
    ax1.axhline(70, color="#E74C3C", linewidth=0.8, linestyle="--", alpha=0.7)
    ax1.axhline(30, color="#2ECC71", linewidth=0.8, linestyle="--", alpha=0.7)

    ax1.set_xlim(ts[0], max(ts[-1], ts[0] + 1))
    ax1.set_ylim(0, 100)
    ax1.set_ylabel("Fatigue", color="white", fontsize=8)
    ax1.tick_params(colors="white", labelsize=7)
    ax1.set_title("Fatigue Score Over Time", color="white", fontsize=9, pad=4)
    for spine in ax1.spines.values():
        spine.set_edgecolor("#333")

    # ── Bottom: Actions scatter ─────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#0E1117")

    colors = [ACTION_COLORS_HEX[a] for a in act]
    ax2.scatter(ts, act, c=colors, s=28, zorder=3, edgecolors="none")
    ax2.step(ts, act, color="#555", linewidth=0.6, alpha=0.5)

    ax2.set_xlim(ts[0], max(ts[-1], ts[0] + 1))
    ax2.set_ylim(-0.5, 4.5)
    ax2.set_yticks(range(5))
    ax2.set_yticklabels(ACTION_SHORT, fontsize=6, color="white")
    ax2.set_ylabel("Action", color="white", fontsize=8)
    ax2.set_xlabel("Time (s)", color="white", fontsize=8)
    ax2.set_title("DQN Actions Over Time", color="white", fontsize=9, pad=4)
    ax2.tick_params(colors="white", labelsize=7)
    for spine in ax2.spines.values():
        spine.set_edgecolor("#333")

    placeholder.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Confidence gauge (mini)
# ---------------------------------------------------------------------------
def render_confidence_gauge(placeholder, confidence: float, action: int):
    """
    A small arc-gauge showing DQN confidence.

    Parameters
    ----------
    placeholder : st.empty()
    confidence  : float 0–1
    action      : int 0–4
    """
    color = ACTION_COLORS_HEX[action]
    pct   = int(confidence * 100)

    fig, ax = plt.subplots(figsize=(2.8, 1.6), facecolor="#0E1117")
    ax.set_facecolor("#0E1117")

    theta1 = 180
    theta2 = 180 - confidence * 180        # arc sweeps right→left

    from matplotlib.patches import Arc, FancyArrow  # noqa: PLC0415
    ax.add_patch(Arc((0.5, 0.1), 0.7, 0.7, angle=0,
                     theta1=theta2, theta2=theta1,
                     color=color, linewidth=8, solid_capstyle="round"))
    ax.add_patch(Arc((0.5, 0.1), 0.7, 0.7, angle=0,
                     theta1=0, theta2=180,
                     color="#222", linewidth=8))
    ax.add_patch(Arc((0.5, 0.1), 0.7, 0.7, angle=0,
                     theta1=theta2, theta2=theta1,
                     color=color, linewidth=8, solid_capstyle="round"))

    ax.text(0.5, 0.28, f"{pct}%", ha="center", va="center",
            color="white", fontsize=14, fontweight="bold")
    ax.text(0.5, 0.08, "confidence", ha="center", va="center",
            color="#888", fontsize=6)

    ax.set_xlim(0, 1); ax.set_ylim(-0.05, 0.55)
    ax.axis("off")
    placeholder.pyplot(fig, use_container_width=True)
    plt.close(fig)