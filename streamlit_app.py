import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist
import time
import pandas as pd
from collections import deque
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
import matplotlib.pyplot as plt
from datetime import datetime

# ── [A] DQN imports ───────────────────────────────────────────────────────────
import torch
import torch.nn as nn

# =============================================================================
# Streamlit setup
# =============================================================================
st.set_page_config(page_title="Fatigue Detection System", layout="wide")
st.title("🧠 Real-Time Fatigue Detection System for Patients")

# =============================================================================
# Initialize MediaPipe Face Mesh (classic mp.solutions)
# =============================================================================
@st.cache_resource
def init_face_mesh():
    mp_face_mesh = mp.solutions.face_mesh
    return mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
    )


face_mesh = init_face_mesh()

# =============================================================================
# Thresholds & constants
# =============================================================================
EAR_THRESHOLD        = 0.21
MAR_THRESHOLD        = 0.05
CONSEC_FRAMES_FATIGUE = 15
BLINK_CONSEC_FRAMES   = 3

# =============================================================================
# [B]  DQN helpers
# =============================================================================

# ── Action vocabulary ─────────────────────────────────────────────────────────
DQN_ACTION_LABELS = {
    0: "0: Ignore",
    1: "1: Warning",
    2: "2: Suggest break",
    3: "3: Alarm",
}

DQN_ACTION_COLORS = {
    0: "#2ECC71",
    1: "#F39C12",
    2: "#E67E22",
    3: "#E74C3C",
}

# ── Q-Network (must match dqn_agent.py architecture exactly) ─────────────────
class _QNetwork(nn.Module):
    def __init__(self, state_dim: int = 5, action_dim: int = 4, hidden: int = 128):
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


@st.cache_resource
def load_dqn_model(model_path: str = "dqn_patient.pth"):
    """Load trained DQN weights once per session. Returns None if missing."""
    model = _QNetwork(state_dim=5, action_dim=4)
    try:
        state_dict = torch.load(model_path, map_location=torch.device("cpu"))
        model.load_state_dict(state_dict)
        model.eval()
        return model
    except FileNotFoundError:
        return None
    except Exception:
        # If shape mismatch or other error, do not crash the app — treat as missing model
        return None


# Observation normalisation bounds (must match PatientEnv)
_OBS_LOW  = np.array([0.15,  0.00,   0.0,  0.0, -5.0], dtype=np.float32)
_OBS_HIGH = np.array([0.35,  0.80, 100.0, 30.0,  5.0], dtype=np.float32)


def get_state(
    ear:           float,
    mar:           float,
    fatigue_score: float,
    blink_rate:    float,
    ear_trend:     float = 0.0,
) -> np.ndarray:
    """
    Convert live sensor readings into a clipped state vector for the DQN.

    Parameters
    ----------
    ear           : Eye Aspect Ratio                 (e.g. 0.28)
    mar           : Mouth Aspect Ratio               (e.g. 0.06)
    fatigue_score : 0–100 score from existing pipeline
    blink_rate    : blinks per minute
    fatigue_trend : smoothed Δfatigue per frame      (default 0.0)

    Returns
    -------
    np.ndarray, shape (5,), clipped to valid observation range
    """
    raw = np.array(
        [ear, mar, fatigue_score, blink_rate, ear_trend],
        dtype=np.float32,
    )
    return np.clip(raw, _OBS_LOW, _OBS_HIGH)


def get_dqn_recommendation(
    model:         _QNetwork,
    ear:           float,
    mar:           float,
    fatigue_score: float,
    blink_rate:    float,
    ear_trend:     float = 0.0,
):
    """
    Forward pass through DQN → best action + diagnostics.

    Returns
    -------
    action     : int           best action index (0-4)
    label      : str           human-readable label
    q_values   : np.ndarray    shape (5,), raw Q-values
    confidence : float         softmax probability of chosen action (0–1)
    """
    state  = get_state(ear, mar, fatigue_score, blink_rate, ear_trend)
    tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)  # (1, 5)

    with torch.no_grad():
        q_values = model(tensor).squeeze(0).numpy()                  # (5,)

    action     = int(np.argmax(q_values))
    label      = DQN_ACTION_LABELS[action]
    softmax    = np.exp(q_values) / np.exp(q_values).sum()
    confidence = float(softmax[action])

    return action, label, q_values, confidence


# =============================================================================
# MediaPipe landmark indices & helpers
# =============================================================================
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14, 78, 308]

def compute_ear(landmarks, eye_indices, w, h):
    points = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]

    A = dist.euclidean(points[1], points[5])
    B = dist.euclidean(points[2], points[4])
    C = dist.euclidean(points[0], points[3])

    return (A + B) / (2.0 * C)

def compute_mar(landmarks, w, h):
    p = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in MOUTH]

    vertical = dist.euclidean(p[0], p[1])
    horizontal = dist.euclidean(p[2], p[3])

    return vertical / horizontal


# =============================================================================
# Existing helper functions  (unchanged)
# =============================================================================
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)


def mouth_aspect_ratio(mouth):
    A = dist.euclidean(mouth[13], mouth[19])
    B = dist.euclidean(mouth[14], mouth[18])
    C = dist.euclidean(mouth[15], mouth[17])
    D = dist.euclidean(mouth[12], mouth[16])
    return (A + B + C) / (3.0 * D)


# =============================================================================
# [C]  Session state initialisation
# =============================================================================
_session_defaults = {
    "run_detection":   False,
    "ear_data":        [],
    "mar_data":        [],
    "time_data":       [],
    "total_blinks":    0,
    "fatigue_score":   0,
    "blink_rate":      0,
    "session_completed": False,
    # DQN additions
    "dqn_action":      0,
    "dqn_label":       DQN_ACTION_LABELS[0],
    "dqn_qvalues":     np.zeros(5, dtype=np.float32),
    "dqn_confidence":  0.0,
    "ear_trend":       0.0,
    "prev_ear":        0.0,
    "fatigue_pct":     0,
}

for _k, _v in _session_defaults.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# =============================================================================
# Buttons
# =============================================================================
col_btn1, col_btn2 = st.columns(2)

with col_btn1:
    if st.button("▶ Start Detection", use_container_width=True):
        for _k, _v in _session_defaults.items():
            st.session_state[_k] = _v
        st.session_state.run_detection  = True
        st.session_state.session_completed = False
        st.rerun()

with col_btn2:
    if st.button("⏹ Stop Detection", use_container_width=True):
        st.session_state.run_detection = False
        if len(st.session_state.ear_data) > 0:
            st.session_state.session_completed = True
        st.rerun()

# =============================================================================
# [D]  Layout  –  video + charts + DQN panel
# =============================================================================
FRAME_WINDOW = st.image([])

col1, col2 = st.columns(2)
with col1:
    st.markdown("### 👁 Eye Aspect Ratio (EAR) over Time")
    ear_chart_placeholder = st.empty()
with col2:
    st.markdown("### 👄 Mouth Aspect Ratio (MAR) over Time")
    mar_chart_placeholder = st.empty()

fatigue_bar    = st.progress(0)
blink_text     = st.empty()
status_text    = st.empty()
blink_rate_text = st.empty()

# ── DQN recommendation panel ─────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🤖 DQN Agent Recommendation")
dqn_action_box     = st.empty()   # coloured action banner
dqn_confidence_txt = st.empty()   # confidence percentage
dqn_qvalue_chart   = st.empty()   # bar chart of all Q-values

# ── Load DQN model (once) ─────────────────────────────────────────────────────
dqn_model = load_dqn_model("dqn_patient.pth")

if dqn_model is None:
    st.sidebar.warning(
        "⚠️ DQN model not found.\n\n"
        "Train the agent first:\n```\npython dqn_agent.py\n```\n"
        "Then place `dqn_patient.pth` in this directory."
    )
else:
    st.sidebar.success("✅ DQN model loaded")

# =============================================================================
# Detection loop
# =============================================================================
if st.session_state.run_detection:
    cap = cv2.VideoCapture(0)

    blink_counter          = 0
    consecutive_fatigue_frames = 0
    ear_window             = deque(maxlen=10)
    mar_window             = deque(maxlen=10)
    start_time             = time.time()

    while st.session_state.run_detection:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to access webcam. Please check your camera.")
            break

        # Use classic MediaPipe FaceMesh to get landmarks
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            landmarks = face_landmarks.landmark
            h, w = frame.shape[:2]

            left_ear = compute_ear(landmarks, LEFT_EYE, w, h)
            right_ear = compute_ear(landmarks, RIGHT_EYE, w, h)
            ear = (left_ear + right_ear) / 2.0
            mar = compute_mar(landmarks, w, h)

            ear_window.append(ear)
            mar_window.append(mar)
            avg_ear = np.mean(ear_window)
            avg_mar = np.mean(mar_window)

            # --- Build simple fatigue score (0..2) as requested
            frame_fatigue = 0
            if avg_ear < EAR_THRESHOLD:
                frame_fatigue += 1
            if avg_mar > MAR_THRESHOLD:
                frame_fatigue += 1
            st.session_state.fatigue_score = frame_fatigue

            # Blink detection
            if ear < EAR_THRESHOLD:
                blink_counter += 1
            else:
                if blink_counter >= BLINK_CONSEC_FRAMES:
                    st.session_state.total_blinks += 1
                blink_counter = 0

            # Fatigue detection
            if avg_ear < EAR_THRESHOLD or avg_mar > MAR_THRESHOLD:
                consecutive_fatigue_frames += 1
            else:
                consecutive_fatigue_frames = 0

            fatigue_detected = consecutive_fatigue_frames >= CONSEC_FRAMES_FATIGUE
            st.session_state.fatigue_pct = min(
                100, int(((1 - avg_ear) * 160 + avg_mar * 120) / 2)
            )

            # Blink rate: blinks per minute over session (time_window)
            elapsed_minutes = (time.time() - start_time) / 60
            st.session_state.blink_rate = (
                st.session_state.total_blinks / elapsed_minutes
                if elapsed_minutes > 0 else 0
            )

            # DQN inference: compute ear_trend (smoothed change in EAR)
            # EAR trend (current - prev)
            prev = st.session_state.get("prev_ear", avg_ear)
            raw_trend = avg_ear - prev
            st.session_state.ear_trend = float(raw_trend)
            st.session_state.prev_ear = avg_ear

            # Print state every frame for debugging
            state = [float(avg_ear), float(avg_mar), int(st.session_state.fatigue_score), float(st.session_state.blink_rate), float(st.session_state.ear_trend)]
            print(state)

            if dqn_model is not None:
                (
                    st.session_state.dqn_action,
                    st.session_state.dqn_label,
                    st.session_state.dqn_qvalues,
                    st.session_state.dqn_confidence,
                ) = get_dqn_recommendation(
                    dqn_model,
                    ear           = float(avg_ear),
                    mar           = float(avg_mar),
                    fatigue_score = float(st.session_state.fatigue_score),
                    blink_rate    = float(st.session_state.blink_rate),
                    ear_trend     = float(st.session_state.ear_trend),
                )

                # Overlay recommended action on video frame
                action_text = st.session_state.dqn_label.split(" ", 1)[-1]  # strip emoji
                cv2.putText(
                    frame, f"DQN: {action_text}", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2,
                )

            # Existing frame annotations
            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(frame, f"MAR: {avg_mar:.2f}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(frame, f"Blinks: {st.session_state.total_blinks}", (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if fatigue_detected:
                cv2.putText(frame, "WARNING: FATIGUE DETECTED!", (120, 400),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

            # Store data
            current_time = time.time() - start_time
            st.session_state.ear_data.append(avg_ear)
            st.session_state.mar_data.append(avg_mar)
            st.session_state.time_data.append(current_time)

        # ── Display frame ─────────────────────────────────────────────────
        FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # ── Update EAR / MAR charts (unchanged) ───────────────────────────
        if len(st.session_state.ear_data) > 0:
            ear_df = pd.DataFrame(
                {"EAR": st.session_state.ear_data[-30:]},
                index=st.session_state.time_data[-30:],
            )
            ear_chart_placeholder.line_chart(ear_df, height=250)

            mar_df = pd.DataFrame(
                {"MAR": st.session_state.mar_data[-30:]},
                index=st.session_state.time_data[-30:],
            )
            mar_chart_placeholder.line_chart(mar_df, height=250)

        # ── Update fatigue metrics (unchanged) ────────────────────────────
        fatigue_bar.progress(min(st.session_state.fatigue_pct, 100))
        blink_text.markdown(f"**👀 Total Blinks:** {st.session_state.total_blinks}")
        blink_rate_text.markdown(
            f"**🔁 Blink Rate:** {st.session_state.blink_rate:.2f} blinks/min"
        )
        status_text.markdown(
            f"**🧮 Fatigue Score:** {st.session_state.fatigue_pct}/100"
        )

        # ── [D cont.]  Update DQN widgets (new) ──────────────────────────
        if dqn_model is not None:
            action_color = DQN_ACTION_COLORS[st.session_state.dqn_action]
            dqn_action_box.markdown(
                f"<div style='"
                f"background:{action_color}22;"
                f"border-left:5px solid {action_color};"
                f"padding:12px 16px;"
                f"border-radius:6px;"
                f"font-size:1.15rem;"
                f"font-weight:600;"
                f"color:{action_color}'>"
                f"{st.session_state.dqn_label}"
                f"</div>",
                unsafe_allow_html=True,
            )

            conf_pct = int(st.session_state.dqn_confidence * 100)
            dqn_confidence_txt.markdown(
                f"**🎯 Agent confidence:** {conf_pct}%"
            )

            qv_df = pd.DataFrame(
                {
                    "Action":  list(DQN_ACTION_LABELS.values()),
                    "Q-value": st.session_state.dqn_qvalues.tolist(),
                }
            ).set_index("Action")
            dqn_qvalue_chart.bar_chart(qv_df, height=200)

        if not st.session_state.run_detection:
            break

    cap.release()
    st.success("✅ Detection stopped successfully!")

# =============================================================================
# Report  (existing + DQN summary appended)
# =============================================================================
if st.session_state.session_completed and len(st.session_state.ear_data) > 0:
    st.markdown("---")
    st.markdown("## 📊 Session Analysis Report")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Blinks", st.session_state.total_blinks)
    with col2:
        st.metric("Blink Rate", f"{st.session_state.blink_rate:.2f}/min")
    with col3:
        st.metric("Avg EAR", f"{np.mean(st.session_state.ear_data):.3f}")
    with col4:
        st.metric("Fatigue Score", f"{st.session_state.fatigue_pct}/100")

    # ── [F]  Final DQN recommendation (new) ──────────────────────────────
    st.markdown("#### 🤖 Final DQN Recommendation")
    if dqn_model is not None:
        final_color = DQN_ACTION_COLORS.get(st.session_state.dqn_action, "#555")
        st.markdown(
            f"<div style='"
            f"background:{final_color}22;"
            f"border-left:5px solid {final_color};"
            f"padding:14px 18px;"
            f"border-radius:6px;"
            f"font-size:1.1rem;"
            f"font-weight:600;"
            f"color:{final_color}'>"
            f"{st.session_state.dqn_label} &nbsp;|&nbsp; "
            f"Confidence: {int(st.session_state.dqn_confidence * 100)}%"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("DQN model not loaded — no recommendation available.")

    st.write("### 📈 Detailed Analysis")

    # EAR chart
    plt.figure(figsize=(10, 4))
    plt.plot(st.session_state.time_data, st.session_state.ear_data,
             label="EAR", linewidth=2, color="blue")
    plt.axhline(y=EAR_THRESHOLD, color="r", linestyle="--", label="Threshold")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Eye Aspect Ratio")
    plt.title("Eye Aspect Ratio Over Time")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    ear_chart_path = "ear_chart.png"
    plt.savefig(ear_chart_path, dpi=150); plt.close()

    # MAR chart
    plt.figure(figsize=(10, 4))
    plt.plot(st.session_state.time_data, st.session_state.mar_data,
             color="orange", label="MAR", linewidth=2)
    plt.axhline(y=MAR_THRESHOLD, color="r", linestyle="--", label="Threshold")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Mouth Aspect Ratio")
    plt.title("Mouth Aspect Ratio Over Time")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    mar_chart_path = "mar_chart.png"
    plt.savefig(mar_chart_path, dpi=150); plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.image(ear_chart_path)
    with col2:
        st.image(mar_chart_path)

    # ── PDF report ────────────────────────────────────────────────────────
    avg_ear      = np.mean(st.session_state.ear_data)
    avg_mar      = np.mean(st.session_state.mar_data)
    session_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    buffer = BytesIO()
    doc    = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("<b>Shiv Nadar University Chennai</b>", styles["Title"]))
    elements.append(Paragraph("<b>Department of Computer Science and Engineering</b>", styles["Heading2"]))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("<b>Fatigue Detection System – Session Report</b>", styles["Heading1"]))
    elements.append(Spacer(1, 24))
    elements.append(Paragraph(f"<b>Report Generated:</b> {session_time}", styles["Normal"]))
    elements.append(Paragraph(
        f"<b>Session Duration:</b> {st.session_state.time_data[-1]:.1f} seconds",
        styles["Normal"],
    ))
    elements.append(Spacer(1, 24))

    elements.append(Paragraph("<b>Session Summary</b>", styles["Heading2"]))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(f"<b>Total Blinks:</b> {st.session_state.total_blinks}", styles["Normal"]))
    elements.append(Paragraph(f"<b>Blink Rate:</b> {st.session_state.blink_rate:.2f} blinks/min", styles["Normal"]))
    elements.append(Paragraph(f"<b>Average EAR:</b> {avg_ear:.3f}", styles["Normal"]))
    elements.append(Paragraph(f"<b>Average MAR:</b> {avg_mar:.3f}", styles["Normal"]))
    elements.append(Paragraph(f"<b>Final Fatigue Score:</b> {st.session_state.fatigue_pct}/100", styles["Normal"]))

    # DQN recommendation in PDF
    if dqn_model is not None:
        elements.append(Spacer(1, 12))
        elements.append(Paragraph(
            f"<b>DQN Recommendation:</b> {st.session_state.dqn_label} "
            f"(Confidence: {int(st.session_state.dqn_confidence * 100)}%)",
            styles["Normal"],
        ))

    elements.append(Spacer(1, 24))
    elements.append(Paragraph("<b>Eye Aspect Ratio Trend</b>", styles["Heading3"]))
    elements.append(Spacer(1, 6))
    elements.append(RLImage(ear_chart_path, width=450, height=180))
    elements.append(Spacer(1, 18))
    elements.append(Paragraph("<b>Mouth Aspect Ratio Trend</b>", styles["Heading3"]))
    elements.append(Spacer(1, 6))
    elements.append(RLImage(mar_chart_path, width=450, height=180))
    elements.append(Spacer(1, 18))

    elements.append(Paragraph("<b>Interpretation</b>", styles["Heading2"]))
    elements.append(Spacer(1, 12))

    if st.session_state.fatigue_pct > 70:
        interpretation = "High fatigue levels detected. Recommend immediate rest."
    elif st.session_state.fatigue_pct > 40:
        interpretation = "Moderate fatigue detected. Consider taking a break."
    else:
        interpretation = "Low fatigue levels. Continue monitoring."

    elements.append(Paragraph(interpretation, styles["Normal"]))
    doc.build(elements)
    buffer.seek(0)

    st.markdown("---")
    st.download_button(
        label="📄 Download Complete PDF Report",
        data=buffer,
        file_name=f"Fatigue_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
    st.success("✅ Report generated successfully! Click the button above to download.")

    if st.button("🔄 Start New Session", use_container_width=True):
        for _k, _v in _session_defaults.items():
            st.session_state[_k] = _v
        st.rerun()

elif not st.session_state.run_detection and not st.session_state.session_completed:
    st.info("👆 Click 'Start Detection' to begin monitoring fatigue levels.")