# Drowsiness Detection System

Real-time fatigue detection system using eye aspect ratio (EAR) and mouth aspect ratio (MAR) analysis.

## Prerequisites

- Python 3.7 or higher
- Webcam
- Windows OS (for dlib installation instructions below)

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/MUTHU-SANJAI/Drowsiness-Detection.git
cd Drowsiness-Detection
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

```bash
venv\Scripts\activate
```

### 4. Install All Dependencies

```bash
pip install -r requirements.txt
```

**Note:** The requirements.txt includes dlib for Python 3.14 on Windows. If you're using a different Python version, you may need to install dlib separately from: https://github.com/eddiehe99/dlib-whl/releases

The required `shape_predictor_68_face_landmarks.dat` model file is already included in the repository.

## Running the Application

### Streamlit App (Recommended)

```bash
streamlit run streamlit_app.py
```

### Flask App

```bash
python app.py
```

Then open your browser and navigate to `http://localhost:5000`

## Features

- Real-time drowsiness detection using webcam
- Eye Aspect Ratio (EAR) monitoring
- Mouth Aspect Ratio (MAR) monitoring
- Blink detection and counting
- Fatigue score calculation
- Session report generation with PDF export
- Visual charts and analytics

## Usage

1. Click "Start Detection" to begin monitoring
2. Look at the camera - the system will analyze your facial features
3. Click "Stop Detection" when finished
4. Download the PDF report with session analytics

## Thresholds

- EAR Threshold: 0.21
- MAR Threshold: 0.7
- Consecutive Frames for Fatigue: 15

## Technologies Used

- Streamlit - Web interface
- OpenCV - Video processing
- dlib - Facial landmark detection
- NumPy & SciPy - Mathematical operations
- Matplotlib - Data visualization
- ReportLab - PDF generation

## License

MIT License

## Reinforcement Learning (DQN) Implementation

This project includes a simple Deep Q-Network (DQN) agent used to learn decision policies for fatigue mitigation based on live sensor measurements (EAR/MAR, blink rate, and trends).

- Overview:
	- The RL agent is implemented in `dqn_agent.py` and is trained against the lightweight simulator `PatientEnv` defined in `patient_env.py`.
	- The agent observes a 5-dimensional state: `[ear, mar, fatigue_score, blink_rate, ear_trend]` where `fatigue_score` is the compact 0..2 signal used by the policy and `ear_trend` is a short-term delta of EAR.
	- Actions are discrete (4 actions):
		- `0` — Ignore / continue
		- `1` — Warning (short nudge)
		- `2` — Suggest break (meaningful mitigation)
		- `3` — Alarm / alert supervisor

- Reward design (strict):
	- If `fatigue_score >= 2` and action == `2` (Suggest break): +10
	- If `fatigue_score >= 2` and action == `0` (Ignore): -10
	- If `fatigue_score == 0` and action == `0` (Ignore while alert): +2
	- Otherwise: -2

- Files of interest:
	- `patient_env.py` — Gym-like environment simulating physiological drift and applying action effects.
	- `dqn_agent.py` — DQN training loop and network definition. Trains and saves `dqn_patient.pth` by default.
	- `generate_dataset.py` — Utility to synthesize large datasets from `PatientEnv` (optional).
	- `streamlit_app.py` — Live app that loads `dqn_patient.pth` (if present) and queries the trained policy for recommendations during detection.

- How to train the DQN (CPU/GPU):
	1. Activate your virtual environment and install dependencies:

```powershell
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

 2. Train the agent (this runs episodes using `PatientEnv` and saves the policy):

```powershell
python dqn_agent.py
```

	- The trained weights are saved to `dqn_patient.pth` in the project root.
	- If you have a CUDA-capable GPU and PyTorch is configured for CUDA, training will use it automatically.

- How to use the trained DQN in the Streamlit app:
	- Place `dqn_patient.pth` in the project root (the training script already saves it there).
	- Start the Streamlit app; `streamlit_app.py` will load the model automatically and display the agent recommendation panel:

```powershell
streamlit run streamlit_app.py
```

- Notes and tips:
	- The agent and the live app must agree on the observation normalization and state ordering. The observation bounds are defined in `streamlit_app.py` (`_OBS_LOW`/_OBS_HIGH) and in `patient_env.py` (`OBS_LOW`/`OBS_HIGH`). If you change the environment, retrain the agent.
	- `generate_dataset.py` can be used to collect synthetic transitions for offline experiments or supervised pretraining.
	- The current reward rules are intentionally strict to prioritise safe behaviour (prefer suggesting breaks when fatigue is high). Tune rewards and training hyperparameters in `dqn_agent.py` to change policy behaviour.
	- Model file: if `streamlit_app.py` cannot find or load `dqn_patient.pth` (shape mismatch or missing file), the app will continue running without DQN recommendations — retrain the agent to produce a compatible model.

If you'd like, I can also add a short example of visualizing training progress or a pre-configured hyperparameter snippet for faster training on small machines.
