import cv2
import dlib
import time
from scipy.spatial import distance as dist
import numpy as np


# Function to calculate Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Function to calculate Mouth Aspect Ratio (MAR)
def mouth_aspect_ratio(mouth):
    A = dist.euclidean(mouth[13], mouth[19])  # 14, 20 in 1-based index
    B = dist.euclidean(mouth[14], mouth[18])  # 15, 19
    C = dist.euclidean(mouth[15], mouth[17])  # 16, 18
    D = dist.euclidean(mouth[12], mouth[16])  # 13, 17
    mar = (A + B + C) / (3.0 * D)
    return mar

# Initialize dlib’s face detector and shape predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Start the video stream
cap = cv2.VideoCapture(0)

# Thresholds
EAR_THRESHOLD = 0.25
MAR_THRESHOLD = 0.5
BLINK_CONSEC_FRAMES = 3

# Counters
blink_counter = 0
total_blinks = 0
frame_counter = 0

start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray, 0)

    for face in faces:
        shape = predictor(gray, face)
        coords = [(shape.part(i).x, shape.part(i).y) for i in range(68)]

        # Extract eyes and mouth landmarks
        left_eye = coords[36:42]
        right_eye = coords[42:48]
        mouth = coords[48:68]

        ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
        mar = mouth_aspect_ratio(mouth)

        # Blink detection
        if ear < EAR_THRESHOLD:
            blink_counter += 1
        else:
            if blink_counter >= BLINK_CONSEC_FRAMES:
                total_blinks += 1
            blink_counter = 0

        # Draw eyes and mouth
        cv2.polylines(frame, [cv2.convexHull(np.array(left_eye))], True, (0, 255, 0), 1)
        cv2.polylines(frame, [cv2.convexHull(np.array(right_eye))], True, (0, 255, 0), 1)
        cv2.polylines(frame, [cv2.convexHull(np.array(mouth))], True, (255, 0, 0), 1)

        # Display Metrics
        cv2.putText(frame, f"EAR: {ear:.2f}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"MAR: {mar:.2f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"Blinks: {total_blinks}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Fatigue condition
        if ear < EAR_THRESHOLD and mar > MAR_THRESHOLD:
            cv2.putText(frame, "⚠ Fatigue Detected ⚠", (200, 450), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.imshow("Fatigue Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
