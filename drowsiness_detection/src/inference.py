"""
Phase 6: Real-Time Drowsiness Detection Inference
Uses trained CNN+LSTM model + MediaPipe for live webcam detection
"""

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from pathlib import Path
from collections import deque
import time
import logging
import threading
import urllib.request

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_PATH       = Path('models/drowsiness_model_final.h5')
CHECKPOINT_PATH  = Path('models/checkpoints/best_model.h5')
LANDMARK_MODEL   = Path('face_landmarker.task')
LANDMARK_URL     = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'

IMG_HEIGHT   = 96
IMG_WIDTH    = 96
SEQUENCE_LEN = 20
DROWSY_THRESHOLD  = 0.6   # sigmoid threshold
ALERT_FRAMES      = 15    # consecutive drowsy frames before alarm

# EAR thresholds
EAR_THRESHOLD = 0.25
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]


# ── Helpers ────────────────────────────────────────────────────────────────────
def download_landmark_model():
    if LANDMARK_MODEL.exists():
        return
    logger.info("Downloading face landmarker model...")
    urllib.request.urlretrieve(LANDMARK_URL, LANDMARK_MODEL)
    logger.info("Downloaded!")


def calculate_ear(landmarks, indices):
    pts = np.array([[landmarks[i].x, landmarks[i].y] for i in indices])
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h  = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * h + 1e-6)


def play_alarm():
    """Play a beep alarm in a separate thread (Windows)."""
    try:
        import winsound
        winsound.Beep(1000, 500)
    except Exception:
        print("\a")  # fallback terminal bell


# ── Main Inference Class ───────────────────────────────────────────────────────
class DrowsinessDetector:
    def __init__(self):
        # Load model (prefer best checkpoint, fallback to final)
        model_file = CHECKPOINT_PATH if CHECKPOINT_PATH.exists() else MODEL_PATH
        if not model_file.exists():
            raise FileNotFoundError(
                f"No model found at {model_file}. Run train_model.py first!"
            )
        logger.info(f"Loading model from {model_file}...")
        self.model = tf.keras.models.load_model(str(model_file))
        logger.info("Model loaded!")

        # MediaPipe face landmarker
        download_landmark_model()
        base_opts = mp_python.BaseOptions(model_asset_path=str(LANDMARK_MODEL))
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=base_opts,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=mp_vision.RunningMode.IMAGE
        )
        self.detector = mp_vision.FaceLandmarker.create_from_options(opts)

        # Rolling frame buffer — holds last SEQUENCE_LEN preprocessed frames
        self.frame_buffer = deque(maxlen=SEQUENCE_LEN)

        # State tracking
        self.drowsy_counter   = 0
        self.prediction_score = 0.0
        self.alarm_active     = False
        self.fps_timer        = time.time()
        self.fps              = 0
        self.frame_count      = 0

    def preprocess_frame(self, frame):
        """Resize + normalize a BGR frame for the CNN."""
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        return img.astype(np.float32) / 255.0

    def get_prediction(self):
        """Run the model if buffer is full. Returns (score, is_drowsy)."""
        if len(self.frame_buffer) < SEQUENCE_LEN:
            return None, False

        seq = np.array(list(self.frame_buffer), dtype=np.float32)
        seq = np.expand_dims(seq, axis=0)   # (1, seq_len, H, W, 3)
        score = float(self.model.predict(seq, verbose=0)[0][0])
        return score, score >= DROWSY_THRESHOLD

    def draw_overlay(self, frame, face_detected, ear, score, is_drowsy):
        h, w = frame.shape[:2]

        # ── Status banner ──────────────────────────────────────────────────────
        if not face_detected:
            status, color = "NO FACE DETECTED", (0, 165, 255)
        elif len(self.frame_buffer) < SEQUENCE_LEN:
            status = f"Warming up... ({len(self.frame_buffer)}/{SEQUENCE_LEN})"
            color  = (255, 255, 0)
        elif is_drowsy:
            status, color = "⚠  DROWSY!", (0, 0, 255)
        else:
            status, color = "✔  ALERT", (0, 220, 0)

        # Dark top bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 110), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        cv2.putText(frame, status, (15, 45),
                    cv2.FONT_HERSHEY_DUPLEX, 1.3, color, 2)

        # ── Score bar ──────────────────────────────────────────────────────────
        if score is not None:
            bar_x, bar_y, bar_w, bar_h = 15, 60, 300, 20
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + bar_w, bar_y + bar_h), (60, 60, 60), -1)
            filled = int(bar_w * score)
            bar_color = (0, int(220 * (1 - score)), int(220 * score))
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + filled, bar_y + bar_h), bar_color, -1)
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + bar_w, bar_y + bar_h), (180, 180, 180), 1)
            # Threshold marker
            thresh_x = bar_x + int(bar_w * DROWSY_THRESHOLD)
            cv2.line(frame, (thresh_x, bar_y - 3),
                     (thresh_x, bar_y + bar_h + 3), (255, 255, 255), 2)
            cv2.putText(frame, f"Drowsy Score: {score:.2f}",
                        (bar_x + bar_w + 10, bar_y + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        # ── EAR display ────────────────────────────────────────────────────────
        if ear is not None:
            ear_color = (0, 255, 0) if ear > EAR_THRESHOLD else (0, 100, 255)
            cv2.putText(frame, f"EAR: {ear:.3f}", (15, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, ear_color, 2)

        # ── FPS ────────────────────────────────────────────────────────────────
        self.frame_count += 1
        elapsed = time.time() - self.fps_timer
        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.fps_timer = time.time()
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        # ── Alarm flash overlay ────────────────────────────────────────────────
        if self.alarm_active:
            flash = frame.copy()
            cv2.rectangle(flash, (0, 0), (w, h), (0, 0, 255), -1)
            cv2.addWeighted(flash, 0.15, frame, 0.85, 0, frame)
            cv2.putText(frame, "WAKE UP!", (w // 2 - 120, h // 2),
                        cv2.FONT_HERSHEY_DUPLEX, 2.0, (0, 0, 255), 4)

        # ── Bottom hint ────────────────────────────────────────────────────────
        cv2.putText(frame, "Press Q to quit",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        return frame

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logger.error("Cannot open webcam!")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        logger.info("Webcam started. Press Q to quit.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)

                # ── MediaPipe detection ────────────────────────────────────────
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self.detector.detect(mp_img)

                face_detected = bool(result.face_landmarks)
                ear = None

                if face_detected:
                    lms = result.face_landmarks[0]
                    left_ear  = calculate_ear(lms, LEFT_EYE)
                    right_ear = calculate_ear(lms, RIGHT_EYE)
                    ear = (left_ear + right_ear) / 2.0

                    # Add preprocessed frame to buffer
                    self.frame_buffer.append(self.preprocess_frame(frame))

                    # Run model
                    score, is_drowsy = self.get_prediction()
                    self.prediction_score = score or self.prediction_score

                    # ── Alarm logic ───────────────────────────────────────────
                    if is_drowsy:
                        self.drowsy_counter += 1
                    else:
                        self.drowsy_counter = max(0, self.drowsy_counter - 1)

                    if self.drowsy_counter >= ALERT_FRAMES:
                        if not self.alarm_active:
                            self.alarm_active = True
                            threading.Thread(target=play_alarm, daemon=True).start()
                    else:
                        self.alarm_active = False

                else:
                    # No face — reset buffer
                    self.frame_buffer.clear()
                    self.drowsy_counter  = 0
                    self.alarm_active    = False
                    score, is_drowsy     = None, False

                # ── Draw UI ────────────────────────────────────────────────────
                display = self.draw_overlay(
                    frame, face_detected, ear,
                    self.prediction_score if face_detected else None,
                    self.alarm_active
                )
                cv2.imshow('Driver Drowsiness Detection', display)

                if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.detector.close()
            logger.info("Inference stopped.")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    detector = DrowsinessDetector()
    detector.run()