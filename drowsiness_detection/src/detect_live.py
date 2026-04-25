"""
Phase 5: Real-Time Drowsiness Detection
Combines EAR + CNN+LSTM with Windows WAV buzzer alarm.
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import tensorflow as tf
from collections import deque
from pathlib import Path
import urllib.request
import time
import threading
import winsound
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ── Buzzer ─────────────────────────────────────────────────────────────────────
_buzzer_active = False
_buzzer_thread = None

ALARM_SOUND = 'C:\\Windows\\Media\\alarm01.wav'
if not os.path.exists(ALARM_SOUND):
    ALARM_SOUND = 'C:\\Windows\\Media\\Ring01.wav'
if not os.path.exists(ALARM_SOUND):
    ALARM_SOUND = 'C:\\Windows\\Media\\notify.wav'

def _buzzer_loop():
    global _buzzer_active
    while _buzzer_active:
        winsound.PlaySound(ALARM_SOUND, winsound.SND_FILENAME)
        if not _buzzer_active:
            break

def start_buzzer():
    global _buzzer_active, _buzzer_thread
    if not _buzzer_active:
        _buzzer_active = True
        _buzzer_thread = threading.Thread(target=_buzzer_loop, daemon=True)
        _buzzer_thread.start()

def stop_buzzer():
    global _buzzer_active
    _buzzer_active = False
    winsound.PlaySound(None, winsound.SND_PURGE)


# ── Paths ──────────────────────────────────────────────────────────────────────
MODEL_PATH    = Path('face_landmarker.task')
MODEL_URL     = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
DL_MODEL_PATH = Path('models/checkpoints/best_model.h5')

# ── Config ─────────────────────────────────────────────────────────────────────
IMG_HEIGHT    = 96
IMG_WIDTH     = 96
SEQUENCE_LEN  = 20
EAR_THRESHOLD = 0.25
EAR_WAIT_TIME = 2.0
DL_THRESHOLD  = 0.60
LEFT_EYE      = [362, 385, 387, 263, 373, 380]
RIGHT_EYE     = [33,  160, 158, 133, 153, 144]


# ── Helpers ────────────────────────────────────────────────────────────────────
def download_landmark_model():
    if MODEL_PATH.exists(): return
    logger.info("Downloading face landmarker model (~30 MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    logger.info("Downloaded!")

def calculate_ear(landmarks, indices):
    pts = np.array([[landmarks[i].x, landmarks[i].y] for i in indices])
    v1  = np.linalg.norm(pts[1] - pts[5])
    v2  = np.linalg.norm(pts[2] - pts[4])
    h   = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * h + 1e-6)

def preprocess_frame(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    return img.astype(np.float32) / 255.0

def draw_eye_markers(frame, landmarks, indices, color):
    fh, fw = frame.shape[:2]
    pts = [(int(landmarks[i].x * fw), int(landmarks[i].y * fh)) for i in indices]
    for pt in pts:
        cv2.circle(frame, pt, 3, color, -1)
    for i in range(len(pts)):
        cv2.line(frame, pts[i], pts[(i+1) % len(pts)], color, 1)

def draw_wake_up_overlay(frame, d_time, blink):
    h, w    = frame.shape[:2]
    overlay = frame.copy()
    alpha   = 0.35 + 0.15 * blink
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 180), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    border = 12 + int(6 * blink)
    cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), border)

    font  = cv2.FONT_HERSHEY_DUPLEX
    msg   = "!! WAKE UP !!"
    tw    = cv2.getTextSize(msg, font, 2.0, 4)[0][0]
    tx, ty= (w - tw) // 2, h // 2
    cv2.putText(frame, msg, (tx + 4, ty + 4), font, 2.0, (0, 0, 0), 6)
    col = (0, 255, 255) if blink else (255, 255, 255)
    cv2.putText(frame, msg, (tx, ty), font, 2.0, col, 4)

    sub = "DROWSINESS DETECTED - PULL OVER!"
    sw  = cv2.getTextSize(sub, font, 0.75, 2)[0][0]
    cv2.putText(frame, sub, ((w - sw) // 2, ty + 60), font, 0.75, (255, 255, 255), 2)

    timer = f"Eyes closed: {d_time:.1f}s"
    cv2.rectangle(frame, (w//2 - 130, ty + 75), (w//2 + 130, ty + 105), (0, 0, 0), -1)
    cv2.putText(frame, timer, (w//2 - 120, ty + 98), font, 0.62, (0, 200, 255), 1)
    return frame

def draw_warning_banner(frame, message):
    h, w    = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h//2 - 50), (w, h//2 + 50), (0, 120, 220), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    font = cv2.FONT_HERSHEY_DUPLEX
    tw   = cv2.getTextSize(message, font, 1.0, 2)[0][0]
    cv2.putText(frame, message, ((w - tw) // 2, h//2 + 10), font, 1.0, (255, 255, 255), 2)
    return frame


# ── Main detector ──────────────────────────────────────────────────────────────
class DrowsinessDetector:
    def __init__(self, use_dl_model=True):
        download_landmark_model()

        base_opts = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=base_opts,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=mp_vision.RunningMode.IMAGE
        )
        self.landmarker = mp_vision.FaceLandmarker.create_from_options(opts)

        self.dl_model  = None
        self.use_dl    = use_dl_model
        self.frame_buf = deque(maxlen=SEQUENCE_LEN)

        if use_dl_model:
            if DL_MODEL_PATH.exists():
                logger.info("Loading CNN+LSTM model...")
                self.dl_model = tf.keras.models.load_model(str(DL_MODEL_PATH))
                logger.info("Model loaded!")
            else:
                logger.warning("No DL model found — running EAR-only mode.")
                self.use_dl = False

        self.ear_t1    = time.time()
        self.d_time    = 0.0
        self.ear_alarm = False
        self.dl_score  = 0.0
        self.dl_alarm  = False
        self.fps_buf   = deque(maxlen=30)
        self.prev_time = time.time()
        self.blink_t   = time.time()

        logger.info(f"Alarm sound: {ALARM_SOUND}")

    def get_landmarks(self, frame):
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_img)
        return result.face_landmarks[0] if result.face_landmarks else None

    def update_ear(self, landmarks):
        left  = calculate_ear(landmarks, LEFT_EYE)
        right = calculate_ear(landmarks, RIGHT_EYE)
        avg   = (left + right) / 2.0
        t2    = time.time()
        if avg < EAR_THRESHOLD:
            self.d_time += t2 - self.ear_t1
        else:
            self.d_time    = 0.0
            self.ear_alarm = False
        self.ear_t1 = t2
        if self.d_time >= EAR_WAIT_TIME:
            self.ear_alarm = True
        return avg, self.ear_alarm

    def update_dl(self, frame):
        self.frame_buf.append(preprocess_frame(frame))
        if not self.use_dl or self.dl_model is None:
            return 0.0, False
        if len(self.frame_buf) == SEQUENCE_LEN:
            seq           = np.expand_dims(np.array(self.frame_buf), 0)
            self.dl_score = float(self.dl_model.predict(seq, verbose=0)[0][0])
            self.dl_alarm = self.dl_score > DL_THRESHOLD
        return self.dl_score, self.dl_alarm

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logger.error("Cannot open webcam"); return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        logger.info("Running. Close eyes for 2s to test alarm. Press Q to quit.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret: break

                frame = cv2.flip(frame, 1)
                h, w  = frame.shape[:2]

                now = time.time()
                self.fps_buf.append(1.0 / max(now - self.prev_time, 1e-6))
                self.prev_time = now
                fps   = np.mean(self.fps_buf)
                blink = int((now - self.blink_t) / 0.4) % 2

                landmarks = self.get_landmarks(frame)
                avg_ear   = 0.0

                if landmarks:
                    eye_col = (0, 200, 0) if not self.ear_alarm else (0, 0, 255)
                    draw_eye_markers(frame, landmarks, LEFT_EYE,  eye_col)
                    draw_eye_markers(frame, landmarks, RIGHT_EYE, eye_col)
                    avg_ear, _  = self.update_ear(landmarks)
                    self.update_dl(frame)
                else:
                    self.ear_t1    = time.time()
                    self.d_time    = 0.0
                    self.ear_alarm = False

                any_alarm = self.ear_alarm or self.dl_alarm

                # Buzzer
                if any_alarm:
                    start_buzzer()
                else:
                    stop_buzzer()

                # Visual overlays
                if self.ear_alarm:
                    frame = draw_wake_up_overlay(frame, self.d_time, blink)
                elif self.dl_alarm:
                    frame = draw_warning_banner(frame, "DROWSINESS DETECTED")

                # ── HUD top bar ────────────────────────────────────────────────
                cv2.rectangle(frame, (0, 0), (w, 115), (25, 25, 25), -1)

                status  = "ALERT" if not any_alarm else "DROWSY"
                s_col   = (0, 220, 0) if not any_alarm else (0, 0, 255)
                cv2.putText(frame, f"STATUS: {status}", (10, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.95, s_col, 2)
                cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 160, 160), 1)

                ear_col = (0, 220, 0) if avg_ear > EAR_THRESHOLD else (0, 0, 255)
                cv2.putText(frame, f"EAR: {avg_ear:.3f}", (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, ear_col, 2)
                bw = int(np.clip(avg_ear / 0.4, 0, 1) * 180)
                cv2.rectangle(frame, (115, 50), (295, 68), (55, 55, 55), -1)
                cv2.rectangle(frame, (115, 50), (115 + bw, 68), ear_col, -1)
                cv2.putText(frame, f"Closed: {self.d_time:.1f}s / {EAR_WAIT_TIME}s",
                            (10, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (160, 160, 160), 1)

                if self.use_dl:
                    dl_col = (0, 220, 0) if self.dl_score < DL_THRESHOLD else (0, 0, 255)
                    cv2.putText(frame, f"CNN+LSTM: {self.dl_score:.2f}", (320, 65),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, dl_col, 2)
                    db = int(np.clip(self.dl_score, 0, 1) * 180)
                    cv2.rectangle(frame, (460, 50), (640, 68), (55, 55, 55), -1)
                    cv2.rectangle(frame, (460, 50), (460 + db, 68), dl_col, -1)

                fc = (0, 200, 0) if landmarks else (0, 0, 200)
                cv2.putText(frame, "FACE: YES" if landmarks else "FACE: NO",
                            (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.58, fc, 1)
                mode = "EAR + CNN+LSTM" if self.use_dl else "EAR only"
                cv2.putText(frame, f"Mode: {mode}", (w - 195, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (130, 130, 130), 1)

                # Flashing BUZZER ON indicator
                if any_alarm:
                    bc = (0, 0, 255) if blink else (0, 0, 150)
                    cv2.putText(frame, "BUZZER ON", (w // 2 - 60, h - 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, bc, 2)

                cv2.putText(frame, "Q = Quit", (10, h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 120, 120), 1)

                cv2.imshow('Driver Drowsiness Detection', frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
                    break

        finally:
            stop_buzzer()
            cap.release()
            cv2.destroyAllWindows()
            self.landmarker.close()
            logger.info("Detection stopped.")


if __name__ == '__main__':
    DrowsinessDetector(use_dl_model=True).run()