"""
Phase 2: Data Collection Script for Drowsiness Detection
Uses MediaPipe Tasks API (compatible with mediapipe 0.10.33)
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import os
import json
import urllib.request
from datetime import datetime
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MODEL_PATH = Path('face_landmarker.task')
MODEL_URL  = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'

def download_model():
    if MODEL_PATH.exists():
        logger.info(f"Model already exists: {MODEL_PATH}")
        return
    logger.info("Downloading face landmarker model (~30 MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    logger.info("Model downloaded successfully.")

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

def calculate_ear(landmarks, indices):
    pts = np.array([[landmarks[i].x, landmarks[i].y] for i in indices])
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h  = np.linalg.norm(pts[0] - pts[3])
    return (v1 + v2) / (2.0 * h + 1e-6)

class DataCollector:
    def __init__(self, data_dir='data/raw'):
        self.data_dir  = Path(data_dir)
        self.alert_dir = self.data_dir / 'alert'
        self.drowsy_dir= self.data_dir / 'drowsy'
        self.alert_dir.mkdir(parents=True, exist_ok=True)
        self.drowsy_dir.mkdir(parents=True, exist_ok=True)

        self.alert_count  = len(list(self.alert_dir.glob('*.jpg')))
        self.drowsy_count = len(list(self.drowsy_dir.glob('*.jpg')))

        base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            running_mode=mp_vision.RunningMode.IMAGE
        )
        self.detector = mp_vision.FaceLandmarker.create_from_options(options)
        logger.info(f"Alert frames: {self.alert_count} | Drowsy frames: {self.drowsy_count}")

    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)

        if not result.face_landmarks:
            return None, None, frame

        lms = result.face_landmarks[0]
        h, w = frame.shape[:2]
        annotated = frame.copy()

        for idx in LEFT_EYE + RIGHT_EYE:
            x = int(lms[idx].x * w)
            y = int(lms[idx].y * h)
            cv2.circle(annotated, (x, y), 2, (0, 255, 0), -1)

        connections = [
            (33,133),(133,173),(173,157),(157,158),(158,159),(159,160),(160,161),(161,246),(246,33),
            (362,382),(382,381),(381,380),(380,374),(374,373),(373,390),(390,249),(249,263),(263,362)
        ]
        for s, e in connections:
            sx, sy = int(lms[s].x*w), int(lms[s].y*h)
            ex, ey = int(lms[e].x*w), int(lms[e].y*h)
            cv2.line(annotated, (sx,sy), (ex,ey), (0,200,0), 1)

        left_ear  = calculate_ear(lms, LEFT_EYE)
        right_ear = calculate_ear(lms, RIGHT_EYE)
        avg_ear   = (left_ear + right_ear) / 2.0

        stats = {'left_ear': float(left_ear), 'right_ear': float(right_ear), 'avg_ear': float(avg_ear)}
        landmark_array = np.array([[l.x, l.y, l.z] for l in lms], dtype=np.float32)
        return landmark_array, stats, annotated

    def save_frame(self, frame, label, landmarks=None, stats=None):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        if label == 'alert':
            self.alert_count += 1
            output_dir, idx = self.alert_dir, self.alert_count
        else:
            self.drowsy_count += 1
            output_dir, idx = self.drowsy_dir, self.drowsy_count

        name = f"{label}_{idx:05d}_{timestamp}.jpg"
        cv2.imwrite(str(output_dir / name), frame)

        meta = {'frame': name, 'label': label, 'timestamp': timestamp,
                'height': frame.shape[0], 'width': frame.shape[1]}
        if landmarks is not None:
            meta['landmarks_shape'] = list(landmarks.shape)
        if stats is not None:
            meta['statistics'] = stats

        with open(output_dir / name.replace('.jpg', '.json'), 'w') as f:
            json.dump(meta, f, indent=2)

        logger.info(f"Saved {name} | Alert: {self.alert_count} | Drowsy: {self.drowsy_count}")

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logger.error("Cannot open webcam"); return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        logger.info("Controls:  A = Alert   D = Drowsy   Q = Quit")

        try:
            while True:
                ret, frame = cap.read()
                if not ret: break

                frame = cv2.flip(frame, 1)
                h, w  = frame.shape[:2]

                landmarks, stats, display = self.process_frame(frame)
                face_detected = landmarks is not None

                status     = "FACE DETECTED" if face_detected else "NO FACE"
                status_col = (0,255,0) if face_detected else (0,0,255)
                cv2.putText(display, status, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_col, 2)
                cv2.putText(display, f"Alert: {self.alert_count}  Drowsy: {self.drowsy_count}",
                            (10,70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

                if stats:
                    ear_col = (0,255,0) if stats['avg_ear'] > 0.25 else (0,0,255)
                    cv2.putText(display, f"EAR: {stats['avg_ear']:.3f}",
                                (10,110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ear_col, 2)

                cv2.putText(display, "A=Alert  D=Drowsy  Q=Quit",
                            (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)
                cv2.imshow('Drowsiness Detection - Data Collection', display)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord('a'), ord('A')):
                    if face_detected: self.save_frame(frame, 'alert', landmarks, stats)
                    else: logger.warning("No face — not saved.")
                elif key in (ord('d'), ord('D')):
                    if face_detected: self.save_frame(frame, 'drowsy', landmarks, stats)
                    else: logger.warning("No face — not saved.")
                elif key in (ord('q'), ord('Q')):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.detector.close()
            logger.info(f"Done! Alert: {self.alert_count} | Drowsy: {self.drowsy_count}")


def main():
    download_model()
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data/raw')
    args = parser.parse_args()
    DataCollector(data_dir=args.data_dir).run()

if __name__ == '__main__':
    main()