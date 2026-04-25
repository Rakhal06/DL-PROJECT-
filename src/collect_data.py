"""
Phase 2: Data Collection Script for Drowsiness Detection
Captures webcam frames, detects faces using MediaPipe, and saves labeled frames.
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import json
from datetime import datetime
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize MediaPipe
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


class DataCollector:
    def __init__(self, data_dir='data/raw'):
        self.data_dir = Path(data_dir)
        self.alert_dir = self.data_dir / 'alert'
        self.drowsy_dir = self.data_dir / 'drowsy'

        # Create directories
        self.alert_dir.mkdir(parents=True, exist_ok=True)
        self.drowsy_dir.mkdir(parents=True, exist_ok=True)

        # Counters
        self.alert_count = len(list(self.alert_dir.glob('*.jpg')))
        self.drowsy_count = len(list(self.drowsy_dir.glob('*.jpg')))

        # Face mesh model only (works reliably in 0.10.33)
        self.face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        logger.info(f"Alert frames existing: {self.alert_count}")
        logger.info(f"Drowsy frames existing: {self.drowsy_count}")

    def calculate_ear(self, landmarks, eye_indices):
        """Calculate Eye Aspect Ratio for given eye landmark indices."""
        # Vertical distances
        v1 = np.linalg.norm(landmarks[eye_indices[1]] - landmarks[eye_indices[5]])
        v2 = np.linalg.norm(landmarks[eye_indices[2]] - landmarks[eye_indices[4]])
        # Horizontal distance
        h = np.linalg.norm(landmarks[eye_indices[0]] - landmarks[eye_indices[3]])
        ear = (v1 + v2) / (2.0 * h + 1e-6)
        return ear

    def get_face_statistics(self, landmarks_array):
        """Calculate EAR from landmark array."""
        # MediaPipe Face Mesh eye landmark indices
        LEFT_EYE  = [362, 385, 387, 263, 373, 380]
        RIGHT_EYE = [33,  160, 158, 133, 153, 144]

        left_ear  = self.calculate_ear(landmarks_array, LEFT_EYE)
        right_ear = self.calculate_ear(landmarks_array, RIGHT_EYE)
        avg_ear   = (left_ear + right_ear) / 2.0

        return {
            'left_ear': float(left_ear),
            'right_ear': float(right_ear),
            'avg_ear': float(avg_ear)
        }

    def extract_landmarks(self, face_landmarks):
        """Convert MediaPipe landmarks to numpy array."""
        coords = []
        for lm in face_landmarks.landmark:
            coords.append([lm.x, lm.y, lm.z])
        return np.array(coords, dtype=np.float32)

    def save_frame(self, frame, label, landmarks=None, stats=None):
        """Save frame with label and metadata."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]

        if label == 'alert':
            output_dir = self.alert_dir
            self.alert_count += 1
            file_index = self.alert_count
        else:
            output_dir = self.drowsy_dir
            self.drowsy_count += 1
            file_index = self.drowsy_count

        frame_name = f"{label}_{file_index:05d}_{timestamp}.jpg"
        frame_path = output_dir / frame_name

        # Save frame image
        cv2.imwrite(str(frame_path), frame)

        # Save metadata JSON
        metadata = {
            'frame': frame_name,
            'label': label,
            'timestamp': timestamp,
            'height': frame.shape[0],
            'width': frame.shape[1],
        }
        if landmarks is not None:
            metadata['landmarks_shape'] = list(landmarks.shape)
        if stats is not None:
            metadata['statistics'] = stats

        json_path = output_dir / frame_name.replace('.jpg', '.json')
        with open(json_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(
            f"Saved: {frame_name} | "
            f"Alert: {self.alert_count} | Drowsy: {self.drowsy_count}"
        )
        return frame_name

    def run(self):
        """Main data collection loop."""
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            logger.error("Cannot open webcam")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        logger.info("Data collection started.")
        logger.info("  A = Save ALERT frame")
        logger.info("  D = Save DROWSY frame")
        logger.info("  Q = Quit")

        frame_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.error("Failed to read frame")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, _ = frame.shape

                results = self.face_mesh.process(rgb_frame)

                face_detected = False
                current_landmarks = None
                current_stats = None

                if results.multi_face_landmarks:
                    face_detected = True
                    face_lms = results.multi_face_landmarks[0]

                    # Draw mesh contours
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_lms,
                        connections=mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles
                            .get_default_face_mesh_contours_style()
                    )

                    current_landmarks = self.extract_landmarks(face_lms)
                    current_stats = self.get_face_statistics(current_landmarks)

                # Overlay text
                status_text  = "FACE DETECTED" if face_detected else "NO FACE"
                status_color = (0, 255, 0) if face_detected else (0, 0, 255)

                cv2.putText(frame, status_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
                cv2.putText(frame,
                            f"Alert: {self.alert_count} | Drowsy: {self.drowsy_count}",
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                if current_stats:
                    ear_color = (0, 255, 0) if current_stats['avg_ear'] > 0.25 else (0, 0, 255)
                    cv2.putText(frame,
                                f"EAR: {current_stats['avg_ear']:.3f}",
                                (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ear_color, 2)

                cv2.putText(frame, "A=Alert  D=Drowsy  Q=Quit",
                            (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

                cv2.imshow('Drowsiness Detection - Data Collection', frame)

                key = cv2.waitKey(1) & 0xFF

                if key in (ord('a'), ord('A')):
                    if face_detected:
                        self.save_frame(frame, 'alert', current_landmarks, current_stats)
                    else:
                        logger.warning("No face detected — frame not saved.")

                elif key in (ord('d'), ord('D')):
                    if face_detected:
                        self.save_frame(frame, 'drowsy', current_landmarks, current_stats)
                    else:
                        logger.warning("No face detected — frame not saved.")

                elif key in (ord('q'), ord('Q')):
                    logger.info("Quitting...")
                    break

                frame_count += 1

        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.face_mesh.close()

            logger.info("Data Collection Complete!")
            logger.info(f"Total frames processed : {frame_count}")
            logger.info(f"Alert frames saved     : {self.alert_count}")
            logger.info(f"Drowsy frames saved    : {self.drowsy_count}")
            logger.info(f"Data saved to          : {self.data_dir}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Collect drowsiness detection data')
    parser.add_argument('--data-dir', type=str, default='data/raw',
                        help='Directory to save collected data')
    args = parser.parse_args()
    collector = DataCollector(data_dir=args.data_dir)
    collector.run()


if __name__ == '__main__':
    main()