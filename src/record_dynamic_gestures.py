import os
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

CLASSES = ["swipe_left", "swipe_right", "swipe_up", "swipe_down", "zoom", "idle"]
CLIPS_PER_CLASS = 50      # 6 classes x 50 = 300 clips
SEQ_LEN = 30              # 30-frame sliding window
SAVE_SAMPLE_VIDEOS = 2    # Save 2 raw mp4 clips per class for report/poster visuals
OUT_DIR = "data/dynamic"
MODEL_PATH = "weights/hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def ensure_model():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading MediaPipe HandLandmarker model to {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


def extract_and_draw(frame, detector):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        pts = np.array([[lm.x, lm.y] for lm in hand], dtype=np.float32)
        h, w = frame.shape[:2]
        px_pts = [(int(p[0] * w), int(p[1] * h)) for p in pts]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, px_pts[a], px_pts[b], (0, 255, 0), 2)
        for pt in px_pts:
            cv2.circle(frame, pt, 4, (0, 0, 255), -1)
        return pts

    return np.zeros((21, 2), dtype=np.float32)


def main():
    ensure_model()
    os.makedirs(OUT_DIR, exist_ok=True)

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        for cls in CLASSES:
            cls_dir = os.path.join(OUT_DIR, cls)
            os.makedirs(cls_dir, exist_ok=True)
            existing = [f for f in os.listdir(cls_dir) if f.endswith(".npy")]
            start_idx = len(existing)

            if start_idx >= CLIPS_PER_CLASS:
                print(f"[SKIP] {cls} already has {start_idx} clips.")
                continue

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                extract_and_draw(frame, detector)
                cv2.putText(frame, f"NEXT CLASS: {cls.upper()} ({start_idx}/{CLIPS_PER_CLASS})",
                            (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.putText(frame, "Press SPACE to auto-record | 's' skip | 'q' quit",
                            (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.imshow("POVa Dynamic Gesture Recorder", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    break
                elif key == ord("s"):
                    start_idx = CLIPS_PER_CLASS
                    break
                elif key == ord("q"):
                    return

            for clip_idx in range(start_idx, CLIPS_PER_CLASS):
                prep_end = time.time() + 0.8
                while time.time() < prep_end:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame = cv2.flip(frame, 1)
                    rem = max(0.0, prep_end - time.time())
                    cv2.putText(frame, f"{cls.upper()} | Clip {clip_idx+1}/{CLIPS_PER_CLASS}",
                                (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
                    cv2.putText(frame, f"Get ready: {rem:.1f}s (press 'p' to pause)",
                                (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
                    cv2.imshow("POVa Dynamic Gesture Recorder", frame)
                    if (cv2.waitKey(1) & 0xFF) == ord("p"):
                        cv2.waitKey(0)

                seq = []
                frames_buf = []
                while len(seq) < SEQ_LEN:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame = cv2.flip(frame, 1)
                    lm = extract_and_draw(frame, detector)
                    seq.append(lm)

                    if clip_idx < SAVE_SAMPLE_VIDEOS:
                        frames_buf.append(frame.copy())

                    cv2.putText(frame, f"REC [{cls.upper()}] {clip_idx+1}/{CLIPS_PER_CLASS} | Frame {len(seq)}/{SEQ_LEN}",
                                (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    cv2.imshow("POVa Dynamic Gesture Recorder", frame)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        return

                np.save(os.path.join(cls_dir, f"clip_{clip_idx:03d}.npy"), np.stack(seq, axis=0))

                if frames_buf:
                    h, w = frames_buf[0].shape[:2]
                    out_vid = cv2.VideoWriter(
                        os.path.join(cls_dir, f"sample_{clip_idx:03d}.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h),
                    )
                    for f in frames_buf:
                        out_vid.write(f)
                    out_vid.release()

        print("All dynamic gesture clips recorded successfully!")
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
