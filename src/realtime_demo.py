import os
import time
import argparse
import subprocess
from collections import deque

import cv2
import numpy as np
import torch
torch.backends.mkldnn.enabled = False
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


# --- 1. Model Definitions (matching saved checkpoints exactly) ---
class DSNTKeypointNet(nn.Module):
    def __init__(self, num_kpts=21):
        super().__init__()
        net = models.resnet18(weights=None)
        self.encoder = nn.Sequential(*list(net.children())[:-2])
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, num_kpts, kernel_size=1),
        )
        lin = torch.linspace(0.0, 1.0, 28)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("gx", gx.contiguous().clone().view(1, 1, 28, 28))
        self.register_buffer("gy", gy.contiguous().clone().view(1, 1, 28, 28))

    def forward(self, x):
        hm_logits = self.decoder(self.encoder(x))
        B, K, H, W = hm_logits.shape
        probs = F.softmax(hm_logits.view(B, K, -1), dim=-1).view(B, K, H, W)
        cx = (probs * self.gx).sum(dim=(2, 3))
        cy = (probs * self.gy).sum(dim=(2, 3))
        return torch.stack([cx, cy], dim=-1)


class HybridCNNBiLSTM(nn.Module):
    def __init__(self, in_dim=47, num_classes=6):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Conv1d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm1d(96), nn.ReLU(inplace=True),
        )
        self.lstm = nn.LSTM(96, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.attn = nn.Linear(128, 1)
        self.fc = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(h)
        weights = torch.softmax(self.attn(out), dim=1)
        context = (out * weights).sum(dim=1)
        return self.fc(context)


# --- 2. Vectorized Constant-Velocity Kalman Filter for 21 Landmarks ---
class HandKalmanFilter:
    def __init__(self, num_kpts=21, process_noise=1e-3, meas_noise=4e-3):
        self.K = num_kpts
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        self.Q = np.eye(4, dtype=np.float32) * process_noise
        self.R = np.eye(2, dtype=np.float32) * meas_noise
        self.I4 = np.eye(4, dtype=np.float32)
        self.reset()

    def reset(self):
        self.initialized = False
        self.x = np.zeros((self.K, 4), dtype=np.float32)
        self.P = np.repeat(np.eye(4, dtype=np.float32)[None, :, :] * 0.1, self.K, axis=0)

    def update(self, meas_xy):
        if not self.initialized:
            self.x[:, :2] = meas_xy
            self.x[:, 2:] = 0.0
            self.initialized = True
            return meas_xy.copy()

        # Predict
        x_pred = self.x @ self.F.T
        P_pred = self.F @ self.P @ self.F.T + self.Q

        # Update per joint
        out = np.zeros_like(meas_xy)
        for i in range(self.K):
            y = meas_xy[i] - self.H @ x_pred[i]
            S = self.H @ P_pred[i] @ self.H.T + self.R
            K_gain = P_pred[i] @ self.H.T @ np.linalg.inv(S)
            self.x[i] = x_pred[i] + K_gain @ y
            self.P[i] = (self.I4 - K_gain @ self.H) @ P_pred[i]
            out[i] = self.x[i, :2]
        return np.clip(out, 0.0, 1.0)


# --- 3. Spatiotemporal Feature Extraction (matching training pipeline) ---
def extract_sequence_features(seq):
    T = seq.shape[0]
    valid = np.abs(seq).sum(axis=(1, 2)) > 1e-6
    wrist = seq[:, 0, :].copy()

    disp = np.zeros((T, 2), dtype=np.float32)
    valid_idx = np.where(valid)[0]
    if len(valid_idx) > 0:
        disp[valid] = wrist[valid] - wrist[valid_idx[0]]

    vel = np.zeros((T, 2), dtype=np.float32)
    for t in range(1, T):
        if valid[t] and valid[t - 1]:
            vel[t] = wrist[t] - wrist[t - 1]

    rel = np.zeros((T, 40), dtype=np.float32)
    if len(valid_idx) > 0:
        rel[valid] = (seq[valid, 1:, :] - seq[valid, 0:1, :]).reshape(-1, 40)

    tips = seq[:, [4, 8, 12, 16, 20], :]
    spread = np.zeros((T, 1), dtype=np.float32)
    if len(valid_idx) > 0:
        spread[valid, 0] = np.linalg.norm(tips[valid] - seq[valid, 0:1, :], axis=-1).mean(axis=-1)

    spread_vel = np.zeros((T, 1), dtype=np.float32)
    for t in range(1, T):
        if valid[t] and valid[t - 1]:
            spread_vel[t] = spread[t] - spread[t - 1]

    flag = valid.astype(np.float32)[:, None]
    return np.concatenate([disp, vel, rel, spread, spread_vel, flag], axis=-1)


# --- 4. Non-Blocking macOS Media Control Mapping ---
MEDIA_LABELS = {
    "swipe_up": "VOLUME +10%",
    "swipe_down": "VOLUME -10%",
    "swipe_right": "NEXT TRACK",
    "swipe_left": "PREV TRACK",
    "zoom": "TOGGLE MUTE / PLAY-PAUSE",
}


def trigger_os_media_control(gesture):
    cmds = {
        "swipe_up": "set volume output volume ((output volume of (get volume settings)) + 10)",
        "swipe_down": "set volume output volume ((output volume of (get volume settings)) - 10)",
        "zoom": "set volume output muted (not (output muted of (get volume settings)))",
        "swipe_right": 'tell application "Music" to next track',
        "swipe_left": 'tell application "Music" to previous track',
    }
    script = cmds.get(gesture)
    if script:
        subprocess.Popen(["osascript", "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def preprocess_crop(crop_bgr):
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (224, 224)), cv2.COLOR_BGR2RGB)
    arr = ((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
    return torch.from_numpy(arr).unsqueeze(0)


def draw_skeleton(frame, pts_norm, color_line=(0, 255, 0), color_pt=(0, 100, 255)):
    h, w = frame.shape[:2]
    px = [(int(p[0] * w), int(p[1] * h)) for p in pts_norm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, px[a], px[b], color_line, 2)
    for pt in px:
        cv2.circle(frame, pt, 4, color_pt, -1)


def main():
    parser = argparse.ArgumentParser(description="POVa End-to-End Real-Time Hand HCI Demo")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"], help="Inference device for CNN/DSNT")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device == "mps" and torch.backends.mps.is_available()) else "cpu")
    print(f"Loading models on device: {device} (Dynamic BiLSTM runs on CPU for low latency)...")

    # Load all 4 trained models + MediaPipe baseline
    yolo = YOLO("weights/yolov8n_hagrid_best.pt")

    ckpt_res = torch.load("weights/resnet18_hagrid_best.pt", map_location=device, weights_only=False)
    static_classes = ckpt_res["classes"]
    resnet = models.resnet18(weights=None)
    resnet.fc = nn.Linear(resnet.fc.in_features, len(static_classes))
    resnet.load_state_dict(ckpt_res["model"])
    resnet.to(device).eval()

    dsnt = DSNTKeypointNet(num_kpts=21)
    dsnt.load_state_dict(torch.load("weights/keypoint_dsnt_wing_bone_best.pt", map_location=device, weights_only=False))
    dsnt.to(device).eval()

    ckpt_dyn = torch.load("weights/dynamic_cnn_bilstm_best.pt", map_location="cpu", weights_only=False)
    dyn_classes = ckpt_dyn["classes"]
    dyn_model = HybridCNNBiLSTM(in_dim=ckpt_dyn["in_dim"], num_classes=len(dyn_classes))
    dyn_model.load_state_dict(ckpt_dyn["model_state"])
    dyn_model.eval()

    mp_detector = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path="weights/hand_landmarker.task"),
            num_hands=1, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
        )
    )

    kalman = HandKalmanFilter()
    kp_buffer = deque(maxlen=30)

    # Interactive toggles
    use_kalman = True
    use_mediapipe = True
    media_control_on = False

    last_dyn_text = "IDLE"
    last_dyn_time = 0.0
    missed_frames = 0
    frame_count = 0
    shot_idx = 1
    fps_ema = 0.0

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n=== Demo Running! Hotkeys (click video window first) ===")
    print("  [s] Save screenshot to results/ (for report & poster)")
    print("  [k] Toggle Kalman Filter ON/OFF")
    print("  [b] Toggle Pose Backend: Custom DSNT vs. MediaPipe Baseline")
    print("  [m] Toggle macOS Media Control ON/OFF (starts OFF for safety)")
    print("  [q] Quit\n")

    try:
        while True:
            t_frame_start = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            H, W = frame.shape[:2]
            frame_count += 1

            # --- Stage 1: YOLOv8n Hand Localization ---
            t0 = time.perf_counter()
            yolo_res = yolo.predict(frame, imgsz=416, conf=0.40, verbose=False)[0]
            t_yolo = (time.perf_counter() - t0) * 1000.0

            static_label = "No Hand"
            static_conf = 0.0
            t_res = 0.0
            t_pose = 0.0
            t_dyn = 0.0

            if len(yolo_res.boxes) > 0:
                missed_frames = 0
                best_i = int(yolo_res.boxes.conf.argmax().item())
                box = yolo_res.boxes.xyxy[best_i].cpu().numpy()
                bx1, by1, bx2, by2 = box
                bw, bh = bx2 - bx1, by2 - by1

                # 12% margin matching training crops
                x1 = max(0, int(bx1 - 0.12 * bw))
                y1 = max(0, int(by1 - 0.12 * bh))
                x2 = min(W, int(bx2 + 0.12 * bw))
                y2 = min(H, int(by2 + 0.12 * bh))

                cv2.rectangle(frame, (int(bx1), int(by1)), (int(bx2), int(by2)), (255, 200, 0), 2)

                if (x2 - x1) >= 20 and (y2 - y1) >= 20:
                    crop_bgr = frame[y1:y2, x1:x2]
                    crop_t = preprocess_crop(crop_bgr).to(device)

                    # --- Stage 2: ResNet-18 Static RGB Classification ---
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        probs = torch.softmax(resnet(crop_t), dim=1)[0]
                        c_idx = int(probs.argmax().item())
                        static_label = static_classes[c_idx]
                        static_conf = float(probs[c_idx].item())
                    t_res = (time.perf_counter() - t0) * 1000.0

                    # --- Stage 3: 21-Keypoint Pose Estimation (DSNT or MediaPipe) ---
                    t0 = time.perf_counter()
                    if not use_mediapipe:
                        with torch.no_grad():
                            kp_crop = dsnt(crop_t).cpu().numpy()[0]  # (21, 2) in [0, 1]
                        kp_full = np.empty_like(kp_crop)
                        kp_full[:, 0] = (x1 + kp_crop[:, 0] * (x2 - x1)) / W
                        kp_full[:, 1] = (y1 + kp_crop[:, 1] * (y2 - y1)) / H
                    else:
                        rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        mp_res = mp_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_full))
                        if mp_res.hand_landmarks:
                            kp_full = np.array([[lm.x, lm.y] for lm in mp_res.hand_landmarks[0]], dtype=np.float32)
                        else:
                            kp_full = np.zeros((21, 2), dtype=np.float32)
                    t_pose = (time.perf_counter() - t0) * 1000.0

                    if np.abs(kp_full).sum() > 1e-6:
                        if use_kalman:
                            kp_full = kalman.update(kp_full)
                        draw_skeleton(frame, kp_full, (0, 255, 0) if not use_mediapipe else (255, 165, 0))
                        kp_buffer.append(kp_full)
                    else:
                        kp_buffer.append(np.zeros((21, 2), dtype=np.float32))
            else:
                missed_frames += 1
                kp_buffer.append(np.zeros((21, 2), dtype=np.float32))
                if missed_frames > 5:
                    kalman.reset()

            # --- Stage 4: Dynamic Gesture Recognition (30-frame window, stride 3) ---
            if len(kp_buffer) == 30 and (frame_count % 3 == 0):
                t0 = time.perf_counter()
                seq = np.stack(list(kp_buffer), axis=0)
                feats = extract_sequence_features(seq)
                with torch.no_grad():
                    logits = dyn_model(torch.from_numpy(feats).unsqueeze(0))
                    probs = torch.softmax(logits, dim=1)[0]
                    d_idx = int(probs.argmax().item())
                    d_conf = float(probs[d_idx].item())
                    d_lbl = dyn_classes[d_idx]
                t_dyn = (time.perf_counter() - t0) * 1000.0

                now = time.time()
                if d_lbl != "idle" and d_conf >= 0.85 and (now - last_dyn_time) > 1.3:
                    last_dyn_time = now
                    action_str = MEDIA_LABELS.get(d_lbl, "")
                    last_dyn_text = f"{d_lbl.upper()} ({d_conf*100:.0f}%) -> {action_str}"
                    kp_buffer.clear()  # Clear buffer to avoid double-triggering
                    if media_control_on:
                        trigger_os_media_control(d_lbl)

            total_ms = (time.perf_counter() - t_frame_start) * 1000.0
            inst_fps = 1000.0 / max(total_ms, 1.0)
            fps_ema = inst_fps if fps_ema == 0.0 else 0.9 * fps_ema + 0.1 * inst_fps

            # --- Clean Telemetry HUD Overlay ---
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (W, 108), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

            backend_tag = "MediaPipe" if use_mediapipe else "Custom DSNT"
            kf_tag = "ON" if use_kalman else "OFF"
            media_tag = "ON" if media_control_on else "OFF"

            cv2.putText(frame, f"Static: {static_label.upper()} ({static_conf*100:.1f}%) | FPS: {fps_ema:.1f}",
                        (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
            cv2.putText(frame, f"Pose: {backend_tag} [b] | Kalman: {kf_tag} [k] | OS Media: {media_tag} [m]",
                        (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 220, 220), 1)
            cv2.putText(frame, f"Latency (ms) | YOLO:{t_yolo:.1f} ResNet:{t_res:.1f} Pose:{t_pose:.1f} Dyn:{t_dyn:.1f} Total:{total_ms:.1f}",
                        (14, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 255, 160), 1)

            if (time.time() - last_dyn_time) < 2.2:
                cv2.rectangle(frame, (14, H - 54), (W - 14, H - 14), (0, 120, 255), -1)
                cv2.putText(frame, f"DYNAMIC: {last_dyn_text}", (24, H - 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)

            cv2.imshow("POVa End-to-End Hand HCI System", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("k"):
                use_kalman = not use_kalman
                kalman.reset()
            elif key == ord("b"):
                use_mediapipe = not use_mediapipe
                kalman.reset()
            elif key == ord("m"):
                media_control_on = not media_control_on
            elif key == ord("s"):
                os.makedirs("results", exist_ok=True)
                out_img = f"results/demo_screenshot_{shot_idx:02d}.png"
                cv2.imwrite(out_img, frame)
                print(f"[SAVED] {out_img}")
                shot_idx += 1
    finally:
        mp_detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
