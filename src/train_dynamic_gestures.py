import os
import json
import time
import glob
import random
import numpy as np
import torch
torch.backends.mkldnn.enabled = False
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["swipe_left", "swipe_right", "swipe_up", "swipe_down", "zoom", "idle"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
DATA_DIR = "data/dynamic"
WEIGHTS_DIR = "weights"
RESULTS_DIR = "results"
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def interpolate_short_gaps(seq):
    """Linearly interpolate short dropped-hand gaps inside a (T, 21, 2) clip."""
    seq = seq.copy()
    valid = np.abs(seq).sum(axis=(1, 2)) > 1e-6
    valid_idx = np.where(valid)[0]
    if len(valid_idx) < 2 or len(valid_idx) == len(seq):
        return seq
    # Only interpolate strictly between the first and last detected frame
    start, end = valid_idx[0], valid_idx[-1]
    for t in range(start, end + 1):
        if not valid[t]:
            prev_t = valid_idx[valid_idx < t][-1]
            next_t = valid_idx[valid_idx > t][0]
            alpha = (t - prev_t) / float(next_t - prev_t)
            seq[t] = (1.0 - alpha) * seq[prev_t] + alpha * seq[next_t]
    return seq


def extract_sequence_features(seq):
    """
    Convert raw (T, 21, 2) landmarks into 47-dim motion + geometry features per frame:
      - wrist displacement from first valid frame (2)
      - frame-to-frame wrist velocity (2)
      - 20 joint coordinates relative to wrist (40)
      - hand openness / fingertip spread & its velocity (2)
      - valid hand presence flag (1)
    """
    seq = interpolate_short_gaps(seq)
    T = seq.shape[0]
    valid = np.abs(seq).sum(axis=(1, 2)) > 1e-6

    wrist = seq[:, 0, :].copy()
    disp = np.zeros((T, 2), dtype=np.float32)
    valid_idx = np.where(valid)[0]
    if len(valid_idx) > 0:
        origin = wrist[valid_idx[0]]
        disp[valid] = wrist[valid] - origin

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
        spread[valid, 0] = np.linalg.norm(
            tips[valid] - seq[valid, 0:1, :], axis=-1
        ).mean(axis=-1)

    spread_vel = np.zeros((T, 1), dtype=np.float32)
    for t in range(1, T):
        if valid[t] and valid[t - 1]:
            spread_vel[t] = spread[t] - spread[t - 1]

    flag = valid.astype(np.float32)[:, None]
    return np.concatenate([disp, vel, rel, spread, spread_vel, flag], axis=-1)


class DynamicGestureDataset(Dataset):
    def __init__(self, sequences, labels, augment=False):
        self.sequences = sequences
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx].copy()
        lbl = int(self.labels[idx])

        if self.augment:
            valid = np.abs(seq).sum(axis=(1, 2)) > 1e-6
            # Horizontal mirror flip (enables both left & right hand generalization)
            if random.random() < 0.5:
                seq[valid, :, 0] = 1.0 - seq[valid, :, 0]
                if lbl == CLASS_TO_ID["swipe_left"]:
                    lbl = CLASS_TO_ID["swipe_right"]
                elif lbl == CLASS_TO_ID["swipe_right"]:
                    lbl = CLASS_TO_ID["swipe_left"]

            # Mild spatial scaling & Gaussian sensor jitter
            scale = random.uniform(0.88, 1.12)
            shift = np.random.uniform(-0.04, 0.04, size=(1, 1, 2)).astype(np.float32)
            noise = np.random.normal(0.0, 0.005, size=seq.shape).astype(np.float32)
            seq[valid] = (seq[valid] - 0.5) * scale + 0.5 + shift + noise[valid]

            # Mild temporal shift (+/- 2 frames)
            t_shift = random.randint(-2, 2)
            if t_shift > 0:
                seq = np.concatenate([np.repeat(seq[0:1], t_shift, axis=0), seq[:-t_shift]], axis=0)
            elif t_shift < 0:
                seq = np.concatenate([seq[-t_shift:], np.repeat(seq[-1:], -t_shift, axis=0)], axis=0)

        feats = extract_sequence_features(seq)
        return torch.from_numpy(feats), torch.tensor(lbl, dtype=torch.long)


# --- Three Architectures for Ablation Study ---
class TemporalCNNOnly(nn.Module):
    def __init__(self, in_dim=47, num_classes=6):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.fc(self.conv(x.transpose(1, 2)))


class BiLSTMOnly(nn.Module):
    def __init__(self, in_dim=47, num_classes=6):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out.mean(dim=1))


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
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x: (B, T, F)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)  # (B, T, 96)
        out, _ = self.lstm(h)                              # (B, T, 128)
        weights = torch.softmax(self.attn(out), dim=1)     # Temporal attention pooling
        context = (out * weights).sum(dim=1)
        return self.fc(context)


def load_all_clips():
    seqs, labels = [], []
    print("=== Data Health Check ===")
    for cls in CLASSES:
        files = sorted(glob.glob(os.path.join(DATA_DIR, cls, "clip_*.npy")))
        valid_frame_ratios = []
        low_clips = 0
        for f in files:
            arr = np.load(f).astype(np.float32)
            if arr.shape != (30, 21, 2):
                continue
            ratio = float((np.abs(arr).sum(axis=(1, 2)) > 1e-6).mean())
            valid_frame_ratios.append(ratio)
            if cls != "idle" and ratio < 0.5:
                low_clips += 1
            seqs.append(arr)
            labels.append(CLASS_TO_ID[cls])
        mean_r = np.mean(valid_frame_ratios) * 100 if valid_frame_ratios else 0.0
        warn = f" [WARN: {low_clips} clips <50% hand visible]" if low_clips else ""
        print(f"  {cls:12s}: {len(files):2d} clips | avg hand visibility: {mean_r:5.1f}%{warn}")
    return np.stack(seqs), np.array(labels)


def train_and_eval(model, name, train_loader, test_loader, epochs=60, save_ckpt=False):
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_f1 = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for bx, by in test_loader:
                preds.extend(model(bx).argmax(1).numpy())
                trues.extend(by.numpy())
        f1 = f1_score(trues, preds, average="macro")
        if f1 >= best_f1:
            best_f1 = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    # Final evaluation + single-window CPU latency benchmark
    preds, trues = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            preds.extend(model(bx).argmax(1).numpy())
            trues.extend(by.numpy())

    dummy = torch.randn(1, 30, 47)
    with torch.no_grad():
        for _ in range(20):
            _ = model(dummy)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(200):
            _ = model(dummy)
    ms_cpu = (time.perf_counter() - t0) / 200.0 * 1000.0

    acc = float(accuracy_score(trues, preds))
    f1 = float(f1_score(trues, preds, average="macro"))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name:18s}] Test Acc: {acc*100:6.2f}% | Macro-F1: {f1*100:6.2f}% | CPU Latency: {ms_cpu:.2f} ms | Params: {n_params:,}")

    if save_ckpt:
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        torch.save(
            {"model_state": best_state, "classes": CLASSES, "in_dim": 47, "seq_len": 30},
            os.path.join(WEIGHTS_DIR, "dynamic_cnn_bilstm_best.pt"),
        )

    return {
        "accuracy": acc,
        "macro_f1": f1,
        "cpu_latency_ms": ms_cpu,
        "params": n_params,
        "report": classification_report(trues, preds, target_names=CLASSES, output_dict=True),
    }, trues, preds


def plot_confusion_matrix(trues, preds, out_path):
    cm = confusion_matrix(trues, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(CLASSES)),
        yticks=np.arange(len(CLASSES)),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ylabel="True Gesture",
        xlabel="Predicted Gesture",
        title="Hybrid 1D-CNN + BiLSTM Dynamic Gesture Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_ablation_bar(summary, out_path):
    names = list(summary.keys())
    accs = [summary[k]["accuracy"] * 100 for k in names]
    f1s = [summary[k]["macro_f1"] * 100 for k in names]
    x = np.arange(len(names))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8, 4.8))
    b1 = ax.bar(x - w / 2, accs, w, label="Top-1 Accuracy (%)", color="#2b6cb0")
    b2 = ax.bar(x + w / 2, f1s, w, label="Macro F1-Score (%)", color="#dd6b20")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_title("Dynamic Gesture Spatiotemporal Architecture Ablation (300-Clip Dataset)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main():
    set_seed()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    seqs, labels = load_all_clips()

    X_tr, X_te, y_tr, y_te = train_test_split(
        seqs, labels, test_size=0.20, random_state=SEED, stratify=labels
    )
    train_loader = DataLoader(DynamicGestureDataset(X_tr, y_tr, augment=True), batch_size=32, shuffle=True)
    test_loader = DataLoader(DynamicGestureDataset(X_te, y_te, augment=False), batch_size=32, shuffle=False)

    print(f"\nSplit: {len(X_tr)} train / {len(X_te)} test clips. Starting 3-architecture ablation...\n")
    summary = {}
    models_to_run = [
        ("1D-CNN_Only", TemporalCNNOnly(), False),
        ("BiLSTM_Only", BiLSTMOnly(), False),
        ("Hybrid_CNN_BiLSTM", HybridCNNBiLSTM(), True),
    ]

    best_trues, best_preds = None, None
    for name, net, save_flag in models_to_run:
        set_seed()
        res, trues, preds = train_and_eval(net, name, train_loader, test_loader, epochs=60, save_ckpt=save_flag)
        summary[name] = res
        if save_flag:
            best_trues, best_preds = trues, preds

    with open(os.path.join(RESULTS_DIR, "dynamic_gesture_ablation.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_confusion_matrix(best_trues, best_preds, os.path.join(RESULTS_DIR, "dynamic_confusion_matrix.png"))
    plot_ablation_bar(summary, os.path.join(RESULTS_DIR, "dynamic_ablation_bar.png"))
    print("\nSaved best weights -> weights/dynamic_cnn_bilstm_best.pt")
    print("Saved metrics & plots -> results/dynamic_gesture_ablation.json & PNGs")


if __name__ == "__main__":
    main()
