# End-to-End Real-Time Hand Detection, Pose Estimation & Dynamic Gesture Recognition

**Public GitHub Repository:** https://github.com/brandon910515/pova-hand-hci  
**Full Archive (Trained Weights `.pt` & Full 300-Clip Dataset):** [Google Drive Download Link](https://drive.google.com/file/d/15H9wBi3mADV1x_dM7gVRkPWZjKd8odbQ/view?usp=share_link)

**Course:** Computer Vision (POVa), FIT Brno University of Technology (2026)  
**Author:** BingCong Chen (xchenbi00)  
**Instructor:** Ing. Martin Kostelník  

A modular, real-time monocular hand perception and touchless human-computer interaction (HCI) system integrating:
1. **Stage 1 — Hand Detection:** User-disjoint fine-tuned **YOLOv8n** (`99.74% mAP@0.5` on HaGRID).
2. **Stage 2 — Static Gesture Recognition:** **ResNet-18** RGB classifier (`99.89%` clean / `99.68%` motion-blur Macro-F1) benchmarked against scale- & rotation-invariant geometric MLP/SVM classifiers.
3. **Stage 3 — 21-Keypoint Pose Estimation:** Custom **DSNT Heatmap + Wing & Kinematic Bone Loss** (`90.52% PCK@0.2`, `7.90 px EPE` on FreiHAND), outperforming Direct FC regression and MediaPipe under 15%–30% occlusion.
4. **Stage 4 — Dynamic Gesture Recognition & Live HCI:** **Hybrid 1D-CNN + BiLSTM + Temporal Attention** (`100.00%` test accuracy on 300-clip 6-class dataset, `0.85 ms` CPU latency) coupled with a 2D constant-velocity **Kalman Filter** and non-blocking macOS media control (`~18.4 FPS` CPU).

---

## Project Structure

```text
pova-hand-hci/
├── notebooks/
│   ├── 01_train_yolo_resnet.ipynb              # Colab L4: YOLOv8n + ResNet-18 + stress tests
│   └── 02_train_keypoints_and_ablation.ipynb   # Colab L4: FreiHAND DSNT/FC/MP + HaGRID grand ablation
├── src/
│   ├── record_dynamic_gestures.py              # Interactive 300-clip dynamic gesture recorder
│   ├── train_dynamic_gestures.py               # 1D-CNN vs BiLSTM vs Hybrid CNN-BiLSTM ablation
│   └── realtime_demo.py                        # End-to-end live webcam HCI demo + Kalman Filter
├── weights/                                    # Trained PyTorch (.pt) & MediaPipe (.task) checkpoints
├── results/                                    # Quantitative JSON metrics, plots, and demo screenshots
├── report/
│   └── POVa_Technical_Report.pdf               # Full technical report
├── requirements.txt
└── README.md
```

---

## Quick Start (Reproducing Live Demo & Dynamic Training)

### 1. Environment Setup
```bash
conda create -n pova python=3.11 -y
conda activate pova
pip install -r requirements.txt
```

### 2. Run End-to-End Real-Time Webcam Demo
```bash
python src/realtime_demo.py
```
**Interactive Hotkeys** (click video window first, English keyboard layout):
- `[b]` Toggle 21-keypoint backend (**MediaPipe** vs. **Custom DSNT**)
- `[k]` Toggle 2D constant-velocity **Kalman Filter** ON/OFF
- `[m]` Toggle **macOS OS Media Control** ON/OFF (starts OFF for safety)
- `[s]` Save screenshot to `results/`
- `[q]` Quit

### 3. Reproduce Dynamic Gesture Ablation
```bash
python src/train_dynamic_gestures.py
```

---

## Summary of Key Quantitative Results

| Task & Model | Primary Metric | Occlusion / Stress Robustness | Latency |
|---|---|---|---|
| **YOLOv8n Hand Detection** (HaGRID) | **99.74% mAP@0.5** (85.94% mAP@50:95) | Precision 99.45% / Recall 98.19% | 0.78 ms (L4 GPU) / 15.2 ms (CPU) |
| **DSNT + Wing/Bone Pose** (FreiHAND) | **90.52% PCK@0.2** (7.90 px EPE) | **74.27%** @15% occ / **39.82%** @30% occ | 1.45 ms (L4 GPU) / 12.3 ms (CPU) |
| **ResNet-18 Static RGB** (HaGRID) | **99.89% Macro-F1** | **90.48%** @15% occ / **99.68%** blur | 1.11 ms (L4 GPU) / 10.9 ms (CPU) |
| **Custom DSNT + Inv. MLP** (HaGRID) | 64.28% Macro-F1 | **53.71%** @15% occ / **34.75%** @30% occ | 2.40 ms (L4 GPU) |
| **Hybrid 1D-CNN + BiLSTM** (Dynamic) | **100.00% Macro-F1** (60 test clips) | Ambidextrous mirror augmentation | **0.85 ms (CPU)** |

---

## AI Tools Disclosure
Google Gemini was used for code scaffolding, debugging assistance, and English text editing. All dataset collection, model training, evaluations, and experimental verification were conducted independently by the author.
