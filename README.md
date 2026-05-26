# Device-Free Human Activity Recognition using WiFi CSI

Two-track WiFi sensing pipeline for human activity recognition:

- **Track A — NTU-Fi HAR** (public benchmark): 6-class recognition from Intel 5300-style CSI (box, circle, clean, fall, run, walk)
- **Track B — ESP32 CSI** (self-collected): 4-class recognition using an ESP32 microcontroller (box, circle, still, walk)

Both tracks evaluate kNN, Logistic Regression, Random Forest, SVM, MLP, XGBoost, CatBoost, and CNN models through a unified feature-extraction pipeline (statistical moments + FFT descriptors) followed by PCA whitening.

---

## Repository Structure

```
project/
├── data/
│   ├── raw/           ← downloaded NTU-Fi dataset
│   └── processed/     ← auto-generated cached .npy arrays
├── src/
│   ├── data/
│   │   ├── loader.py           NTU-Fi dataset loading
│   │   ├── esp32_loader.py     ESP32 .mat loading & windowing
│   │   ├── csi_utils.py        signal processing utilities
│   │   └── windowing.py        sliding-window segmentation
│   ├── features/
│   │   └── pipeline.py         extract_features() + extract_esp32_features()
│   ├── models/
│   │   ├── baselines.py        kNN/LogReg/RF/SVM/MLP/XGBoost/CatBoost pipelines
│   │   ├── cnn_model.py        CSI_CNN for NTU-Fi (3×114×100)
│   │   └── esp32_cnn.py        ESP32_CNN lightweight model (1×52×W)
│   └── evaluation/             metrics and cross-env splits
├── experiments/
│   ├── run_baselines.py        NTU-Fi: all 7 classifiers → results/baselines_results.csv
│   ├── run_cnn.py              NTU-Fi CNN training
│   ├── run_cross_env.py        NTU-Fi: standard/kfold/holdout strategies
│   ├── run_failure_cases.py    NTU-Fi: noise robustness + learning curve
│   ├── run_inference_latency.py  NTU-Fi: per-sample CPU latency benchmark
│   ├── run_esp32_train.py      ESP32 CNN k-fold CV + final checkpoint
│   ├── run_esp32_cross_env.py  ESP32: cross-env evaluation
│   ├── run_esp32_failure_cases.py  ESP32: noise robustness + learning curve
│   └── run_esp32_inference_latency.py  ESP32: latency benchmark
├── notebooks/
│   ├── eda.ipynb                    NTU-Fi exploratory data analysis
│   ├── ntu_fi_har_benchmark.ipynb   Full NTU-Fi model comparison (all 7 + CNN)
│   └── esp32_csi_benchmark.ipynb    Full ESP32 model comparison
├── paper/
│   ├── main.tex                IEEE-style conference paper (IEEEtran)
│   └── refs.bib                BibTeX bibliography (14 references)
├── wifi_sensing_esp32/
│   ├── firmware/               Arduino sketch for ESP32
│   └── python/                 Data collection & export scripts
├── checkpoints/                trained model .pt files
├── results/                    auto-generated plots and CSVs
├── requirements.txt
└── Makefile
```

---

## Dataset A — NTU-Fi HAR (Intel 5300 / SenseFi)

**Source:** Yang et al., 2023 — SenseFi benchmark

| Property | Value |
|---|---|
| Activities | 6: box, circle, clean, fall, run, walk |
| Antennas | 3 Tx–Rx pairs |
| Subcarriers | 114 OFDM subcarriers |
| Time steps | 500 (downsampled from 2000) |
| Train samples | 936 |
| Test samples | 264 |

### Download

**Step 1.** Download the processed dataset from Google Drive:

> **https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt**

**Step 2.** Inside the archive, find the folder `NTU-Fi_HAR/` (it is under `Benchmark/Data/` in the zip).

**Step 3.** Place it so the layout matches:

```
data/raw/NTU-Fi_HAR/
    train_amp/
        box/     *.mat
        circle/  *.mat
        clean/   *.mat
        fall/    *.mat
        run/     *.mat
        walk/    *.mat
    test_amp/
        box/     *.mat
        ...
```

No further preprocessing is required — the loader handles downsampling and normalization.

---

## Dataset B — ESP32 Self-Collected CSI

CSI recordings captured with an ESP32 dev board running the custom firmware.  
4 activities: **box, circle, still, walk**.

### Hardware

| Component | Recommendation |
|---|---|
| ESP32 board | ESP32-DevKitC V4 or equivalent (I used a DevKit V1) |
| USB cable | USB-A to Micro-USB (data-capable) |
| Router / AP | Any 2.4 GHz 802.11n access point |

### Step 1 — Flash the Firmware

Open `wifi_sensing_esp32/firmware/esp32_csi_capture/esp32_csi_capture.ino` in the Arduino IDE and flash it to the ESP32:

1. Install **Arduino ESP32 core** ≥ 2.0: https://docs.espressif.com/projects/arduino-esp32
2. Board: *ESP32 Dev Module*; Upload speed: 921600
3. Edit `csi_config.h` if needed (e.g. change the Wi-Fi Channel or `BAUD_RATE`)
4. Flash and open Serial Monitor to verify CSI lines appear

### Step 2 — Stream & Log CSI to Disk

From `wifi_sensing_esp32/python/`:

```bash
pip install -r requirements.txt

# List available serial ports
python csi_logger.py --list-ports

# Log CSI from port COM3 (Windows)
python csi_logger.py -p COM3 --session session_001 --label csi_test
# Files written to:  data/raw/session_001/csi_test.csv
```

The logger rotates files every 5 000 packets by default.

### Step 3 — Record Labeled Activity CSVs

Use `csi_record.py` to capture a fixed-duration session with an activity label:

```bash
# 60-second "walk" session
python csi_record.py --label walk --duration 60 --session session_001 -p COM3

# 30-second "still" session
python csi_record.py --label still --duration 30 --session session_001 -p COM3
```

Any label name is supported
Output: `data/recordings/<session>/<label>.csv`

### Step 4 — Visualize Live Heatmap

```bash
# Real-time subcarrier-vs-time amplitude heatmap
python csi_live.py -p COM3

# Filter to data subcarriers only (52 of 64)
python csi_live.py -p COM3 --data-only

# Save live stream to CSV
python csi_live.py -p COM3 --save data/raw/live/session_live.csv
```

### Step 5 — Export CSVs to Windowed .mat Files

```bash
# 300-packet windows, 50 % overlap
python csi_export.py data/recordings/walk/   --window-packets 300 --overlap 0.5
python csi_export.py data/recordings/box/    --window-packets 300 --overlap 0.5
python csi_export.py data/recordings/circle/ --window-packets 300 --overlap 0.5
python csi_export.py data/recordings/still/  --window-packets 300 --overlap 0.5
```

Each `.mat` file contains:
- `csi_amp` — float32 `(52, window_size)` amplitude (CNN-ready)
- `csi_iq`  — raw I/Q data
- `label`   — activity string
- `rssi`, `timestamps`, `packet_rate`

Expected output layout:

```
wifi_sensing_esp32/python/data/recordings/
    box/mat/     box_00000.mat  box_00001.mat  …
    circle/mat/  circle_00000.mat  …
    still/mat/   still_00000.mat   …
    walk/mat/    walk_00000.mat    …
```

### Step 6 — Plot a Recorded Session

```bash
python csi_plot.py data/recordings/walk/walk_000.csv
```

### Step 7 — Train & Evaluate Models

**Option A — Notebook (recommended)**

Open `notebooks/esp32_csi_benchmark.ipynb` and run all cells.  
Trains XGBoost, CatBoost, MLP, Mini Transformer, and ESP32_CNN with
stratified 5-fold CV and saves the best checkpoint to `checkpoints/`.

**Option B — Script**

```bash
# From project root:
python experiments/run_esp32_train.py
python experiments/run_esp32_train.py --epochs 100 --k 5 --batch 32
python experiments/run_esp32_train.py --data-root wifi_sensing_esp32/python/data/recordings
```

Outputs:
- `checkpoints/esp32_cnn_best.pt` — best model checkpoint
- `results/esp32_cv_results.csv`  — per-fold metrics
- `results/esp32_confusion.png`   — confusion matrix

---

## Environment Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

`requirements.txt` now includes `xgboost>=2.0` and `catboost>=1.2` — no separate install needed.

For GPU-accelerated training, install PyTorch with CUDA separately:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

ESP32 serial tools:
```bash
pip install pyserial
```

---

## Running Experiments

### NTU-Fi HAR

| Task | Command |
|---|---|
| All 7 classifiers (baseline) | `python experiments/run_baselines.py` |
| CNN training | `python experiments/run_cnn.py` |
| Cross-env evaluation | `python experiments/run_cross_env.py` |
| Failure cases (noise + learning curve) | `python experiments/run_failure_cases.py` |
| Inference latency benchmark | `python experiments/run_inference_latency.py` |

Notebooks:

| Task | Notebook |
|---|---|
| Exploratory data analysis | `notebooks/eda.ipynb` |
| Full model benchmark | `notebooks/ntu_fi_har_benchmark.ipynb` |

### ESP32 CSI

| Task | Command |
|---|---|
| CNN k-fold CV + checkpoint | `python experiments/run_esp32_train.py` |
| Cross-env evaluation | `python experiments/run_esp32_cross_env.py` |
| Failure cases | `python experiments/run_esp32_failure_cases.py` |
| Inference latency | `python experiments/run_esp32_inference_latency.py` |

Full benchmark notebook: `notebooks/esp32_csi_benchmark.ipynb`

## Model Overview

Results are from `experiments/run_baselines.py` on the NTU-Fi HAR test split
(PCA-100, sliding window W=100, stride=50).

| Model | Accuracy | Macro-F1 | Latency (ms) | Notes |
|---|---|---|---|---|
| SVM (RBF) | **0.9819** | **0.9819** | 0.87 | Best overall |
| MLP (sklearn) | 0.9516 | 0.9515 | 0.76 | 3-layer FC, Adam |
| XGBoost | 0.9407 | 0.9405 | 2.67 | 200 estimators |
| CatBoost | 0.9398 | 0.9396 | 2.12 | 500 iterations |
| kNN (k=5) | 0.9390 | 0.9389 | 3.77 | Euclidean |
| Random Forest | 0.9104 | 0.9101 | 58.95 | 100 trees |
| Logistic Regression | 0.9066 | 0.9068 | 0.61 | L2, C=1 |
| CSI_CNN | – | – | 3.96 | Run `experiments/run_cnn.py` for accuracy |
| ESP32_CNN | – | – | – | Run `experiments/run_esp32_train.py` |

*ESP32 track results require self-collected data in `wifi_sensing_esp32/python/data/recordings/`.*

---

## Paper

An IEEE-style conference paper reporting all experimental results is in [`paper/main.tex`](paper/main.tex), and also its PDF equivalent.

```
