# WiFi CSI Sensing with ESP32

A complete, production-ready pipeline for capturing **Channel State Information
(CSI)** from WiFi signals using an ESP32 microcontroller and storing the
measurements for offline analysis or real-time human activity recognition (HAR).

---

## Repository Structure

```
wifi_sensing_esp32/
├── firmware/
│   └── esp32_csi_capture/
│       ├── esp32_csi_capture.ino   # Main Arduino sketch
│       └── csi_config.h            # All tunable parameters
├── python/
│   ├── csi_logger.py               # Serial data logger (run on laptop)
│   └── requirements.txt
├── data/                           # Created automatically at runtime
│   └── raw/
│       └── session_YYYYMMDD_HHMM/
│           ├── csi_0001.csv
│           ├── csi_0002.csv
│           └── ...
└── README.md
```

---

## How It Works

```
┌─────────────────────────────────────────────────────────────┐
│  2.4 GHz WiFi traffic (beacons, data frames from any AP)    │
└──────────────────────────┬──────────────────────────────────┘
                           │ over-the-air
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  ESP32 (promiscuous + CSI mode)                             │
│  • Captures I/Q CSI for every received 802.11 frame         │
│  • Packages metadata + raw CSI into CSV lines               │
│  • Streams lines at 921 600 baud over USB-UART              │
└──────────────────────────┬──────────────────────────────────┘
                           │ USB cable
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  Laptop – csi_logger.py                                     │
│  • Parses and validates each CSV line                       │
│  • Rotates output files at a configurable packet count      │
│  • Writes to  data/raw/session_YYYYMMDD_HHMM/csi_NNNN.csv  │
└─────────────────────────────────────────────────────────────┘
```

---

## Hardware Requirements

| Component | Details |
|-----------|---------|
| **ESP32 DevKit V1** | Any ESP32 module with a USB-UART bridge (CP2102, CH340, …) |
| **USB cable** | Micro-USB **data** cable (not charge-only) |
| **WiFi access point** | A 2.4 GHz AP generating traffic on the chosen channel |
| **Laptop / PC** | Windows / macOS / Linux with Python ≥ 3.9 |

### Physical connection

```
ESP32 DevKit V1  ──[Micro-USB data cable]──  Laptop USB port
```

No additional wiring is required. The USB cable provides power and the
bidirectional UART link used for CSI data streaming.

### Finding your router's channel

| OS | Command |
|----|---------|
| Windows | `netsh wlan show networks mode=bssid` |
| macOS | Hold **Option** and click the Wi-Fi menu icon |
| Linux | `iw dev wlan0 info` or `iwlist wlan0 scanning` |

Set `CSI_WIFI_CHANNEL` in `csi_config.h` to match that value.

---

## 1 · Flashing the Firmware

### Option A — Arduino IDE (recommended for beginners)

1. Install [Arduino IDE 2.x](https://www.arduino.cc/en/software).
2. Add the ESP32 board package:
   - Open **File → Preferences**.
   - Add this URL to *Additional boards manager URLs*:
     ```
     https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
     ```
   - Open **Tools → Board → Boards Manager**, search for `esp32`, and install
     **esp32 by Espressif Systems** (version **2.x** recommended).
3. Open `firmware/esp32_csi_capture/esp32_csi_capture.ino` in Arduino IDE.
4. Configure the board:
   - **Board**: `ESP32 Dev Module`
   - **Upload Speed**: `921600`
   - **Port**: the COM / tty device for your ESP32
5. Click **Upload** (→).

> **Arduino-ESP32 3.x (IDF 5.x) note**: The `wifi_csi_info_t.buf` field is
> `int8_t*` in IDF 5.x instead of `uint8_t[128]` in IDF 4.x.  The firmware
> uses `memcpy` which is agnostic to signedness, so it compiles and runs
> correctly on both versions.

### Option B — PlatformIO (recommended for development)

1. Install the [PlatformIO extension for VS Code](https://platformio.org/install/ide?install=vscode).
2. Add a `platformio.ini` in the project root:
   ```ini
   [env:esp32dev]
   platform      = espressif32
   board         = esp32dev
   framework     = arduino
   monitor_speed = 921600
   upload_speed  = 921600
   build_flags   = -DCORE_DEBUG_LEVEL=0
   ```
3. Place the `firmware/esp32_csi_capture/` sources in PlatformIO's `src/`.
4. Click **Build** (✓) then **Upload** (→) in the PlatformIO sidebar.

### Verifying the firmware

Open any serial monitor at **921 600 baud**.  Expected output:

```
# ESP32 CSI Capture Firmware v1.0
# Columns:
#   type,timestamp_us,rssi,rate,sig_mode,mcs,bandwidth,...
# WiFi ready – monitoring channel 6
# CSI capture enabled
# Setup complete – streaming CSI frames
CSI,1748000123456,-55,11,1,7,0,1,0,0,0,0,0,-95,0,6,0,98765,0,1500,0,AA:BB:CC:DD:EE:FF,128,3,-5,2,-4,...
# STATUS uptime_ms=5001 recv=42 drop=0 queue_depth=0
```

> **No CSI lines appearing?**  Ensure there is active WiFi traffic on the
> monitored channel (your router sends beacons every 100 ms; a phone
> streaming video produces data frames continuously).  You can verify by
> running `ping <router-ip>` from a separate device.

---

## 2 · Firmware Configuration

All parameters live in `firmware/esp32_csi_capture/csi_config.h`.
Edit and re-flash after any change.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CSI_WIFI_CHANNEL` | `6` | 2.4 GHz channel to monitor (1–13) |
| `CSI_WIFI_SECOND_CHANNEL` | `NONE` | Extension channel for HT40 |
| `CSI_SERIAL_BAUDRATE` | `921600` | UART speed – match the Python logger |
| `CSI_ENABLE_LLTF` | `true` | Long Training Field (52 data subcarriers) |
| `CSI_ENABLE_HTLTF` | `true` | HT Long Training Field (adds 56 subcarriers) |
| `CSI_ENABLE_STBC_HTLTF2` | `false` | STBC HT-LTF2 (rarely needed) |
| `CSI_CHANNEL_FILTER_EN` | `false` | Hardware smoothing filter |
| `CSI_MAX_BUF_SIZE` | `384` | Max raw CSI bytes stored per frame |
| `CSI_QUEUE_SIZE` | `20` | FreeRTOS inter-task queue depth |
| `CSI_LINE_BUF_SIZE` | `2560` | Serial line assembly buffer (bytes) |
| `CSI_TASK_STACK_SIZE` | `4096` | Output task stack (bytes) |
| `CSI_TASK_PRIORITY` | `5` | Output task FreeRTOS priority |
| `CSI_TASK_CORE` | `1` | CPU core for the output task |
| `CSI_STATUS_INTERVAL_MS` | `5000` | Interval between STATUS comment lines |

---

## 3 · Running the Python Logger

### Installation

```bash
cd python
pip install -r requirements.txt
```

Python ≥ 3.9 is required.

### Usage

```bash
# Discover available serial ports
python csi_logger.py --list-ports

# Minimal – specify port only
python csi_logger.py -p COM3          # Windows
python csi_logger.py -p /dev/ttyUSB0 # Linux / macOS

# Full options
python csi_logger.py \
    -p COM3 \
    -b 921600 \
    -o data/raw \
    --pkt-per-file 5000 \
    --session experiment_sitting_vs_walking
```

### Command-line reference

| Flag | Default | Description |
|------|---------|-------------|
| `-p`, `--port` | *(required)* | Serial port |
| `-b`, `--baudrate` | `921600` | Baud rate (must match firmware) |
| `-o`, `--output` | `data/raw` | Base directory for session folders |
| `--pkt-per-file` | `10000` | Rotate CSV after this many packets |
| `--session` | `session_YYYYMMDD_HHMM` | Session folder name override |
| `--list-ports` | — | Print detected ports and exit |

### Example console output

```
[INFO ] Port       : COM3 @ 921600 baud
[INFO ] Session    : data\raw\session_20260516_1430
[INFO ] Pkt/file   : 10,000
[INFO ] Press Ctrl+C to stop.

[ESP32] # ESP32 CSI Capture Firmware v1.0
[ESP32] # WiFi ready – monitoring channel 6
[INFO ] Opened data\raw\session_20260516_1430\csi_0001.csv
[12:30:15] ok=   1,000  err=    0  comments=   3  file=csi_0001.csv  pkt_in_file=1,000
[ESP32] # STATUS uptime_ms=10001 recv=2134 drop=0 queue_depth=0
```

Press **Ctrl+C** to stop. The current file is flushed and closed cleanly.

---

## 4 · Data Format

### Serial wire format

One line per CSI frame, prefixed `CSI,`:

```
CSI,<timestamp_us>,<rssi>,<rate>,<sig_mode>,<mcs>,<bandwidth>,
    <smoothing>,<not_sounding>,<aggregation>,<stbc>,<fec_coding>,<sgi>,
    <noise_floor>,<ampdu_cnt>,<channel>,<secondary_channel>,
    <local_timestamp>,<ant>,<sig_len>,<rx_state>,
    <mac_src>,<csi_len>,<csi[0]>,<csi[1]>,...,<csi[N-1]>
```

Lines starting with `#` are human-readable comments from the firmware.

### CSV column schema

| Column | Type | Description |
|--------|------|-------------|
| `type` | str | Always `CSI` |
| `timestamp_us` | uint64 | ESP32 monotonic timer (µs since boot) |
| `rssi` | int8 | Received signal strength (dBm) |
| `rate` | uint8 | Legacy PHY rate index |
| `sig_mode` | uint8 | 0=non-HT · 1=HT · 3=VHT |
| `mcs` | uint8 | MCS index (0–7 for HT) |
| `bandwidth` | uint8 | 0=20 MHz · 1=40 MHz |
| `noise_floor` | int8 | Estimated noise floor (dBm) |
| `channel` | uint8 | Primary WiFi channel |
| `mac_src` | str | Transmitter MAC – `AA:BB:CC:DD:EE:FF` |
| `csi_len` | uint16 | Number of raw CSI bytes that follow |
| `csi_i_0` … `csi_q_N` | int8 | Raw I/Q pairs for each subcarrier |

### Subcarrier mapping (20 MHz LLTF)

The LLTF for a 20 MHz channel produces 64 complex subcarriers (128 bytes).
Only 52 carry data; the rest are null (DC + guard bands):

```
Index range   Subcarrier type
-32 … -27     Left guard (null)
-26 … -1      Data subcarriers  (26)
 0            DC null
+1 … +26      Data subcarriers  (26)
+27 … +31     Right guard (null)
```

Indices in the CSI buffer start at the most-negative subcarrier (−32 → index 0).

---

## 5 · Post-processing Snippet

```python
import numpy as np
import pandas as pd

df = pd.read_csv("data/raw/session_20260516_1430/csi_0001.csv")

# Number of metadata columns (everything before the I/Q data)
N_META = 23

# Extract raw I/Q values as float
csi_raw = df.iloc[:, N_META:].values.astype(float)   # shape: (packets, 2*n_sub)

n_sub = csi_raw.shape[1] // 2
iq = csi_raw[:, : n_sub * 2].reshape(-1, n_sub, 2)   # (packets, subcarriers, 2)

amplitude = np.sqrt(iq[..., 0] ** 2 + iq[..., 1] ** 2)  # (packets, subcarriers)
phase      = np.arctan2(iq[..., 1], iq[..., 0])           # (packets, subcarriers)

print(f"Captured {len(df)} packets × {n_sub} subcarriers")
print(f"Mean amplitude per subcarrier:\n{amplitude.mean(axis=0)}")
```

---

## 6 · Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| No `CSI,` lines in serial monitor | No WiFi traffic on the channel | Change channel or generate traffic (`ping`, video stream) |
| `drop>0` in STATUS lines | Queue overflowing (output too slow) | Reduce CSI packet rate or increase `CSI_QUEUE_SIZE` |
| Garbled / missing bytes in Python | Wrong baud rate | Ensure both sides use **921 600** |
| `SerialException` on logger start | Wrong port or missing USB driver | Install CP2102 / CH340 driver; re-check port name |
| `csi_len=0` on every frame | CSI not capturing HT frames | Point ESP32 at a channel with active 802.11n traffic |
| All `rssi=−128` | Packet filtered before CSI extraction | Normal for some frame types; filter by RSSI in post-processing |
| Python logger shows only comments | ESP32 not yet capturing | Wait 2–5 s after flashing; check channel config |

---
