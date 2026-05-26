#pragma once

// =============================================================================
//  ESP32 CSI Capture – Configuration
//  Edit this file to match your hardware setup and capture requirements.
// =============================================================================


// -----------------------------------------------------------------------------
//  WiFi / Channel
// -----------------------------------------------------------------------------

/**
 * 2.4 GHz WiFi channel to monitor (1–13).
 * Must match the operating channel of your router / AP.
 * Run `iw dev` (Linux) or check your router admin page to find the channel.
 */
#define CSI_WIFI_CHANNEL         1
/**
 * Extension channel for HT40 (40 MHz) mode.
 *   WIFI_SECOND_CHAN_NONE  – 20 MHz only (safest, most compatible)
 *   WIFI_SECOND_CHAN_ABOVE – 40 MHz, extension above primary channel
 *   WIFI_SECOND_CHAN_BELOW – 40 MHz, extension below primary channel
 */
#define CSI_WIFI_SECOND_CHANNEL  WIFI_SECOND_CHAN_NONE


// -----------------------------------------------------------------------------
//  Serial / UART
// -----------------------------------------------------------------------------

/**
 * UART baud rate for CSI data streaming.
 * 921600 bps gives ~115 KB/s throughput – sufficient for 20 MHz LLTF frames.
 * The Python logger must use the same value (-b / --baudrate).
 */
#define CSI_SERIAL_BAUDRATE      921600


// -----------------------------------------------------------------------------
//  CSI Feature Flags (passed to wifi_csi_config_t)
// -----------------------------------------------------------------------------

/** Capture Legacy Long Training Field (LLTF).
 *  Always enable; provides CSI for all 52 data subcarriers. */
#define CSI_ENABLE_LLTF          true

/** Capture HT Long Training Field (HT-LTF).
 *  Enable for 802.11n (HT) packets; adds 56 more subcarrier measurements. */
#define CSI_ENABLE_HTLTF         true

/** Capture STBC HT Long Training Field 2.
 *  Only needed for STBC spatial streams; leave false unless you know why. */
#define CSI_ENABLE_STBC_HTLTF2   false

/** Merge LLTF into HT-LTF output when HT-LTF is unavailable (non-HT packets). */
#define CSI_LTF_MERGE_EN         true

/** Apply ESP32 hardware channel-smoothing filter before delivering CSI.
 *  Reduces noise but may obscure fine-grained amplitude variations. */
#define CSI_CHANNEL_FILTER_EN    false


// -----------------------------------------------------------------------------
//  Buffer and Queue Sizing
// -----------------------------------------------------------------------------

/**
 * Maximum bytes of raw CSI data stored per frame in the FreeRTOS queue.
 *
 * Size guide:
 *   LLTF  20 MHz → 128 bytes (64 subcarriers × I + Q as int8)
 *   HT-LTF 20 MHz → 128 bytes
 *   Combined 20 MHz → 256 bytes
 *   Combined 40 MHz → up to 384 bytes
 *
 * 384 gives comfortable headroom for any 20/40 MHz combination.
 */
#define CSI_MAX_BUF_SIZE         384

/**
 * Depth of the FreeRTOS queue that bridges the CSI callback (WiFi task) and
 * the serial output task.  Increase if you see drop>0 in STATUS lines.
 */
#define CSI_QUEUE_SIZE           20

/**
 * Size of the static line-assembly buffer used by the output task (bytes).
 *
 * Worst-case line length:
 *   Metadata  : ~300 chars
 *   CSI values: 384 int8 values × 5 chars (",−128") = 1920 chars
 *   Total      : ~2220 chars  →  use 2560 for 15 % headroom.
 */
#define CSI_LINE_BUF_SIZE        2560


// -----------------------------------------------------------------------------
//  FreeRTOS Task
// -----------------------------------------------------------------------------

/** Stack allocation for the CSI serial-output task (bytes). */
#define CSI_TASK_STACK_SIZE      4096

/**
 * Task priority (0 = idle, configMAX_PRIORITIES-1 = highest).
 * WiFi task runs at 23.  Set output task lower so it doesn't starve WiFi.
 */
#define CSI_TASK_PRIORITY        5

/** CPU core for the output task (0 or 1).  WiFi runs on core 0 by default. */
#define CSI_TASK_CORE            1


// -----------------------------------------------------------------------------
//  Diagnostics
// -----------------------------------------------------------------------------

/**
 * Interval (ms) between STATUS comment lines sent over serial.
 * Set to 0 to disable status lines entirely.
 */
#define CSI_STATUS_INTERVAL_MS   5000
