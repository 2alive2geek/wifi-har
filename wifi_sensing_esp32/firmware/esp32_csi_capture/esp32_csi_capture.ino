/**
 * esp32_csi_capture.ino
 * =====================
 * ESP32 WiFi CSI (Channel State Information) capture firmware.
 *
 * Operation
 * ---------
 * 1. Initialises the ESP32 WiFi stack in station mode (no AP association).
 * 2. Enables promiscuous mode so every over-the-air frame on the configured
 *    channel triggers a CSI measurement.
 * 3. Registers a CSI callback that pushes each measurement into a FreeRTOS
 *    queue without blocking the WiFi task.
 * 4. A dedicated output task drains the queue and serialises frames as
 *    comma-separated lines over UART at 921 600 baud.
 *
 * Compatibility
 * -------------
 * Tested with Arduino-ESP32 core 2.x (ESP-IDF 4.4.x).
 * For Arduino-ESP32 3.x (ESP-IDF 5.x) see the IDF-version guards below.
 *
 * Output format (one line per CSI frame)
 * ---------------------------------------
 * CSI,<timestamp_us>,<rssi>,<rate>,<sig_mode>,<mcs>,<bandwidth>,
 *     <smoothing>,<not_sounding>,<aggregation>,<stbc>,<fec_coding>,<sgi>,
 *     <noise_floor>,<ampdu_cnt>,<channel>,<secondary_channel>,
 *     <local_timestamp>,<ant>,<sig_len>,<rx_state>,
 *     <mac_src>,<csi_len>,<csi[0]>,<csi[1]>,...,<csi[N-1]>
 *
 * Lines starting with '#' are human-readable comments / status messages.
 */

#include <Arduino.h>
#include <WiFi.h>
#include "esp_wifi.h"
#include "esp_wifi_types.h"
#include "esp_idf_version.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

#include "csi_config.h"

// =============================================================================
//  Data Structures
// =============================================================================

/**
 * CsiFrame – a self-contained copy of one CSI measurement.
 *
 * All fields are value-copied inside the interrupt-safe CSI callback so the
 * WiFi driver's buffer can be reused immediately after the callback returns.
 */
typedef struct {
    uint64_t timestamp_us;        // esp_timer_get_time() at callback entry
    int8_t   rssi;                // received signal strength (dBm)
    uint8_t  rate;                // legacy data-rate index
    uint8_t  sig_mode;            // 0=non-HT  1=HT  3=VHT
    uint8_t  mcs;                 // MCS index (HT/VHT)
    uint8_t  bandwidth;           // 0=20 MHz  1=40 MHz
    uint8_t  smoothing;           // spatial smoothing applied by AP
    uint8_t  not_sounding;        // 1 = not a sounding PPDU
    uint8_t  aggregation;         // 1 = A-MPDU
    uint8_t  stbc;                // space-time block coding streams
    uint8_t  fec_coding;          // 0=BCC  1=LDPC
    uint8_t  sgi;                 // 1 = short guard interval
    int8_t   noise_floor;         // estimated noise floor (dBm)
    uint8_t  ampdu_cnt;           // A-MPDU sub-frame count
    uint8_t  channel;             // primary channel number
    uint8_t  secondary_channel;   // extension channel (0=none 1=above 2=below)
    uint32_t local_timestamp;     // WiFi driver's internal timestamp (µs)
    uint8_t  ant;                 // antenna index
    uint16_t sig_len;             // PPDU length (bytes)
    uint8_t  rx_state;            // PHY RX state at frame end
    uint8_t  mac[6];              // transmitter MAC address
    uint16_t csi_len;             // number of valid bytes in csi_buf
    int8_t   csi_buf[CSI_MAX_BUF_SIZE]; // raw I/Q pairs: I0,Q0,I1,Q1,...
} CsiFrame;


// =============================================================================
//  Globals
// =============================================================================

static QueueHandle_t s_csi_queue  = nullptr;
static char          s_line_buf[CSI_LINE_BUF_SIZE];  // output assembly buffer

// Simple counters – displayed in STATUS lines.
// Occasional cross-core reads without a mutex are acceptable for display-only
// counters; a torn read will at worst show a slightly stale value.
static volatile uint32_t s_recv_count = 0;  // frames enqueued successfully
static volatile uint32_t s_drop_count = 0;  // frames dropped (queue full)


// =============================================================================
//  CSI Callback  (called from the WiFi task, NOT from an ISR)
// =============================================================================

static void csi_callback(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf || info->len == 0) return;

    CsiFrame frame;

    // --- Timing ---
    frame.timestamp_us = (uint64_t)esp_timer_get_time();

    // --- PHY metadata (wifi_pkt_rx_ctrl_t bit-fields) ---
    frame.rssi              = info->rx_ctrl.rssi;
    frame.rate              = info->rx_ctrl.rate;
    frame.sig_mode          = info->rx_ctrl.sig_mode;
    frame.mcs               = info->rx_ctrl.mcs;
    frame.bandwidth         = info->rx_ctrl.cwb;          // 0=20 MHz, 1=40 MHz
    frame.smoothing         = info->rx_ctrl.smoothing;
    frame.not_sounding      = info->rx_ctrl.not_sounding;
    frame.aggregation       = info->rx_ctrl.aggregation;
    frame.stbc              = info->rx_ctrl.stbc;
    frame.fec_coding        = info->rx_ctrl.fec_coding;
    frame.sgi               = info->rx_ctrl.sgi;
    frame.noise_floor       = info->rx_ctrl.noise_floor;
    frame.ampdu_cnt         = info->rx_ctrl.ampdu_cnt;
    frame.channel           = info->rx_ctrl.channel;
    frame.secondary_channel = info->rx_ctrl.secondary_channel;
    frame.local_timestamp   = info->rx_ctrl.timestamp;
    frame.ant               = info->rx_ctrl.ant;
    frame.sig_len           = info->rx_ctrl.sig_len;
    frame.rx_state          = info->rx_ctrl.rx_state;

    // --- Source MAC ---
    memcpy(frame.mac, info->mac, 6);

    // --- CSI raw data ---
    // IDF 4.x: info->len is uint8_t, info->buf is uint8_t[128]
    // IDF 5.x: info->len is uint16_t, info->buf is int8_t*
    // memcpy handles both since it works on raw bytes.
    uint16_t csi_bytes = (uint16_t)info->len;
    if (csi_bytes > CSI_MAX_BUF_SIZE) {
        csi_bytes = CSI_MAX_BUF_SIZE;
    }
    frame.csi_len = csi_bytes;
    memcpy(frame.csi_buf, info->buf, csi_bytes);

    // --- Enqueue (non-blocking; drop frame rather than stall WiFi task) ---
    if (xQueueSend(s_csi_queue, &frame, 0) == pdTRUE) {
        s_recv_count++;
    } else {
        s_drop_count++;
    }
}


// =============================================================================
//  Serial Output Task
// =============================================================================

static void csi_output_task(void *arg)
{
    CsiFrame frame;

    for (;;) {
        // Block indefinitely until a frame is available.
        if (xQueueReceive(s_csi_queue, &frame, portMAX_DELAY) != pdTRUE) {
            continue;
        }

        int n   = 0;
        int cap = CSI_LINE_BUF_SIZE;

        // --- Metadata fields ---
        n += snprintf(s_line_buf + n, cap - n,
            "CSI"
            ",%llu"    // timestamp_us
            ",%d"      // rssi
            ",%u"      // rate
            ",%u"      // sig_mode
            ",%u"      // mcs
            ",%u"      // bandwidth
            ",%u"      // smoothing
            ",%u"      // not_sounding
            ",%u"      // aggregation
            ",%u"      // stbc
            ",%u"      // fec_coding
            ",%u"      // sgi
            ",%d"      // noise_floor
            ",%u"      // ampdu_cnt
            ",%u"      // channel
            ",%u"      // secondary_channel
            ",%u"      // local_timestamp
            ",%u"      // ant
            ",%u"      // sig_len
            ",%u"      // rx_state
            ",%02X:%02X:%02X:%02X:%02X:%02X"   // mac_src
            ",%u",     // csi_len
            (unsigned long long)frame.timestamp_us,
            (int)frame.rssi,
            (unsigned)frame.rate,
            (unsigned)frame.sig_mode,
            (unsigned)frame.mcs,
            (unsigned)frame.bandwidth,
            (unsigned)frame.smoothing,
            (unsigned)frame.not_sounding,
            (unsigned)frame.aggregation,
            (unsigned)frame.stbc,
            (unsigned)frame.fec_coding,
            (unsigned)frame.sgi,
            (int)frame.noise_floor,
            (unsigned)frame.ampdu_cnt,
            (unsigned)frame.channel,
            (unsigned)frame.secondary_channel,
            (unsigned)frame.local_timestamp,
            (unsigned)frame.ant,
            (unsigned)frame.sig_len,
            (unsigned)frame.rx_state,
            frame.mac[0], frame.mac[1], frame.mac[2],
            frame.mac[3], frame.mac[4], frame.mac[5],
            (unsigned)frame.csi_len
        );

        // --- CSI raw bytes (I/Q interleaved: I0, Q0, I1, Q1, ...) ---
        for (int i = 0; i < (int)frame.csi_len && n < cap - 6; i++) {
            n += snprintf(s_line_buf + n, cap - n, ",%d", (int)frame.csi_buf[i]);
        }

        // --- Line terminator ---
        if (n < cap - 2) {
            s_line_buf[n++] = '\n';
            s_line_buf[n]   = '\0';
        } else {
            // Buffer too small – truncate safely (shouldn't happen with CSI_LINE_BUF_SIZE=2560)
            s_line_buf[cap - 2] = '\n';
            s_line_buf[cap - 1] = '\0';
        }

        Serial.print(s_line_buf);
    }
}


// =============================================================================
//  WiFi Initialisation
// =============================================================================

static void wifi_init()
{
    // Use the Arduino WiFi class to bring up the ESP-IDF WiFi stack without
    // connecting to any network.  This is the safest way to ensure all
    // internal resources (NVS, event loop, netif) are initialised correctly.
    WiFi.persistent(false);   // do not save credentials to flash
    WiFi.mode(WIFI_STA);      // initialise + start the WiFi stack
    // NOTE: do NOT call WiFi.disconnect(true) – the 'true' (wifioff) argument
    // shuts the stack back down, causing ESP_ERR_WIFI_NOT_STARTED (0x3001) on
    // every subsequent esp_wifi_* call.  persistent(false) is sufficient to
    // prevent credential saving without touching the stack state.
    delay(200);               // let the stack fully start

    // Set the channel we want to monitor.
    esp_err_t err = esp_wifi_set_channel(
        CSI_WIFI_CHANNEL,
        (wifi_second_chan_t)CSI_WIFI_SECOND_CHANNEL
    );
    if (err != ESP_OK) {
        Serial.printf("# WARN: esp_wifi_set_channel(%d) failed: 0x%x\n",
                      CSI_WIFI_CHANNEL, err);
    } else {
        Serial.printf("# WiFi ready – monitoring channel %d\n", CSI_WIFI_CHANNEL);
    }
}


// =============================================================================
//  CSI Initialisation
// =============================================================================

static void csi_init()
{
    // Enable promiscuous mode so the MAC layer processes every received frame,
    // not just those addressed to this device.
    esp_err_t err = esp_wifi_set_promiscuous(true);
    if (err != ESP_OK) {
        Serial.printf("# ERROR: esp_wifi_set_promiscuous failed: 0x%x\n", err);
        return;
    }

    // Configure which training fields to extract CSI from.
    // Zero-initialise first so any IDF-5.x-only fields default to safe values.
    wifi_csi_config_t csi_cfg = {};
    csi_cfg.lltf_en           = CSI_ENABLE_LLTF;
    csi_cfg.htltf_en          = CSI_ENABLE_HTLTF;
    csi_cfg.stbc_htltf2_en    = CSI_ENABLE_STBC_HTLTF2;
    csi_cfg.ltf_merge_en      = CSI_LTF_MERGE_EN;
    csi_cfg.channel_filter_en = CSI_CHANNEL_FILTER_EN;
    csi_cfg.manu_scale        = false;  // use automatic hardware scaling
    csi_cfg.shift             = 0;

    err = esp_wifi_set_csi_config(&csi_cfg);
    if (err != ESP_OK) {
        Serial.printf("# ERROR: esp_wifi_set_csi_config failed: 0x%x\n", err);
        return;
    }

    // Register our callback.
    err = esp_wifi_set_csi_rx_cb(csi_callback, nullptr);
    if (err != ESP_OK) {
        Serial.printf("# ERROR: esp_wifi_set_csi_rx_cb failed: 0x%x\n", err);
        return;
    }

    // Enable CSI collection.
    err = esp_wifi_set_csi(true);
    if (err != ESP_OK) {
        Serial.printf("# ERROR: esp_wifi_set_csi failed: 0x%x\n", err);
        return;
    }

    Serial.println("# CSI capture enabled");
}


// =============================================================================
//  Arduino entry points
// =============================================================================

void setup()
{
    Serial.begin(CSI_SERIAL_BAUDRATE);
    delay(500);  // let the USB-UART bridge enumerate on the host side

    // --- Firmware banner and column schema ---
    Serial.println("# ESP32 CSI Capture Firmware v1.0");
    Serial.println("# Columns:");
    Serial.println("#   type,timestamp_us,rssi,rate,sig_mode,mcs,bandwidth,");
    Serial.println("#   smoothing,not_sounding,aggregation,stbc,fec_coding,sgi,");
    Serial.println("#   noise_floor,ampdu_cnt,channel,secondary_channel,");
    Serial.println("#   local_timestamp,ant,sig_len,rx_state,");
    Serial.println("#   mac_src,csi_len,csi[0]..csi[N-1]");
    Serial.println("# Note: csi[] values are raw int8 I/Q pairs: I0,Q0,I1,Q1,...");

    // --- Create the inter-task queue BEFORE enabling the CSI callback ---
    s_csi_queue = xQueueCreate(CSI_QUEUE_SIZE, sizeof(CsiFrame));
    if (s_csi_queue == nullptr) {
        Serial.println("# FATAL: xQueueCreate failed – rebooting");
        esp_restart();
    }

    // --- Bring up WiFi (no AP association) ---
    wifi_init();

    // --- Start the serial-output task on the configured core ---
    BaseType_t rc = xTaskCreatePinnedToCore(
        csi_output_task,        // task function
        "csi_out",              // name (for debugging)
        CSI_TASK_STACK_SIZE,    // stack bytes
        nullptr,                // parameter
        CSI_TASK_PRIORITY,      // priority
        nullptr,                // task handle (not needed)
        CSI_TASK_CORE           // core affinity
    );
    if (rc != pdPASS) {
        Serial.println("# FATAL: xTaskCreatePinnedToCore failed – rebooting");
        esp_restart();
    }

    // --- Enable promiscuous mode and CSI collection ---
    csi_init();

    Serial.println("# Setup complete – streaming CSI frames");
}

void loop()
{
    // The Arduino loop() is only used for periodic status reporting.
    // All real work happens in csi_output_task().

#if CSI_STATUS_INTERVAL_MS > 0
    static uint32_t s_last_status_ms = 0;
    uint32_t now_ms = millis();

    if (now_ms - s_last_status_ms >= CSI_STATUS_INTERVAL_MS) {
        s_last_status_ms = now_ms;
        Serial.printf(
            "# STATUS uptime_ms=%lu recv=%lu drop=%lu queue_depth=%u\n",
            (unsigned long)now_ms,
            (unsigned long)s_recv_count,
            (unsigned long)s_drop_count,
            (unsigned)uxQueueMessagesWaiting(s_csi_queue)
        );
    }
#endif

    delay(100);
}
