// Keyword Spotting on Arduino Nano 33 BLE Sense Rev2
// Runs the model I trained in Colab (kws_model_data.h, QAT int8).
// The board listens to the mic, builds the same 49x40 feature image as the
// notebook, runs the model, and shows the word on the OLED.
//
// Libraries to install (Tools > Manage Libraries):
//   Chirale_TensorFlowLite
//   Adafruit SSD1306
//   Adafruit GFX Library
// PDM comes with the board package (Arduino Mbed OS Nano Boards).
//
// Wiring:
//   OLED: GND -> GND, VDD -> 3.3V, SCK -> A5, SDA -> A4
//   RGB led (common anode): long leg -> 3.3V
//     red   -> 330 ohm -> D2
//     green -> 330 ohm -> D3
//     blue  -> 330 ohm -> D4
//     pins LOW = color on
//   push button: one leg -> D5, other leg -> GND
//
// Led colors: blue = listening, green = word found, red = not authorized,
// yellow = paused (button switches pause on and off)

// which driver chip the oled has: use the number that showed HELLO in the oled test
#define USE_SH1106 0 // 0 = SSD1306, 1 = SH1106

#include <math.h>
#include <PDM.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#if USE_SH1106
#include <Adafruit_SH110X.h>
#else
#include <Adafruit_SSD1306.h>
#endif

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "kws_model_data.h" // the model from Colab, Part 7

// ===== Settings =====
#define PIN_R 2
#define PIN_G 3
#define PIN_B 4
#define PIN_BTN 5
#define OLED_ADDR 0x3C

#define MIC_GAIN 64 // 0 to 80, raise it if the board does not hear you
#define HOP 4000 // run the model every 4000 new samples, 4 times per second
#define CMD_THRESHOLD 0.60f // a command needs at least this score
#define BLOCKED_THRESHOLD 0.35f // the blocked speaker needs less, safety first
#define NEED_CONSEC 2 // a command must stay on top in 2 runs in a row
#define SHOW_MS 2000 // how long a word stays on the screen
#define SILENCE_LEVEL 400 // below this level the room is quiet, skip the model. measured: silence ~250, speech 600+

// class order, same as CLASSES in the notebook
const char* LABELS[7] = { "up", "down", "left", "right", "unknown", "noise", "blocked" };

// ===== Feature extraction: same math as the Colab notebook, Part 3 =====
// Audio comes in as int16 numbers, the feature image goes out as 49x40 floats.
// Numbers must stay identical to the notebook, the model was trained on them.

#define SR 16000
#define NSAMP 16000
#define FRAME_LEN 480
#define FRAME_STEP 320
#define NFFT 512
#define NBINS (NFFT / 2 + 1)
#define NMELS 40
#define NFRAMES 49

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static float window_tab[FRAME_LEN]; // hann window values
static float cos_tab[NFFT / 2]; // fft twiddle factors
static float sin_tab[NFFT / 2];
static int mel_lo_bin[NMELS]; // triangle corners of every mel filter, as fft bins
static int mel_mid_bin[NMELS];
static int mel_hi_bin[NMELS];
static float fft_re[NFFT];
static float fft_im[NFFT];
static float power_spec[NBINS];

static double hz_to_mel(double f) {
  return 2595.0 * log10(1.0 + f / 700.0);
}

static double mel_to_hz(double m) {
  return 700.0 * (pow(10.0, m / 2595.0) - 1.0);
}

static void dsp_init(void) {
  // hann window, same as np.hanning(480)
  for (int i = 0; i < FRAME_LEN; i++) {
    window_tab[i] = 0.5 - 0.5 * cos(2.0 * M_PI * i / (FRAME_LEN - 1));
  }
  // twiddle factors, so the fft does not call cos and sin all the time
  for (int t = 0; t < NFFT / 2; t++) {
    cos_tab[t] = cos(2.0 * M_PI * t / NFFT);
    sin_tab[t] = -sin(2.0 * M_PI * t / NFFT);
  }
  // mel triangle corners, same recipe as mel_filterbank() in the notebook
  double m_lo = hz_to_mel(20.0);
  double m_hi = hz_to_mel(SR / 2.0);
  int bins[NMELS + 2];
  for (int i = 0; i < NMELS + 2; i++) {
    double hz = mel_to_hz(m_lo + (m_hi - m_lo) * i / (NMELS + 1));
    bins[i] = (int)floor((NFFT + 1) * hz / SR);
  }
  for (int i = 0; i < NMELS; i++) {
    int l = bins[i];
    int c = bins[i + 1];
    int r = bins[i + 2];
    if (c <= l) c = l + 1; // make sure every triangle has some width
    if (r <= c) r = c + 1;
    mel_lo_bin[i] = l;
    mel_mid_bin[i] = c;
    mel_hi_bin[i] = r;
  }
}

static void fft512(void) {
  // in-place complex fft, classic radix-2 with bit reversal
  int j = 0;
  for (int i = 1; i < NFFT; i++) {
    int bit = NFFT >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j |= bit;
    if (i < j) {
      float tr = fft_re[i]; fft_re[i] = fft_re[j]; fft_re[j] = tr;
      float ti = fft_im[i]; fft_im[i] = fft_im[j]; fft_im[j] = ti;
    }
  }
  for (int len = 2; len <= NFFT; len <<= 1) {
    int half = len >> 1;
    int step = NFFT / len;
    for (int i = 0; i < NFFT; i += len) {
      for (int k = 0; k < half; k++) {
        float wr = cos_tab[k * step];
        float wi = sin_tab[k * step];
        float ur = fft_re[i + k];
        float ui = fft_im[i + k];
        float vr = fft_re[i + k + half] * wr - fft_im[i + k + half] * wi;
        float vi = fft_re[i + k + half] * wi + fft_im[i + k + half] * wr;
        fft_re[i + k] = ur + vr;
        fft_im[i + k] = ui + vi;
        fft_re[i + k + half] = ur - vr;
        fft_im[i + k + half] = ui - vi;
      }
    }
  }
}

// one second of audio in, 49x40 feature image out
// dc = the microphone's DC offset, we subtract it, the dataset files have none
static void compute_features(const int16_t* audio, float* feat, int dc) {
  for (int f = 0; f < NFRAMES; f++) {
    const int16_t* src = audio + f * FRAME_STEP;
    // scale to -1..1 like load_wav, then apply the window
    for (int i = 0; i < FRAME_LEN; i++) {
      fft_re[i] = ((src[i] - dc) / 32768.0f) * window_tab[i];
      fft_im[i] = 0.0f;
    }
    for (int i = FRAME_LEN; i < NFFT; i++) { // zero padding 480 -> 512
      fft_re[i] = 0.0f;
      fft_im[i] = 0.0f;
    }
    fft512();
    for (int k = 0; k < NBINS; k++) { // power of each frequency
      power_spec[k] = fft_re[k] * fft_re[k] + fft_im[k] * fft_im[k];
    }
    // squeeze 257 frequencies into 40 mel bands, then log
    for (int m = 0; m < NMELS; m++) {
      int l = mel_lo_bin[m];
      int c = mel_mid_bin[m];
      int r = mel_hi_bin[m];
      float acc = 0.0f;
      for (int k = l; k < c; k++) acc += power_spec[k] * (float)(k - l) / (float)(c - l); // rising side
      for (int k = c; k < r; k++) acc += power_spec[k] * (float)(r - k) / (float)(r - c); // falling side
      feat[f * NMELS + m] = logf(acc + 1e-6f);
    }
  }
}


// ===== Microphone =====
// the PDM interrupt fills a ring buffer, the main loop empties it
#define RING_SIZE 8192
static volatile int16_t ring_buf[RING_SIZE];
static volatile int ring_wr = 0;
static volatile int ring_rd = 0;

void onPDMdata() {
  static int16_t tmp[512];
  int bytes = PDM.available();
  if (bytes > (int)sizeof(tmp)) bytes = sizeof(tmp);
  PDM.read(tmp, bytes);
  int n = bytes / 2;
  for (int i = 0; i < n; i++) {
    int next = (ring_wr + 1) % RING_SIZE;
    if (next != ring_rd) { // if the ring is full, drop the sample
      ring_buf[ring_wr] = tmp[i];
      ring_wr = next;
    }
  }
}

// rolling one-second window of audio
static int16_t audio_window[NSAMP];
static int16_t hop_buf[HOP];
static int hop_fill = 0;
static int window_filled = 0;

// ===== Model =====
#define TENSOR_ARENA_SIZE (40 * 1024) // if AllocateTensors fails, raise this
alignas(16) static uint8_t tensor_arena[TENSOR_ARENA_SIZE];
static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* in_t = nullptr;
static TfLiteTensor* out_t = nullptr;
static int n_out = 0;
static float feat[NFRAMES * NMELS];
static float probs[7];

// ===== Screen and led =====
#if USE_SH1106
Adafruit_SH1106G display(128, 64, &Wire, -1);
#define OLED_WHITE SH110X_WHITE
#else
Adafruit_SSD1306 display(128, 64, &Wire, -1);
#define OLED_WHITE SSD1306_WHITE
#endif

enum UiState { UI_LISTEN, UI_SHOW, UI_PAUSED };
UiState state = UI_LISTEN;
unsigned long show_until = 0;
int consec = 0;
int last_top = -1;

void setRGB(bool r, bool g, bool b) {
  digitalWrite(PIN_R, r ? LOW : HIGH); // LOW turns a color on, common anode
  digitalWrite(PIN_G, g ? LOW : HIGH);
  digitalWrite(PIN_B, b ? LOW : HIGH);
}

void centerText(const char* txt, int size, int y) {
  int16_t x1, y1;
  uint16_t w, h;
  display.setTextSize(size);
  display.getTextBounds(txt, 0, 0, &x1, &y1, &w, &h);
  display.setCursor((128 - w) / 2, y);
  display.print(txt);
}

void screenListen(const char* bottom) {
  display.clearDisplay();
  display.setTextColor(OLED_WHITE);
  centerText("listening", 2, 8);
  centerText("up down left right", 1, 34);
  if (bottom[0]) centerText(bottom, 1, 52);
  display.display();
}

void screenWord(const char* word) {
  display.clearDisplay();
  display.setTextColor(OLED_WHITE);
  centerText(word, 3, 20);
  display.display();
}

void screenNotAuth() {
  display.clearDisplay();
  display.setTextColor(OLED_WHITE);
  centerText("NOT AUTH", 2, 24);
  display.display();
}

void screenPaused() {
  display.clearDisplay();
  display.setTextColor(OLED_WHITE);
  centerText("PAUSED", 2, 16);
  centerText("press button", 1, 44);
  display.display();
}

void screenMsg(const char* a, const char* b) {
  display.clearDisplay();
  display.setTextColor(OLED_WHITE);
  centerText(a, 1, 20);
  if (b[0]) centerText(b, 1, 36);
  display.display();
}

void fatal(const char* msg) {
  Serial.println(msg);
  setRGB(true, false, false);
  screenMsg("ERROR", msg);
  while (true) { delay(1000); }
}

// ===== Button =====
// the button switches between paused and listening
void checkButton() {
  static int last_reading = HIGH;
  static unsigned long last_change = 0;
  int reading = digitalRead(PIN_BTN);
  if (reading != last_reading && millis() - last_change > 50) { // debounce
    last_change = millis();
    if (reading == LOW) { // pressed
      if (state == UI_PAUSED) {
        state = UI_LISTEN;
        consec = 0;
        setRGB(false, false, true);
        screenListen("");
      } else {
        state = UI_PAUSED;
        setRGB(true, true, false); // red + green = yellow
        screenPaused();
      }
    }
  }
  last_reading = reading;
}

// ===== Classify one second of audio =====
void classify() {
  // measure the DC offset and the loudness of this window
  // the dataset files have no DC offset, so we remove the mic's one
  long sum = 0;
  for (int i = 0; i < NSAMP; i++) sum += audio_window[i];
  int dc = (int)(sum / NSAMP);
  long dev = 0;
  for (int i = 0; i < NSAMP; i++) {
    int d = audio_window[i] - dc;
    if (d < 0) d = -d;
    dev += d;
  }
  int level = (int)(dev / NSAMP);

  // room is quiet, nothing to classify
  if (level < SILENCE_LEVEL) {
    consec = 0;
    last_top = -1;
    screenListen("quiet");
    Serial.print("quiet  level ");
    Serial.println(level);
    return;
  }

  unsigned long t0 = millis();

  compute_features(audio_window, feat, dc);

  // float feature -> int8, the lecture formula: q = round(r / S) + Z
  float s = in_t->params.scale;
  int zp = in_t->params.zero_point;
  for (int i = 0; i < NFRAMES * NMELS; i++) {
    int q = (int)roundf(feat[i] / s) + zp;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    in_t->data.int8[i] = (int8_t)q;
  }

  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Invoke failed");
    return;
  }

  // int8 scores back to 0..1 numbers
  float os = out_t->params.scale;
  int oz = out_t->params.zero_point;
  int top = 0;
  for (int i = 0; i < n_out; i++) {
    probs[i] = (out_t->data.int8[i] - oz) * os;
    if (probs[i] > probs[top]) top = i;
  }

  unsigned long dt = millis() - t0;
  Serial.print(LABELS[top]);
  Serial.print(" ");
  Serial.print(int(probs[top] * 100));
  Serial.print("%  (");
  Serial.print(dt);
  Serial.print(" ms)  level ");
  Serial.println(level);

  // a command must win twice in a row, so one noisy window cannot trigger it
  if (top == last_top) consec++;
  else { consec = 1; last_top = top; }

  bool is_command = (top <= 3);
  bool is_blocked = (n_out >= 7 && top == 6);

  if (is_blocked && probs[top] >= BLOCKED_THRESHOLD) {
    state = UI_SHOW;
    show_until = millis() + SHOW_MS;
    setRGB(true, false, false);
    screenNotAuth();
    consec = 0;
  } else if (is_command && probs[top] >= CMD_THRESHOLD && consec >= NEED_CONSEC) {
    state = UI_SHOW;
    show_until = millis() + SHOW_MS;
    setRGB(false, true, false);
    screenWord(LABELS[top]);
    consec = 0;
  } else {
    // stay listening, show the current guess small at the bottom
    char line[24];
    snprintf(line, sizeof(line), "%s %d%%", LABELS[top], int(probs[top] * 100));
    screenListen(line);
  }
}

// ===== Setup =====
void setup() {
  Serial.begin(115200); // no waiting for Serial, the demo runs on a 9V battery

  pinMode(PIN_R, OUTPUT);
  pinMode(PIN_G, OUTPUT);
  pinMode(PIN_B, OUTPUT);
  pinMode(PIN_BTN, INPUT_PULLUP);
  setRGB(false, false, false);

#if USE_SH1106
  bool oled_ok = display.begin(OLED_ADDR, true);
#else
  bool oled_ok = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
#endif
  if (!oled_ok) {
    setRGB(true, false, false);
    while (true) { delay(1000); } // no screen found, check the wiring
  }

  // quick color test at boot
  screenMsg("color test", "red");
  setRGB(true, false, false);
  delay(400);
  screenMsg("color test", "green");
  setRGB(false, true, false);
  delay(400);
  screenMsg("color test", "blue");
  setRGB(false, false, true);
  delay(400);

  dsp_init();

  // load the model and check it
  tflite::InitializeTarget();
  const tflite::Model* model = tflite::GetModel(kws_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) fatal("model schema mismatch");

  static tflite::MicroMutableOpResolver<12> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddMaxPool2D();
  resolver.AddMean();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddReshape();
  resolver.AddQuantize();
  resolver.AddDequantize();

  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, TENSOR_ARENA_SIZE);
  interpreter = &static_interpreter;
  if (interpreter->AllocateTensors() != kTfLiteOk) fatal("arena too small");

  in_t = interpreter->input(0);
  out_t = interpreter->output(0);
  n_out = out_t->dims->data[1];
  if (n_out > 7) n_out = 7;
  if (in_t->dims->data[1] != NFRAMES || in_t->dims->data[2] != NMELS) fatal("input shape mismatch");

  Serial.print("model ok, classes: ");
  Serial.println(n_out);
  Serial.print("input scale / zero point: ");
  Serial.print(in_t->params.scale, 6);
  Serial.print(" / ");
  Serial.println(in_t->params.zero_point);
  Serial.print("arena used: ");
  Serial.println((int)interpreter->arena_used_bytes());

  // start the microphone
  PDM.onReceive(onPDMdata);
  PDM.setGain(MIC_GAIN);
  if (!PDM.begin(1, SR)) fatal("mic failed"); // 1 channel, 16000 Hz

  state = UI_LISTEN;
  setRGB(false, false, true);
  screenListen("");
}

// ===== Main loop =====
void loop() {
  checkButton();

  // move samples from the ring into the hop buffer
  while (ring_rd != ring_wr && hop_fill < HOP) {
    hop_buf[hop_fill] = ring_buf[ring_rd];
    hop_fill = hop_fill + 1;
    ring_rd = (ring_rd + 1) % RING_SIZE;
  }

  // enough new samples: slide the one-second window forward
  if (hop_fill >= HOP) {
    memmove(audio_window, audio_window + HOP, (NSAMP - HOP) * sizeof(int16_t));
    memcpy(audio_window + NSAMP - HOP, hop_buf, HOP * sizeof(int16_t));
    hop_fill = 0;
    if (window_filled < NSAMP) window_filled = window_filled + HOP;

    if (window_filled >= NSAMP && state == UI_LISTEN) {
      classify();
    }
  }

  // word was on the screen long enough, go back to listening
  if (state == UI_SHOW && millis() > show_until) {
    state = UI_LISTEN;
    consec = 0;
    last_top = -1;
    setRGB(false, false, true);
    screenListen("");
  }
}
