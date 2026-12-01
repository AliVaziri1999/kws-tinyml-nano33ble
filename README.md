# Keyword Spotting with TinyML on an Arduino Nano 33 BLE Sense Rev2

Ali Vaziri - EENG 860, Efficient AI and ML - New York Institute of Technology - Fall 2026

## What it does

The board listens for four words: up, down, left, right. It works for any speaker.
It rejects other words and background noise. One blocked speaker is rejected by voice: the screen shows NOT AUTH.
The board hears through its built-in microphone. The result appears on an OLED screen.
An RGB light shows the status. A push button pauses the demo. The whole demo runs on a 9 V battery.

All training code is written in Python with TensorFlow/Keras in one notebook.

## Results

The test set holds only speakers the model never heard in training.

| Model | Test accuracy | Size |
| --- | --- | --- |
| float32 | 84.92 % | 19.3 KB |
| int8 Post-Training Quantization (PTQ) | 85.2 % | 13.3 KB |
| int8 Quantization-Aware Training (QAT) | 88.53 % | 13.8 KB |

The model is a DS-CNN with 4,231 parameters. The input is a 49 x 40 log-mel feature image.

## Files

| File | What it is |
| --- | --- |
| `KWS_TinyML_training.ipynb` | The training notebook: dataset, speaker-aware split, features, training, PTQ and QAT, export for the board. |
| `kws_nano_tflm/kws_nano_tflm.ino` | The Arduino sketch: microphone, feature extraction, model, screen, light and button. |
| `kws_nano_tflm/kws_model_data.h` | The QAT int8 model as a C array. The sketch includes this file. |
| `model/kws_model_qat_int8.tflite` | The final QAT int8 model file. |

## Train in Colab

Open the notebook in Colab:

https://colab.research.google.com/github/AliVaziri1999/kws-tinyml-nano33ble/blob/main/KWS_TinyML_training.ipynb

Steps:

1. Choose the T4 GPU (Runtime > Change runtime type > T4 GPU).
2. Upload `kws_extra_data.zip` in the Files panel on the left.
3. Run all (Runtime > Run all).

Note: kws_extra_data.zip holds my own voice clips and the clips of the blocked speaker. It is not in this repository because it is voice data of two people. Ask me and I will share it.

## Run on the board

Parts:

- Arduino Nano 33 BLE Sense Rev2
- OLED display, 128x64, I2C, SSD1306 driver, address 0x3C
- RGB LED, common anode, with three 330 ohm resistors
- Push button
- 9 V battery

Wiring:

| Part | Connect to |
| --- | --- |
| OLED GND | GND |
| OLED VDD | 3.3V |
| OLED SCK | A5 |
| OLED SDA | A4 |
| RGB LED long leg (common anode) | 3.3V |
| RGB LED red leg | 330 ohm resistor, then D2 |
| RGB LED green leg | 330 ohm resistor, then D3 |
| RGB LED blue leg | 330 ohm resistor, then D4 |
| Push button, one leg | D5 |
| Push button, other leg | GND |

Light colors: blue = listening, green = word found, red = not authorized, yellow = paused.
If your OLED uses the SH1106 driver chip, set `USE_SH1106` to 1 at the top of the sketch.

Steps:

1. In the Arduino IDE, install these libraries (Tools > Manage Libraries): Chirale_TensorFlowLite, Adafruit SSD1306, Adafruit GFX Library. PDM comes with the board package (Arduino Mbed OS Nano Boards).
2. Open `kws_nano_tflm/kws_nano_tflm.ino`.
3. Select the board: Arduino Nano 33 BLE Sense Rev2.
4. Upload.

## Dataset

I trained on the Google Speech Commands dataset v2 (P. Warden, arXiv:1804.03209). The dataset is under the CC BY 4.0 license.
