# BlinkSpeak: Blink to Text Assistive Interface

![Python](https://img.shields.io/badge/Python-3.9--3.11-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-red?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Mesh-blue?style=for-the-badge&logo=google&logoColor=white)

> **"Giving a voice to those who can only speak with their eyes."**

**BlinkSpeak** is a real-time assistive technology designed for individuals with motor impairments (such as **ALS** or **Locked-in Syndrome**). It serves as an affordable, software-based alternative to expensive eye-tracking hardware.

Using a standard webcam, BlinkSpeak employs a custom **11-layer Convolutional Neural Network (CNN)** to detect voluntary eye blinks, a deterministic state machine to translate them into **Morse Code**, and a lightweight **hybrid prediction engine** (Trie prefix autocomplete + bigram next-word table) to anticipate and auto-complete sentences in real time.

---

## Demo Video — Click the Image

<p align="center">
  <a href="https://www.youtube.com/watch?v=rXFYb9YvQDY">
    <img src="thumbnail.png" alt="BlinkSpeak Demo Video" width="800">
  </a>
</p>

---

## Key Features

- **Hardware Agnostic:** Works on any standard laptop webcam — no specialized sensors required.
- **High Accuracy CNN:** Powered by a custom PyTorch model trained on **85,000+ images**, achieving **99.06% validation accuracy**.
- **Low-Latency Architecture:** Threaded background workers for video capture and word prediction keep the UI responsive with no blocking calls.
- **Auditory Feedback ("Blind Mode"):** A 3-beep progressive audio system lets users time blinks precisely without looking at the screen.
- **Instant Word Prediction:** A Trie-based prefix autocomplete (top 2,000 English words) combined with a bigram next-word table provides sub-millisecond suggestions — no large language model required.
- **Text-to-Speech (TTS):** An asynchronous background audio engine speaks completed sentences aloud on command.

---

## System Architecture

<p align="center">
  <img src="Workflow.png" alt="BlinkSpeak End-to-End Workflow" width="850">
</p>

1. **VideoStream:** Captures frames continuously on a background daemon thread.
2. **Vision Processing:** MediaPipe FaceMesh extracts eye landmarks; `get_eye_roi` crops and `preprocess_eye` converts to a 128×128 grayscale tensor.
3. **CNN Classifier:** Binary classifier outputs a sigmoid score (0 = closed, 1 = open) for the averaged left+right eye.
4. **Blink FSM:** Measures eye-closed duration against three thresholds to classify dots, dashes, and AI-accept gestures.
5. **Morse Decode:** A 3-second open-eye pause commits the current Morse sequence to a character via `morse_dict`.
6. **BackgroundPredictor:** Runs `SmartPredictor` on a daemon thread — Trie lookup for in-word completion, bigram table for next-word suggestion.
7. **Audio / TTS:** pygame beeps give real-time blink-duration feedback; pyttsx3 speaks completed sentences.

---

## Installation & Setup

### Option 1: Standalone Windows Executable _(Recommended)_

No Python installation required.

1. Go to the [**Releases**](https://github.com/Prateek-845/BlinkSpeak/releases/latest) page.
2. Download `BlinkSpeak.zip`.
3. Extract the folder — keep all contents together.
4. Double-click `BlinkSpeak.exe`.

**Package contents:**

```
BlinkSpeak/
├── BlinkSpeak.exe              # Main executable
├── common_words.txt            # English dictionary for autocomplete
├── results/tuning_results/     # Trained CNN weights (.pth)
└── _internal/                  # Bundled libraries (do not delete)
```

> The first launch takes 10–15 seconds while the CNN initialises. A terminal window shows loading progress — wait for **"System Ready!"** before blinking.

---

### Option 2: Developer Setup (Python)

#### Prerequisites

- **Python 3.9 – 3.11** (Python 3.12+ has known MediaPipe compatibility issues on Windows)
- A webcam

### 1. Clone the Repository

```bash
git clone https://github.com/Prateek-845/BlinkSpeak.git
cd BlinkSpeak
```

### 2. Create a Virtual Environment

**Windows:**

```bash
py -3.10 -m venv venv
.\venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3.10 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU users:** Replace the `torch` line in `requirements.txt` with the appropriate CUDA wheel from [pytorch.org](https://pytorch.org/get-started/locally/) for faster CNN inference.

### 4. Run

```bash
python main.py
```

**Expected startup output:**

```
[Vision] CNN model loaded successfully.
[Dictionary] Loaded top 2000 words into Trie.
[SmartPredictor] Ready.
System Ready!
```

---

## Controls & Blink Timings

Signals are classified by how long the eye is held closed. Listen to the beeps:

| Action               | Audio Cue          | Hold Duration | Description                                                       |
| :------------------- | :----------------- | :------------ | :---------------------------------------------------------------- |
| **DOT (`.`)**        | 1st beep (800 Hz)  | ~0.3 s        | Release immediately after the first beep                          |
| **DASH (`-`)**       | 2nd beep (800 Hz)  | ~1.2 s        | Hold until the second beep, then release                          |
| **ACCEPT AI WORD**   | 3rd beep (1200 Hz) | ~2.2 s        | Hold until the third beep to accept the grey suggestion           |
| **COMMIT CHARACTER** | —                  | 3.0 s open    | Keep eyes open for 3 seconds to decode the current Morse sequence |

**Special commands (Morse sequences):**

| Command       | Morse  | Effect                                                     |
| :------------ | :----- | :--------------------------------------------------------- |
| `[SPACE]`     | `..--` | Insert a space                                             |
| `[BACKSPACE]` | `----` | Delete last character                                      |
| `[NEWLINE]`   | `.-.-` | Speak sentence aloud + save to `output.txt` + clear buffer |
| `[CLEAR]`     | `---.` | Wipe entire message buffer                                 |

Press **`Q`** to quit.

---

## Project Structure

```text
BlinkSpeak/
├── main.py                   # App entry point: VideoStream, Blink FSM, UI loop
├── vision_utils.py           # ConvNet definition, model loader, eye ROI extraction
├── audio_utils.py            # Async TTS (pyttsx3) and pygame beep generation
├── blink_predictor.py        # Trie prefix autocomplete + bigram next-word prediction
├── morse_dict.py             # Morse code → character/command lookup table
├── common_words.txt          # Top 2,000 English words (frequency-sorted); top 2,000 used
├── requirements.txt          # Pinned dependencies
├── dataset_train_tune_codes/ # CNN training and hyperparameter tuning scripts
└── results/                  # Trained model weights (.pth) and evaluation outputs
```

---

## Model Architecture & Performance

The core visual engine of **BlinkSpeak** is a custom **11-layer Convolutional Neural Network (CNN)** trained on the **MRL Eye Dataset** (85,000+ near-infrared images) for binary eye-state classification (open / closed).

### Network Architecture

<p align="center">
  <img src="CNN.png" alt="11-Layer CNN Architecture Diagram" width="850">
</p>

### Key Metrics

| Metric              | Score      |
| :------------------ | :--------- |
| Test Accuracy       | **99.00%** |
| Validation Accuracy | **99.06%** |
| AUC Score           | **0.9994** |
| F1-Score            | **0.9901** |

### Best Hyperparameters

| Parameter     | Value  |
| :------------ | :----- |
| Optimizer     | Adam   |
| Learning Rate | 0.0001 |
| Dropout Rate  | 0.4    |
| Batch Size    | 64     |

### Confusion Matrix (8,490 test samples)

|                   | Predicted Closed | Predicted Open |
| :---------------- | :--------------: | :------------: |
| **Actual Closed** |    4136 (TN)     |    58 (FP)     |
| **Actual Open**   |     27 (FN)      |   4269 (TP)    |

> The very low False Negative count (27 / 4,296) means the system rarely misses an intentional blink — critical for reliable Morse input.

### Training Curves

|                             Accuracy Curve                              |                           Loss Curve                            |
| :---------------------------------------------------------------------: | :-------------------------------------------------------------: |
| ![Accuracy](results/tuning_results/best_hyper_model_accuracy_curve.png) | ![Loss](results/tuning_results/best_hyper_model_loss_curve.png) |

---

## License

This project is open source and available for educational and assistive purposes.
