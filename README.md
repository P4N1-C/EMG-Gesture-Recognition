# 🦾 Smart EMG Gesture Recognition System

A machine learning and digital signal processing real-time prediction prototype and hardware-ready inference pipeline for classifying human hand gestures using 8-channel surface Electromyography (sEMG) signals.

## 🚦 Features

### Core Functionality

- **Gesture Classification Prototype**: Classifies 7 distinct hand movements using 8-channel sEMG data via offline file replay and a hardware-ready serial inference pipeline.
- **Advanced Signal Processing**: Applies causal 4th-order Butterworth bandpass filtering (`sosfilt`) to remove baseline wander and high-frequency noise consistently across training and streaming inference.
- **Historical File Demo**: Samples labeled 0.2-second windows from historical recordings (with a 2-second pause between outputs) to demonstrate the inference pipeline without hardware.
- **Hardware-Ready Serial Interface**: Includes a `pyserial` streaming script (`predict_live.py`) structured for physical EMG sensor integration (not validated on physical sensor hardware).
- **Automated Visualization**: Generates high-resolution signal comparison plots (Raw vs. Filtered vs. Effort Envelope).

### Technical Highlights

- Extracted temporal features (MAV, RMS, WL, SSI, ZC, WAMP) for precise muscle effort mapping.
- Imbalanced dataset handling utilizing SMOTE (Synthetic Minority Over-sampling Technique).
- Sliding window architecture (0.2-second chunks) for continuous streaming predictions.
- Robust Random Forest classification achieving ~81% accuracy across complex gesture overlaps.

## 🛠️ Technology Stack

### Software

- **Python 3.x** - Core programming language
- **scikit-learn** - Machine learning modeling and evaluation
- **SciPy & scikit-image** - Advanced digital signal processing (DSP)
- **imbalanced-learn** - Synthetic data generation
- **Matplotlib & Seaborn** - Data visualization and analytics
- **PySerial** - Serial hardware communication protocol
- **Pandas & NumPy** - Data manipulation and numerical computations

### Hardware (Optional Deployment)

- **8-Channel sEMG Sensor Board** - Muscle signal acquisition
- **Microcontroller (Arduino/ESP32)** - Serial data transmission
- **USB Serial Connection** - Serial telemetry interface (prototype; not hardware-validated)

## 📁 Project Structure

```text
emg-gesture-recognition/
├── train_model.py             # Main model training and evaluation script
├── dsp_utils.py               # Core Digital Signal Processing library
├── predict_from_file.py       # Historical file prediction prototype script
├── predict_live.py            # Hardware-ready serial inference prototype script
├── generate_visualization.py  # Signal graphing and analytics generator
├── requirements.txt           # Dependency management
└── assets/                    # Generated plots and confusion matrices (generated at runtime)
```

## 🚀 Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Dataset Setup

Due to size limits, the raw dataset is not included in the repository.
1. Download the [EMG Signal for Gesture Recognition Dataset](https://www.kaggle.com/datasets/sojanprajapati/emg-signal-for-gesture-recognition) from Kaggle.
2. Extract the `EMG-data.csv` file into the root directory of this project.

### Running the System

```bash
# 1. Train the model and generate feature datasets
python train_model.py

# 2. Visualize the DSP pipeline and signal envelopes
python generate_visualization.py

# 3. Run the historical file prediction prototype
python predict_from_file.py
```

## 🎯 System Architecture

### Digital Signal Processing (DSP) Module

- **Input**: 8-channel raw voltage data (200Hz sample rate)
- **Processing**: 4th-order Bandpass filter (20Hz - 95Hz)
- **Feature Extraction**: Extracts Waveform Length (WL), Root Mean Square (RMS), and Mean Absolute Value (MAV) over 40-sample windows.

### Machine Learning Engine

- **Model**: Random Forest Classifier (`n_estimators=100`)
- **Training Strategy**: Stratified 70/30 train-test split with SMOTE to up-sample minority classes (e.g., "Extended Palm").
- **Metrics Evaluated**: Precision, Recall, F1-Score, and overall Accuracy.

## 📊 Key Algorithms

### 1. Signal Windowing

- **Window Size**: 0.2 seconds (40 samples)
- **Step Size**: 0.1 seconds (20 samples) for sliding window overlap.
- **Quantization Handling**: Smooth effort envelopes to mitigate low-resolution Analog-to-Digital Converter (ADC) stair-stepping.

### 2. Hardware-Ready Serial Inference (`predict_live.py`)

- Hardware-ready serial ingestion prototype using `pyserial` (provided for integration; not tested with a physical EMG sensor).
- Causal streaming `sosfilt` filtering with persistent filter state and a sliding `deque` buffer ensuring the model receives 40 filtered temporal samples per prediction step.

## ⚙️ Configuration

### Hardware Settings (For `predict_live.py`)

```python
SENSOR_PORT = 'COM3'      # Adjust to your microcontroller's active port
BAUD_RATE = 9600          # Must match sensor transmission rate
```

### DSP Parameters (For `dsp_utils.py`)

```python
SAMPLE_RATE_HZ = 200      # Hardware polling rate
LOW_CUT_HZ = 20           # Baseline wander removal threshold
HIGH_CUT_HZ = 95          # High-frequency noise removal threshold
```

## 🛡️ Error Handling

- Model presence validation before simulation startup.
- Graceful serial port degradation and timeouts for missing hardware.
- DataFrame dtype coercion to prevent NaN crashes on raw sensor read errors.

## 🔮 Future Enhancements

- [ ] Neural Network/Deep Learning implementation (CNNs/LSTMs) for time-series recognition.
- [ ] Adaptive baseline calibration for different users.
- [ ] Bluetooth Low Energy (BLE) integration for wireless sensors.
- [ ] GUI dashboard for real-time visualization.
- [ ] Integration with prosthetic hardware controllers.

