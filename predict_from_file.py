import pandas as pd
import numpy as np
import joblib
import dsp_utils  # Our DSP library
import time
import random
import warnings

warnings.filterwarnings('ignore')

MODEL_FILENAME = 'gesture_model.pkl'
print(f"Loading trained model from '{MODEL_FILENAME}'...")
try:
    model = joblib.load(MODEL_FILENAME)
    print("Model loaded successfully.")
except FileNotFoundError:
    print(f"Error: Model file '{MODEL_FILENAME}' not found.")
    print("Please run 'train_model.py' first to create the model.")
    exit()

RAW_DATA_FILEPATH = 'EMG-data.csv'
try:
    print(f"Loading raw data file '{RAW_DATA_FILEPATH}' for simulation...")
    df_raw = pd.read_csv(RAW_DATA_FILEPATH, low_memory=False)
    
    df_raw = df_raw.apply(pd.to_numeric, errors='coerce').dropna()
    df_raw = df_raw.astype(float)
    df_raw['class'] = df_raw['class'].astype(int)
    
    emg_channels = [f'channel{i}' for i in range(1, 9)]
    df_raw_gestures = df_raw[emg_channels + ['class']]
    
    df_raw_gestures = df_raw_gestures[df_raw_gestures['class'] != 0].copy()
    
    print(f"Raw data loaded. Using {len(df_raw_gestures)} non-rest samples for simulation.")
    
except FileNotFoundError:
    print(f"Error: Raw data file '{RAW_DATA_FILEPATH}' not found.")
    exit()

feature_names_list = []
feature_types = ['mav', 'rms', 'wl', 'ssi', 'zc', 'wamp']
for i in range(1, 9):
    for feat in feature_types:
        feature_names_list.append(f'ch{i}_{feat}')

# --- *** UPDATED GESTURE MAP *** ---
gesture_map = {
    1: "Hand at Rest",
    2: "Hand Clenched (Fist)",
    3: "Wrist Flexion",
    4: "Wrist Extension",
    5: "Radial Deviations",
    6: "Ulnar Deviations",
    7: "Extended Palm"
}

print("\n--- Starting 'Real-Time' Simulation from Raw File ---")
print("Grabbing a random 0.2s raw chunk, processing, and predicting...")
print("Press Ctrl+C to stop.")

try:
    while True:
        start_index = random.randint(0, len(df_raw_gestures) - dsp_utils.WINDOW_SAMPLES)
        raw_chunk_df = df_raw_gestures.iloc[start_index : start_index + dsp_utils.WINDOW_SAMPLES]
        
        raw_signals = raw_chunk_df[emg_channels].values
        actual_gesture = raw_chunk_df['class'].iloc[0]
        
        processed_features = []
        for i in range(raw_signals.shape[1]):
            channel_data = raw_signals[:, i]
            filtered_channel = dsp_utils.apply_bandpass_filter(channel_data)
            channel_features = dsp_utils.extract_features_for_window(filtered_channel)
            processed_features.extend(channel_features)
        
        features_df = pd.DataFrame([processed_features], columns=feature_names_list)
        prediction = model.predict(features_df)[0]
        
        print("---------------------------------")
        print(f"  ACTUAL GESTURE: {gesture_map.get(actual_gesture, 'Unknown')}")
        print(f" PREDICTED GESTURE: {gesture_map.get(prediction, 'Unknown')}")
        
        if actual_gesture == prediction:
            print("  RESULT: \033[92mCORRECT\033[0m")
        else:
            print("  RESULT: \033[91mINCORRECT\033[0m")
        
        time.sleep(2)

except KeyboardInterrupt:
    print("\n--- Simulation stopped ---")
except Exception as e:
    print(f"\nAn error occurred during simulation: {e}")