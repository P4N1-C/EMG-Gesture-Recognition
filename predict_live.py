import joblib
import dsp_utils  # Your DSP library (filter, extract features)
import numpy as np
import pandas as pd
import time
import warnings

# --- HARDWARE-SPECIFIC LIBRARY ---
# You would need to install this to run on a real sensor
# e.g., pip install pyserial
import serial 

# Suppress scikit-learn warnings
warnings.filterwarnings('ignore', category=UserWarning)

# --- 1. Define Constants ---
MODEL_FILENAME = 'gesture_model.pkl'
SENSOR_PORT = 'COM3'  # <<< IMPORTANT: You must change this to your sensor's port
BAUD_RATE = 9600      # <<< IMPORTANT: This must match your sensor's setting

# Gesture mapping
gesture_map = {
    1: "Gesture 1 (Fist)",
    2: "Gesture 2 (Wrist Flexion)",
    3: "Gesture 3 (Wrist Extension)",
    4: "Gesture 4 (Radial Deviation)",
    5: "Gesture 5 (Ulnar Deviation)",
    6: "Gesture 6 (Grip)",
    7: "Gesture 7 (Abduction)"
}

# --- 2. Load the "Brain" ---
print(f"Loading trained model from '{MODEL_FILENAME}'...")
try:
    model = joblib.load(MODEL_FILENAME)
    print("Model loaded successfully.")
except FileNotFoundError:
    print(f"Error: Model file '{MODEL_FILENAME}' not found.")
    print("Please run 'train_model.py' first to create the model.")
    exit()

# --- 3. Define Feature Names (to prevent warnings) ---
feature_names_list = []
feature_types = ['mav', 'rms', 'wl', 'ssi', 'zc', 'wamp']
for i in range(1, 9):
    for feat in feature_types:
        feature_names_list.append(f'ch{i}_{feat}')

# --- 4. Connect to the Live Sensor ---
print(f"Attempting to connect to sensor on {SENSOR_PORT} at {BAUD_RATE} baud...")
try:
    # This line creates the live connection to the hardware
    sensor_serial = serial.Serial(SENSOR_PORT, BAUD_RATE, timeout=1)
    time.sleep(2) # Wait for connection to establish
    print("Sensor connected successfully. Starting live predictions...")
    print("Press Ctrl+C to stop.")

except serial.SerialException as e:
    print(f"\n--- SENSOR CONNECTION FAILED ---")
    print(f"Error: {e}")
    print(f"Could not open port '{SENSOR_PORT}'.")
    print("Please check the following:")
    print("  1. Is the sensor plugged in?")
    print("  2. Is 'SENSOR_PORT' set to the correct port (e.g., 'COM3', 'COM4', etc.)?")
    print("  3. Are you using the correct 'BAUD_RATE'?")
    exit() # Stop the script

# --- 5. The Real-Time Loop ---
raw_data_buffer = []

try:
    while True:
        # --- a. READ FROM SENSOR ---
        # This part is hardware-specific. It reads one line of data.
        line = sensor_serial.readline().decode('utf-8').strip()
        
        # Only proceed if we got a valid line of data
        if line:
            try:
                # Assuming sensor sends 8 values, comma-separated
                # e.g., "0.1,0.2,0.1,0.5,0.2,0.1,0.3,0.4"
                raw_8_channels = [float(val) for val in line.split(',')]
                
                # Check if we got exactly 8 channels
                if len(raw_8_channels) == 8:
                    raw_data_buffer.append(raw_8_channels)
                else:
                    print(f"Warning: Received bad data (expected 8 channels, got {len(raw_8_channels)})")
                    
            except ValueError:
                # This happens if the line is not "0.1,0.2,..."
                print(f"Warning: Could not parse data line: '{line}'")
                continue # Skip this loop and try to read again

        # --- b. CHECK IF THE BUFFER IS FULL ---
        # Do we have a full 0.2s (40 samples) window?
        if len(raw_data_buffer) == dsp_utils.WINDOW_SAMPLES:
            
            # --- c. PROCESS THE CHUNK (DSP) ---
            window_to_process = np.array(raw_data_buffer)
            
            processed_features = []
            for i in range(window_to_process.shape[1]): # Loop 8 channels
                channel_data = window_to_process[:, i]
                filtered_channel = dsp_utils.apply_bandpass_filter(channel_data)
                channel_features = dsp_utils.extract_features_for_window(filtered_channel)
                processed_features.extend(channel_features)
            
            # --- d. PREDICT THE GESTURE (ML) ---
            features_df = pd.DataFrame([processed_features], columns=feature_names_list)
            prediction = model.predict(features_df)[0]
            
            # \r moves the cursor to the start of the line
            # end="" prevents a new line
            print(f" PREDICTED GESTURE: {gesture_map.get(prediction, 'Unknown'):<30}", end="\r")
            
            # --- e. SLIDE THE WINDOW ---
            # Remove the oldest 20 samples to make room for 20 new ones
            raw_data_buffer = raw_data_buffer[dsp_utils.STEP_SAMPLES:]

except KeyboardInterrupt:
    print("\n--- Stopping live prediction ---")
except Exception as e:
    print(f"\nAn error occurred during the loop: {e}")
finally:
    # --- 6. Always close the connection ---
    if 'sensor_serial' in locals() and sensor_serial.is_open:
        sensor_serial.close()
        print("Sensor connection closed.")