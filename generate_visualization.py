import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import dsp_utils  # Our DSP library
import warnings
import os
import random

# Suppress warnings
warnings.filterwarnings('ignore')

# --- Input/Output File Definitions ---
RAW_DATA_FILEPATH = "EMG-data.csv"
NEW_SAMPLE_FILE = "EMG-data-gesture-samples-7.5SEC.csv" # New file
CHANNEL_TO_PLOT = 'channel4' # We'll use the same channel

# --- *** THIS IS THE CHANGE *** ---
PLOT_DURATION_SEC = 2.0 # Changed from 2.0 to zoom in on the wave
PLOT_WINDOW_SAMPLES = int(dsp_utils.SAMPLE_RATE_HZ * PLOT_DURATION_SEC) # 1500 samples

# Gesture map
gesture_map = {
    1: "Hand at Rest",
    2: "Hand Clenched (Fist)",
    3: "Wrist Flexion",
    4: "Wrist Extension",
    5: "Radial Deviations",
    6: "Ulnar Deviations",
    7: "Extended Palm"
}

# ===================================================================
# PART 1: EXTRACT 7.5-SECOND SAMPLES FROM RAW DATA
# ===================================================================

print(f"Loading full raw dataset from '{RAW_DATA_FILEPATH}'...")
try:
    df_raw = pd.read_csv(RAW_DATA_FILEPATH, low_memory=False)
except FileNotFoundError:
    print(f"Error: '{RAW_DATA_FILEPATH}' not found.")
    exit()

# Clean data
df_raw = df_raw.apply(pd.to_numeric, errors='coerce').dropna()
df_raw = df_raw.astype(float)
df_raw['class'] = df_raw['class'].astype(int)
df_raw = df_raw.reset_index(drop=True) # Reset index after dropna

print(f"Finding one {PLOT_DURATION_SEC}-second ({PLOT_WINDOW_SAMPLES}-sample) window for each gesture...")
all_gesture_samples = []
emg_channels = [f'channel{i}' for i in range(1, 9)]

for gesture_id in range(1, 8): # For gestures 1 through 7
    print(f"Searching for Gesture {gesture_id}...")
    
    # Find the first row where this gesture appears
    first_occurrence = df_raw[df_raw['class'] == gesture_id].index.min()
    
    if pd.isna(first_occurrence):
        print(f"Warning: No data found for Gesture {gesture_id}. Skipping.")
        continue
        
    # Check if there's enough data for a full window
    if first_occurrence + PLOT_WINDOW_SAMPLES > len(df_raw):
        print(f"Warning: Not enough data for a full 7.5s window for Gesture {gesture_id}. Skipping.")
        continue
        
    # Get the 1500-sample window starting from that row
    gesture_window_df = df_raw.loc[first_occurrence : first_occurrence + PLOT_WINDOW_SAMPLES - 1].copy()
    
    if len(gesture_window_df) == PLOT_WINDOW_SAMPLES:
        all_gesture_samples.append(gesture_window_df)
    else:
        # This case might happen if there's a break in indices
        print(f"Warning: Could not extract a continuous 7.5s window for Gesture {gesture_id}. Skipping.")

if not all_gesture_samples:
    print("Error: Could not extract any gesture samples.")
    exit()

# Combine all 7 windows into one new DataFrame
df_new_samples = pd.concat(all_gesture_samples)

# --- Save the New Sample File ---
df_new_samples.to_csv(NEW_SAMPLE_FILE, index=False)
print(f"\nSuccessfully saved 7 large windows to '{NEW_SAMPLE_FILE}'")


# ===================================================================
# PART 2: GENERATE PLOTS FROM THE EXTRACTED SAMPLES
# ===================================================================

def create_smooth_signal(signal):
    rectified_signal = np.abs(signal)
    rectified_series = pd.Series(rectified_signal)
    # We still use the small 40-sample window for the rolling average
    smooth_signal = rectified_series.rolling(window=dsp_utils.WINDOW_SAMPLES, min_periods=1, center=True).mean()
    return smooth_signal

print("\nGenerating 7 large comparison plots (one for each gesture)...")

gesture_ids = sorted(df_new_samples['class'].unique())

for gesture_id in gesture_ids:
    print(f"  Processing Gesture {gesture_id}...")
    
    sample_to_plot_df = df_new_samples[df_new_samples['class'] == gesture_id]
    gesture_name = gesture_map.get(gesture_id, f"Gesture {gesture_id}")

    # --- Create all 3 Signal Versions ---
    raw_signal = sample_to_plot_df[CHANNEL_TO_PLOT].values
    filtered_signal = dsp_utils.apply_bandpass_filter(raw_signal)
    smooth_signal = create_smooth_signal(filtered_signal)
    time_axis = np.arange(len(raw_signal)) / dsp_utils.SAMPLE_RATE_HZ

    # --- Generate and Save the Plot ---
    plt.figure(figsize=(14, 8))
    plt.plot(time_axis, raw_signal, label=f'1. Raw Signal', color='blue', alpha=0.5)
    plt.plot(time_axis, filtered_signal, label=f'2. Filtered Signal (for ML Features)', color='red', alpha=0.8)
    plt.plot(time_axis, smooth_signal, label=f'3. Smooth "Effort" Signal', color='green', linewidth=3)
    
    plt.title(f'DSP Signal Comparison for "{gesture_name}" ({PLOT_DURATION_SEC} sec)', fontsize=16)
    plt.xlabel('Time (seconds)', fontsize=12)
    plt.ylabel('Amplitude (Voltage)', fontsize=12)
    plt.legend(loc='upper right', fontsize=10)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.axhline(0, color='black', linewidth=0.5)
    plt.tight_layout()

    plot_filename = f"dsp_comparison_2.0sec_{gesture_id}_{gesture_name.replace(' ', '_')}.png"
    plt.savefig(plot_filename)
    print(f"    Saved plot to '{plot_filename}'")
    
    plt.close()

print(f"\n--- All 7 (2.0-second) visualization plots created successfully ---")
print("--- Visualization script complete ---")