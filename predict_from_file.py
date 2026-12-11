import pandas as pd
import numpy as np
import joblib
import dsp_utils  # Our DSP library
import time
import random
import warnings

warnings.filterwarnings('ignore')

MODEL_FILENAME = 'gesture_model.pkl'
RAW_DATA_FILEPATH = 'EMG-data.csv'

feature_names_list = dsp_utils.FEATURE_COLUMN_NAMES
gesture_map = dsp_utils.GESTURE_MAP


def build_simulation_recordings(df_raw):
    """
    Splits raw data into continuous recordings and collects valid labeled window
    start positions that do not cross unmarked gaps or recording boundaries.
    """
    if df_raw is None or df_raw.empty:
        return []

    recording_ids = dsp_utils.assign_recording_ids(df_raw)
    recordings = []

    for _, df_rec in df_raw.groupby(recording_ids, sort=False):
        if len(df_rec) < dsp_utils.WINDOW_SAMPLES:
            continue

        emg = df_rec[dsp_utils.EMG_CHANNELS].to_numpy(dtype=float)
        labels = df_rec['class'].to_numpy(dtype=int)

        nonzero_pos = np.flatnonzero(labels != dsp_utils.UNMARKED_CLASS_ID)
        if len(nonzero_pos) < dsp_utils.WINDOW_SAMPLES:
            continue

        breaks = np.where(np.diff(nonzero_pos) != 1)[0] + 1
        valid_starts = []
        for seg in np.split(nonzero_pos, breaks):
            if len(seg) >= dsp_utils.WINDOW_SAMPLES:
                max_start = int(seg[-1]) - dsp_utils.WINDOW_SAMPLES + 1
                valid_starts.extend(range(int(seg[0]), max_start + 1))

        if valid_starts:
            recordings.append((emg, labels, valid_starts))

    return recordings


def extract_streamed_window_features(emg, win_start):
    """
    Streams the continuous recording prefix through StreamingBandpassFilter up to
    win_start + WINDOW_SAMPLES so filter state matches training and live streaming.
    """
    stream_filter = dsp_utils.StreamingBandpassFilter(n_channels=emg.shape[1])
    prefix = emg[:win_start + dsp_utils.WINDOW_SAMPLES]
    filtered_prefix = stream_filter.filter_chunk(prefix)
    filtered_window = filtered_prefix[-dsp_utils.WINDOW_SAMPLES:]
    return dsp_utils.extract_window_features(filtered_window)


def run_file_simulation(
    model_filename=MODEL_FILENAME,
    raw_data_filepath=RAW_DATA_FILEPATH,
    max_predictions=None,
    sleep_seconds=2.0,
    rng=None,
):
    """
    Runs a prediction prototype demo by randomly sampling labeled windows from
    a historical raw EMG CSV file (filtering each recording prefix causally and
    pausing between outputs for display).
    """
    print(f"Loading trained model from '{model_filename}'...")
    try:
        model = joblib.load(model_filename)
        print("Model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model file '{model_filename}' not found.")
        print("Please run 'train_model.py' first to create the model.")
        return []

    print(f"Loading raw data file '{raw_data_filepath}' for simulation...")
    df_raw = dsp_utils.load_raw_data(raw_data_filepath)
    if df_raw is None:
        return []

    recordings = build_simulation_recordings(df_raw)
    if not recordings:
        print("Error: No valid labeled gesture windows found for simulation.")
        return []

    total_windows = sum(len(starts) for _, _, starts in recordings)
    print(f"Raw data loaded. Found {len(recordings)} continuous recordings ({total_windows} valid windows).")

    chooser = rng if rng is not None else random
    results = []

    print("\n--- Starting Historical File Prediction Prototype ---")
    print("Streaming recording context through causal sosfilt and predicting on 0.2s windows...")
    print("Press Ctrl+C to stop.")

    try:
        while max_predictions is None or len(results) < max_predictions:
            emg, labels, valid_starts = chooser.choice(recordings)
            win_start = chooser.choice(valid_starts)

            win_labels = labels[win_start : win_start + dsp_utils.WINDOW_SAMPLES]
            actual_gesture = int(np.bincount(win_labels).argmax())

            processed_features = extract_streamed_window_features(emg, win_start)
            features_df = pd.DataFrame([processed_features], columns=feature_names_list)
            prediction = int(model.predict(features_df)[0])
            results.append((actual_gesture, prediction))

            print("---------------------------------")
            print(f"  ACTUAL GESTURE: {gesture_map.get(actual_gesture, 'Unknown')}")
            print(f" PREDICTED GESTURE: {gesture_map.get(prediction, 'Unknown')}")

            if actual_gesture == prediction:
                print("  RESULT: \033[92mCORRECT\033[0m")
            else:
                print("  RESULT: \033[91mINCORRECT\033[0m")

            if sleep_seconds > 0 and (max_predictions is None or len(results) < max_predictions):
                time.sleep(sleep_seconds)

    except KeyboardInterrupt:
        print("\n--- Simulation stopped ---")
    except Exception as e:
        print(f"\nAn error occurred during simulation: {e}")

    return results


if __name__ == "__main__":
    run_file_simulation()