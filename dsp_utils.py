import numpy as np
from scipy.signal import butter, filtfilt
from skimage.util.shape import view_as_windows

# --- Parameters ---
SAMPLE_RATE_HZ = 200
LOW_CUT_HZ = 20
HIGH_CUT_HZ = 95
FILTER_ORDER = 4
WINDOW_SAMPLES = int(SAMPLE_RATE_HZ * 0.2) # 40 samples
STEP_SAMPLES = int(SAMPLE_RATE_HZ * 0.1) # 20 samples

# --- Functions ---

def apply_bandpass_filter(signal):
    """
    Applies a bandpass filter to a single EMG channel.
    """
    nyquist = 0.5 * SAMPLE_RATE_HZ
    low = LOW_CUT_HZ / nyquist
    high = HIGH_CUT_HZ / nyquist
    b, a = butter(FILTER_ORDER, [low, high], btype='band')
    filtered_signal = filtfilt(b, a, signal.astype(float))
    return filtered_signal

def extract_features_for_window(window_data):
    """
    Calculates all 6 features for a single window (1D array).
    """
    features = [
        np.mean(np.abs(window_data)), # MAV
        np.sqrt(np.mean(window_data**2)), # RMS
        np.sum(np.abs(np.diff(window_data))), # WL
        np.sum(window_data**2), # SSI
        np.sum(((window_data[:-1] * window_data[1:]) < 0)), # ZC
        np.sum(np.abs(np.diff(window_data)) > 0.01) # WAMP
    ]
    return features

def process_raw_data_file(filepath):
    """
    Loads a raw data CSV, filters, windows, and extracts
    features, returning a processed DataFrame.
    """
    import pandas as pd # Import locally
    
    print(f"--- [DSP STEP] Processing {filepath} ---")
    
    try:
        df_raw = pd.read_csv(filepath, low_memory=False)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

    emg_channels = [f'channel{i}' for i in range(1, 9)]
    label_column = 'class'
    
    if not all(col in df_raw.columns for col in emg_channels) or label_column not in df_raw.columns:
        print("Error: File does not contain expected columns.")
        return None
    
    df_raw = df_raw.apply(pd.to_numeric, errors='coerce').dropna()
    df_raw = df_raw.astype(float)
    df_raw[label_column] = df_raw[label_column].astype(int)
    df_raw = df_raw[df_raw[label_column] != 0].copy()
    print(f"Removed 'rest' class (0). {len(df_raw)} samples remaining.")

    print("Applying bandpass filter...")
    df_filtered = pd.DataFrame()
    for col in emg_channels:
        df_filtered[col] = apply_bandpass_filter(df_raw[col])
    
    print("Segmenting and Extracting Features...")
    windowed_emg = view_as_windows(
        df_filtered[emg_channels].values,
        (WINDOW_SAMPLES, len(emg_channels)),
        step=(STEP_SAMPLES, len(emg_channels))
    ).squeeze()
    
    windowed_labels_raw = view_as_windows(
        df_raw[label_column].values,
        WINDOW_SAMPLES,
        step=STEP_SAMPLES
    )
    windowed_labels = np.array([np.bincount(win).argmax() for win in windowed_labels_raw])

    processed_features_list = []
    for i in range(windowed_emg.shape[0]):
        window = windowed_emg[i]
        window_label = windowed_labels[i]
        features_for_this_window = []
        for channel_index in range(window.shape[1]):
            features_for_this_window.extend(
                extract_features_for_window(window[:, channel_index])
            )
        features_for_this_window.append(window_label)
        processed_features_list.append(features_for_this_window)

    print("Creating final feature DataFrame...")
    feature_names = ['mav', 'rms', 'wl', 'ssi', 'zc', 'wamp']
    column_names = []
    for i in range(1, 9):
        for feat in feature_names:
            column_names.append(f'ch{i}_{feat}')
    column_names.append('gesture')
            
    df_features = pd.DataFrame(processed_features_list, columns=column_names)
    print("--- [DSP STEP] Processing complete. ---")
    return df_features