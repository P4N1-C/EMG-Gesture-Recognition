from collections import deque
from functools import lru_cache
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi
from skimage.util.shape import view_as_windows
from sklearn.model_selection import StratifiedGroupKFold

# --- Parameters ---
SAMPLE_RATE_HZ = 200
LOW_CUT_HZ = 20
HIGH_CUT_HZ = 95
FILTER_ORDER = 4
WINDOW_SAMPLES = int(SAMPLE_RATE_HZ * 0.2)  # 40 samples
STEP_SAMPLES = int(SAMPLE_RATE_HZ * 0.1)    # 20 samples

EMG_CHANNELS = [f'channel{i}' for i in range(1, 9)]
FEATURE_NAMES = ['mav', 'rms', 'wl', 'ssi', 'zc', 'wamp']
FEATURE_COLUMN_NAMES = [f'ch{i}_{feat}' for i in range(1, 9) for feat in FEATURE_NAMES]
SUBJECT_COLUMN_CANDIDATES = ('subject', 'subject_id', 'participant', 'participant_id', 'label')
RECORDING_COLUMN_CANDIDATES = ('recording', 'recording_id', 'session', 'session_id')

# Authoritative class mapping from the UCI / Kaggle EMG-data.csv dataset.
# Class 0 is unmarked transition/background data (filtered out before modeling);
# classes 1-7 are the target gesture classes.
UNMARKED_CLASS_ID = 0
GESTURE_MAP = {
    1: "Hand at Rest",
    2: "Hand Clenched (Fist)",
    3: "Wrist Flexion",
    4: "Wrist Extension",
    5: "Radial Deviations",
    6: "Ulnar Deviations",
    7: "Extended Palm",
}
ALL_CLASS_LABELS = {
    UNMARKED_CLASS_ID: "Unmarked Data",
    **GESTURE_MAP,
}


def get_gesture_name(gesture_id, default=None):
    """Returns the authoritative gesture name for a numeric class ID."""
    if default is None:
        default = f"Unknown ({gesture_id})"
    return ALL_CLASS_LABELS.get(int(gesture_id), default)


# --- Functions ---

@lru_cache(maxsize=8)
def _design_bandpass_sos(sample_rate_hz, low_cut_hz, high_cut_hz, filter_order):
    nyquist = 0.5 * sample_rate_hz
    low = low_cut_hz / nyquist
    high = high_cut_hz / nyquist
    return butter(filter_order, [low, high], btype='band', output='sos')


def get_bandpass_sos():
    """Returns second-order sections (SOS) for the configured Butterworth bandpass filter."""
    return _design_bandpass_sos(SAMPLE_RATE_HZ, LOW_CUT_HZ, HIGH_CUT_HZ, FILTER_ORDER).copy()


def init_filter_state(initial_sample, sos=None):
    """
    Computes steady-state initial conditions (zi) for sosfilt scaled by the
    first sample so baseline DC offsets do not introduce startup transients.
    """
    if sos is None:
        sos = get_bandpass_sos()
    zi_unit = sosfilt_zi(sos)
    sample = np.asarray(initial_sample, dtype=float)
    if sample.ndim == 0:
        return zi_unit * float(sample)
    if sample.ndim == 1:
        return zi_unit[:, :, np.newaxis] * sample[np.newaxis, np.newaxis, :]
    raise ValueError(f"Expected scalar or 1D initial_sample, got shape {sample.shape}.")


def apply_bandpass_filter(signal, zi=None, return_state=False):
    """
    Applies a causal Butterworth bandpass filter (sosfilt) to a 1D channel
    signal or a 2D (n_samples, n_channels) array along axis=0.
    """
    arr = np.asarray(signal, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D signal array, got shape {arr.shape}.")
    if arr.shape[0] == 0:
        empty = arr.copy()
        return (empty, zi) if return_state else empty

    sos = get_bandpass_sos()
    if zi is None:
        zi = init_filter_state(arr[0], sos=sos)
    filtered_signal, zf = sosfilt(sos, arr, axis=0, zi=zi)
    if return_state:
        return filtered_signal, zf
    return filtered_signal


def extract_window_features(window_2d):
    """
    Calculates all channel features for a 2D filtered window of shape
    (window_samples, n_channels), returning a flat list ordered by channel.
    """
    arr = np.asarray(window_2d, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D window array, got shape {arr.shape}.")
    features = []
    for channel_index in range(arr.shape[1]):
        features.extend(extract_features_for_window(arr[:, channel_index]))
    return features


class StreamingBandpassFilter:
    """
    Stateful causal bandpass filter (sosfilt) for continuous multi-channel EMG streaming.
    Preserving filter state (zi) across samples/chunks prevents window-boundary
    artifacts and matches offline causal filtering sample-for-sample.
    """

    def __init__(self, n_channels=len(EMG_CHANNELS)):
        if n_channels < 1:
            raise ValueError("n_channels must be >= 1.")
        self.n_channels = int(n_channels)
        self.sos = get_bandpass_sos()
        self.zi = None

    def reset(self):
        """Resets filter state for a new continuous stream or recording."""
        self.zi = None

    def filter_sample(self, sample):
        """Filters a single multi-channel sample of shape (n_channels,) causally."""
        sample_arr = np.asarray(sample, dtype=float)
        if sample_arr.shape != (self.n_channels,):
            raise ValueError(
                f"Expected sample shape ({self.n_channels},), got {sample_arr.shape}."
            )
        return self.filter_chunk(sample_arr[np.newaxis, :])[0]

    def filter_chunk(self, chunk):
        """Filters a contiguous chunk of shape (n_samples, n_channels) causally."""
        chunk_arr = np.asarray(chunk, dtype=float)
        if chunk_arr.ndim != 2 or chunk_arr.shape[1] != self.n_channels:
            raise ValueError(
                f"Expected chunk shape (n_samples, {self.n_channels}), got {chunk_arr.shape}."
            )
        if chunk_arr.shape[0] == 0:
            return chunk_arr.copy()
        if self.zi is None:
            self.zi = init_filter_state(chunk_arr[0], sos=self.sos)
        filtered, self.zi = sosfilt(self.sos, chunk_arr, axis=0, zi=self.zi)
        return filtered


class StreamingEMGProcessor:
    """
    Causal streaming DSP pipeline: filters incoming EMG samples continuously via
    StreamingBandpassFilter, maintains a sliding window of filtered samples, and
    extracts feature vectors every STEP_SAMPLES once WINDOW_SAMPLES are available.
    """

    def __init__(
        self,
        n_channels=len(EMG_CHANNELS),
        window_samples=WINDOW_SAMPLES,
        step_samples=STEP_SAMPLES,
    ):
        if window_samples < 1 or step_samples < 1:
            raise ValueError("window_samples and step_samples must be >= 1.")
        self.n_channels = int(n_channels)
        self.window_samples = int(window_samples)
        self.step_samples = int(step_samples)
        self.filter = StreamingBandpassFilter(n_channels=self.n_channels)
        self._buffer = deque(maxlen=self.window_samples)
        self._samples_until_emit = self.window_samples

    def reset(self):
        """Resets filter state and buffered window samples."""
        self.filter.reset()
        self._buffer.clear()
        self._samples_until_emit = self.window_samples

    def _push_filtered_row(self, filtered_row):
        self._buffer.append(filtered_row)
        self._samples_until_emit -= 1
        if self._samples_until_emit == 0:
            self._samples_until_emit = self.step_samples
            return extract_window_features(np.asarray(self._buffer, dtype=float))
        return None

    def process_sample(self, sample):
        """
        Processes one raw sample of shape (n_channels,) and returns a feature list
        when a window completes, or None otherwise.
        """
        filtered = self.filter.filter_sample(sample)
        return self._push_filtered_row(filtered)

    def process_chunk(self, chunk):
        """
        Processes a 2D chunk of raw samples of shape (n_samples, n_channels) and
        returns a list of feature vectors for all windows completed within it.
        """
        filtered_chunk = self.filter.filter_chunk(chunk)
        features_list = []
        for row in filtered_chunk:
            features = self._push_filtered_row(row)
            if features is not None:
                features_list.append(features)
        return features_list


def extract_features_for_window(window_data):
    """
    Calculates all 6 features for a single window (1D array).
    """
    features = [
        np.mean(np.abs(window_data)),                      # MAV
        np.sqrt(np.mean(window_data ** 2)),                # RMS
        np.sum(np.abs(np.diff(window_data))),              # WL
        np.sum(window_data ** 2),                          # SSI
        np.sum(((window_data[:-1] * window_data[1:]) < 0)),  # ZC
        np.sum(np.abs(np.diff(window_data)) > 0.01),       # WAMP
    ]
    return features


def _normalize_group_series(series):
    """Normalizes integer-valued float IDs (e.g. 1.0 -> 1) while keeping strings intact."""
    numeric = pd.to_numeric(series, errors='coerce')
    if numeric.notna().all() and np.all(np.isfinite(numeric)) and np.all(numeric == np.floor(numeric)):
        return numeric.astype(int)
    return series


def load_raw_data(filepath):
    """
    Loads and cleans a raw EMG CSV file without filtering or windowing.
    """
    print(f"--- [DSP STEP] Loading {filepath} ---")

    try:
        df_raw = pd.read_csv(filepath, low_memory=False)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

    label_column = 'class'
    if not all(col in df_raw.columns for col in EMG_CHANNELS) or label_column not in df_raw.columns:
        print("Error: File does not contain expected columns.")
        return None

    numeric_cols = list(EMG_CHANNELS) + [label_column]
    if 'time' in df_raw.columns:
        numeric_cols.append('time')

    for col in numeric_cols:
        df_raw[col] = pd.to_numeric(df_raw[col], errors='coerce')

    group_col, _ = detect_group_column(df_raw, require_multiple=False)
    required_cols = numeric_cols + ([group_col] if group_col and group_col not in numeric_cols else [])
    df_raw = df_raw.dropna(subset=required_cols).copy()

    for col in EMG_CHANNELS:
        df_raw[col] = df_raw[col].astype(float)
    df_raw[label_column] = df_raw[label_column].astype(int)
    if 'time' in df_raw.columns:
        df_raw['time'] = df_raw['time'].astype(float)
    if group_col:
        df_raw[group_col] = _normalize_group_series(df_raw[group_col])

    df_raw = df_raw.reset_index(drop=True)
    return df_raw


def detect_group_column(df_raw, group_col=None, require_multiple=True):
    """
    Detects a subject or recording identifier column in df_raw.
    Returns (column_name, kind) where kind is 'subject' or 'recording', or (None, None).
    """
    if group_col is not None:
        if group_col not in df_raw.columns:
            raise ValueError(f"Specified group column '{group_col}' not found in data.")
        kind = 'recording' if group_col in RECORDING_COLUMN_CANDIDATES else 'subject'
        return group_col, kind

    for candidates, kind in (
        (SUBJECT_COLUMN_CANDIDATES, 'subject'),
        (RECORDING_COLUMN_CANDIDATES, 'recording'),
    ):
        for col in candidates:
            if col not in df_raw.columns:
                continue
            valid = df_raw[col].dropna()
            if valid.empty:
                continue
            if col == 'label' and 'class' in df_raw.columns:
                try:
                    if df_raw[col].astype(float).equals(df_raw['class'].astype(float)):
                        continue
                except (TypeError, ValueError):
                    pass
            if not require_multiple or valid.nunique() >= 2:
                return col, kind

    return None, None


def assign_recording_ids(df_raw, group_col=None):
    """
    Assigns an integer recording ID to each row so filtering and windowing
    never cross subject, recording, time-reset, or slice boundaries.
    """
    if df_raw.empty:
        return pd.Series(dtype=int, index=df_raw.index)

    breaks = np.zeros(len(df_raw), dtype=bool)

    col, _ = detect_group_column(df_raw, group_col=group_col, require_multiple=False)
    if col is not None:
        vals = df_raw[col].to_numpy()
        breaks[1:] |= (vals[1:] != vals[:-1])

    if 'time' in df_raw.columns:
        time_vals = df_raw['time'].to_numpy(dtype=float)
        breaks[1:] |= (time_vals[1:] < time_vals[:-1])

    if pd.api.types.is_integer_dtype(df_raw.index):
        idx_vals = df_raw.index.to_numpy()
        breaks[1:] |= (np.diff(idx_vals) != 1)

    return pd.Series(np.cumsum(breaks), index=df_raw.index, dtype=int)


def _group_has_valid_window(df_group):
    """Returns True if df_group has at least one contiguous labeled segment >= WINDOW_SAMPLES."""
    rec_ids = assign_recording_ids(df_group)
    for _, df_rec in df_group.groupby(rec_ids, sort=False):
        if len(df_rec) < WINDOW_SAMPLES:
            continue
        pos = np.arange(len(df_rec))
        nonzero_pos = pos[df_rec['class'].to_numpy() != UNMARKED_CLASS_ID]
        if len(nonzero_pos) < WINDOW_SAMPLES:
            continue
        breaks = np.where(np.diff(nonzero_pos) != 1)[0] + 1
        for seg in np.split(nonzero_pos, breaks):
            if len(seg) >= WINDOW_SAMPLES:
                return True
    return False


def _stratified_group_split(df_nonzero, group_series, test_size, random_state):
    """
    Splits group IDs into disjoint train and test sets using StratifiedGroupKFold
    while keeping all classes represented across both splits when possible.
    """
    unique_groups = pd.unique(group_series)
    n_groups = len(unique_groups)
    if n_groups < 2:
        raise ValueError("Need at least 2 groups for a group-wise split.")

    n_splits = min(n_groups, 10)
    n_test_folds = max(1, min(n_splits - 1, int(round(test_size * n_splits))))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y_vals = df_nonzero['class'].to_numpy()
    groups_vals = group_series.to_numpy()
    folds = [np.unique(groups_vals[test_idx]) for _, test_idx in sgkf.split(df_nonzero, y_vals, groups_vals)]

    total_samples = len(df_nonzero)
    best_score = None
    best_test_groups = None

    for fold_combo in combinations(range(n_splits), n_test_folds):
        test_groups = np.concatenate([folds[i] for i in fold_combo])
        test_mask = np.isin(groups_vals, test_groups)
        train_classes = set(y_vals[~test_mask])
        test_classes = set(y_vals[test_mask])
        shared_classes = len(train_classes & test_classes)
        # Prefer splits where train covers all classes, then test covers all classes,
        # then closest to target test_size.
        size_diff = abs((test_mask.sum() / total_samples) - test_size)
        score = (-len(train_classes), -shared_classes, size_diff)
        if best_score is None or score < best_score:
            best_score = score
            best_test_groups = set(test_groups.tolist())

    train_groups = [g for g in unique_groups.tolist() if g not in best_test_groups]
    test_groups = [g for g in unique_groups.tolist() if g in best_test_groups]
    return train_groups, test_groups


def _split_single_recording_segments(df_raw, test_size, random_state):
    """
    Fallback when neither multiple subjects nor multiple recordings exist:
    splits contiguous labeled segments before windowing so no sample is shared
    between train and test.
    """
    df_nonzero = df_raw[df_raw['class'] != UNMARKED_CLASS_ID]
    if df_nonzero.empty:
        raise ValueError("No labeled gesture samples found to split.")

    pos = np.arange(len(df_raw))
    nonzero_mask = df_raw['class'].to_numpy() != UNMARKED_CLASS_ID
    nonzero_indices = df_raw.index.to_numpy()[nonzero_mask]
    nonzero_pos = pos[nonzero_mask]
    nonzero_classes = df_nonzero['class'].to_numpy()

    seg_breaks = (np.diff(nonzero_pos) != 1) | (nonzero_classes[1:] != nonzero_classes[:-1])
    seg_ids = np.concatenate(([0], np.cumsum(seg_breaks)))

    # If each class appears in >= 2 contiguous segments, split whole segments.
    class_seg_counts = (
        pd.DataFrame({'class': nonzero_classes, 'seg': seg_ids})
        .groupby('class')['seg']
        .nunique()
    )
    if (class_seg_counts >= 2).all() and len(np.unique(seg_ids)) >= 2:
        train_segs, test_segs = _stratified_group_split(
            df_nonzero, pd.Series(seg_ids, index=df_nonzero.index), test_size, random_state
        )
        train_idx = nonzero_indices[np.isin(seg_ids, train_segs)]
        test_idx = nonzero_indices[np.isin(seg_ids, test_segs)]
        return (
            df_raw.loc[train_idx].copy(),
            df_raw.loc[test_idx].copy(),
            {
                'mode': 'segment',
                'group_col': None,
                'train_groups': train_segs,
                'test_groups': test_segs,
            },
        )

    # Otherwise split each contiguous segment chronologically before windowing.
    train_parts = []
    test_parts = []
    for seg_id in np.unique(seg_ids):
        seg_df = df_raw.loc[nonzero_indices[seg_ids == seg_id]]
        if len(seg_df) < 2 * WINDOW_SAMPLES:
            train_parts.append(seg_df)
            continue
        split_at = int(round(len(seg_df) * (1.0 - test_size)))
        split_at = max(WINDOW_SAMPLES, min(len(seg_df) - WINDOW_SAMPLES, split_at))
        train_parts.append(seg_df.iloc[:split_at])
        test_parts.append(seg_df.iloc[split_at:])

    df_train_raw = pd.concat(train_parts) if train_parts else df_raw.iloc[0:0].copy()
    df_test_raw = pd.concat(test_parts) if test_parts else df_raw.iloc[0:0].copy()
    return (
        df_train_raw,
        df_test_raw,
        {
            'mode': 'segment',
            'group_col': None,
            'train_groups': ['prefix'],
            'test_groups': ['suffix'],
        },
    )


def split_raw_data(df_raw, test_size=0.3, random_state=42, group_col=None):
    """
    Splits raw EMG samples into train and test DataFrames BEFORE filtering and
    overlapping window generation to prevent window-overlap data leakage.

    Priority:
    1. Subject-wise split if a subject identifier column (>= 2 subjects) exists.
    2. Recording-wise split if a recording column or time-reset recordings (>= 2) exist.
    3. Contiguous segment-wise split before windowing as a fallback.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1.")

    col, kind = detect_group_column(df_raw, group_col=group_col, require_multiple=True)
    if col is not None:
        valid_groups = [g for g, grp in df_raw.groupby(col, sort=False) if _group_has_valid_window(grp)]
        df_valid = df_raw[df_raw[col].isin(valid_groups)]
        df_nonzero = df_valid[df_valid['class'] != UNMARKED_CLASS_ID]
        if df_nonzero[col].nunique() >= 2:
            train_groups, test_groups = _stratified_group_split(
                df_nonzero, df_nonzero[col], test_size, random_state
            )
            df_train_raw = df_raw[df_raw[col].isin(train_groups)].copy()
            df_test_raw = df_raw[df_raw[col].isin(test_groups)].copy()
            return (
                df_train_raw,
                df_test_raw,
                {
                    'mode': kind,
                    'group_col': col,
                    'train_groups': train_groups,
                    'test_groups': test_groups,
                },
            )

    recording_ids = assign_recording_ids(df_raw, group_col=group_col)
    df_with_rec = df_raw.copy()
    df_with_rec['_recording_id'] = recording_ids
    valid_recs = [r for r, grp in df_with_rec.groupby('_recording_id', sort=False) if _group_has_valid_window(grp)]
    df_valid_rec = df_with_rec[df_with_rec['_recording_id'].isin(valid_recs)]
    df_nonzero_rec = df_valid_rec[df_valid_rec['class'] != UNMARKED_CLASS_ID]
    if df_nonzero_rec['_recording_id'].nunique() >= 2:
        train_recs, test_recs = _stratified_group_split(
            df_nonzero_rec, df_nonzero_rec['_recording_id'], test_size, random_state
        )
        df_train_raw = df_raw[recording_ids.isin(train_recs)].copy()
        df_test_raw = df_raw[recording_ids.isin(test_recs)].copy()
        return (
            df_train_raw,
            df_test_raw,
            {
                'mode': 'recording',
                'group_col': None,
                'train_groups': train_recs,
                'test_groups': test_recs,
            },
        )

    print(
        "Warning: Fewer than 2 subjects or recordings found; "
        "splitting contiguous segments before windowing."
    )
    return _split_single_recording_segments(df_raw, test_size, random_state)


def process_raw_dataframe(df_raw, group_col=None):
    """
    Filters, segments into contiguous labeled blocks per recording,
    windows, and extracts features from a raw EMG DataFrame.
    """
    column_names = list(FEATURE_COLUMN_NAMES) + ['gesture']

    if df_raw is None or df_raw.empty:
        return pd.DataFrame(columns=column_names)

    label_column = 'class'
    recording_ids = assign_recording_ids(df_raw, group_col=group_col)
    processed_features_list = []

    for _, df_rec in df_raw.groupby(recording_ids, sort=False):
        if len(df_rec) < WINDOW_SAMPLES:
            continue

        filtered_emg = apply_bandpass_filter(df_rec[EMG_CHANNELS].to_numpy(dtype=float))
        df_rec_filtered = pd.DataFrame(filtered_emg, columns=EMG_CHANNELS, index=df_rec.index)
        df_rec_filtered[label_column] = df_rec[label_column].to_numpy()
        df_rec_filtered['_rec_pos'] = np.arange(len(df_rec_filtered))

        df_nonzero = df_rec_filtered[df_rec_filtered[label_column] != UNMARKED_CLASS_ID]
        if len(df_nonzero) < WINDOW_SAMPLES:
            continue

        # Split wherever unmarked (class 0) rows were removed so windows never span gaps.
        rec_pos = df_nonzero['_rec_pos'].to_numpy()
        segment_breaks = np.where(np.diff(rec_pos) != 1)[0] + 1
        segments = np.split(np.arange(len(df_nonzero)), segment_breaks)

        emg_values = df_nonzero[EMG_CHANNELS].to_numpy()
        label_values = df_nonzero[label_column].to_numpy()

        for seg_idx in segments:
            if len(seg_idx) < WINDOW_SAMPLES:
                continue

            seg_emg = emg_values[seg_idx]
            seg_labels = label_values[seg_idx]

            windowed_emg = view_as_windows(
                seg_emg,
                (WINDOW_SAMPLES, len(EMG_CHANNELS)),
                step=(STEP_SAMPLES, len(EMG_CHANNELS)),
            )[:, 0, :, :]

            windowed_labels_raw = view_as_windows(
                seg_labels,
                WINDOW_SAMPLES,
                step=STEP_SAMPLES,
            )
            windowed_labels = np.array(
                [np.bincount(win).argmax() for win in windowed_labels_raw]
            )

            for i in range(windowed_emg.shape[0]):
                features_for_this_window = extract_window_features(windowed_emg[i])
                features_for_this_window.append(int(windowed_labels[i]))
                processed_features_list.append(features_for_this_window)

    df_features = pd.DataFrame(processed_features_list, columns=column_names)
    return df_features


def process_raw_data_file(filepath):
    """
    Loads a raw data CSV, filters, windows, and extracts
    features, returning a processed DataFrame.
    """
    df_raw = load_raw_data(filepath)
    if df_raw is None:
        return None

    print("Applying bandpass filter, segmenting, and extracting features...")
    df_features = process_raw_dataframe(df_raw)
    print("--- [DSP STEP] Processing complete. ---")
    return df_features
