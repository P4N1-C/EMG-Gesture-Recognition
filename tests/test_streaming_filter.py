import os
import tempfile
import unittest
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import dsp_utils
import predict_from_file
import predict_live


def _make_continuous_emg(n_samples=300, n_channels=8, seed=123):
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / float(dsp_utils.SAMPLE_RATE_HZ)
    signals = np.zeros((n_samples, n_channels), dtype=float)
    for ch in range(n_channels):
        dc_offset = 0.5 * (ch + 1)
        freq = 30.0 + ch * 5.0
        signals[:, ch] = (
            dc_offset
            + 0.02 * np.sin(2.0 * np.pi * freq * t + ch * 0.25)
            + rng.normal(0.0, 0.002, size=n_samples)
        )
    return signals


class _FakeSerial:
    def __init__(self, lines):
        self._lines = list(lines)
        self._idx = 0
        self.is_open = True

    def readline(self):
        if self._idx >= len(self._lines):
            return b''
        line = self._lines[self._idx]
        self._idx += 1
        return line

    def close(self):
        self.is_open = False


class TestCausalStreamingFilter(unittest.TestCase):
    def test_sos_filter_is_strictly_causal(self):
        sig_a = _make_continuous_emg(n_samples=160, seed=1)
        sig_b = sig_a.copy()
        sig_b[80:, :] += 1e6

        out_a = dsp_utils.apply_bandpass_filter(sig_a)
        out_b = dsp_utils.apply_bandpass_filter(sig_b)

        np.testing.assert_array_equal(out_a[:80], out_b[:80])

    def test_steady_state_initialization_eliminates_dc_step_transient(self):
        dc_signal = np.full((120, 8), 42.5, dtype=float)
        batch_out = dsp_utils.apply_bandpass_filter(dc_signal)
        self.assertLess(np.max(np.abs(batch_out)), 1e-12)

        stream_filter = dsp_utils.StreamingBandpassFilter(n_channels=8)
        stream_out = np.vstack([stream_filter.filter_sample(row) for row in dc_signal])
        self.assertLess(np.max(np.abs(stream_out)), 1e-12)

    def test_streaming_filter_matches_batch_filter_sample_for_sample(self):
        raw = _make_continuous_emg(n_samples=250, seed=7)
        batch_filtered = dsp_utils.apply_bandpass_filter(raw)

        # Sample-by-sample streaming
        sample_filter = dsp_utils.StreamingBandpassFilter(n_channels=8)
        sample_streamed = np.vstack([sample_filter.filter_sample(row) for row in raw])
        np.testing.assert_allclose(sample_streamed, batch_filtered, atol=1e-13, rtol=1e-13)

        # Irregular chunk sizes
        chunk_filter = dsp_utils.StreamingBandpassFilter(n_channels=8)
        chunks = [raw[:1], raw[1:8], raw[8:25], raw[25:65], raw[65:120], raw[120:]]
        chunk_streamed = np.vstack([chunk_filter.filter_chunk(c) for c in chunks])
        np.testing.assert_allclose(chunk_streamed, batch_filtered, atol=1e-13, rtol=1e-13)

        # 1D apply_bandpass_filter matches channel 0 of 2D output
        ch0_filtered = dsp_utils.apply_bandpass_filter(raw[:, 0])
        np.testing.assert_allclose(ch0_filtered, batch_filtered[:, 0], atol=1e-13, rtol=1e-13)

    def test_streaming_processor_matches_training_pipeline_features(self):
        # Continuous 200-sample recording with 40-sample initial rest (class 0)
        # followed by 160 gesture samples (aligned to STEP_SAMPLES=20).
        raw = _make_continuous_emg(n_samples=200, seed=99)
        labels = np.array([0] * 40 + [2] * 80 + [5] * 80, dtype=int)

        df_raw = pd.DataFrame(raw, columns=dsp_utils.EMG_CHANNELS)
        df_raw['class'] = labels

        df_batch_features = dsp_utils.process_raw_dataframe(df_raw)
        batch_feature_matrix = df_batch_features[dsp_utils.FEATURE_COLUMN_NAMES].to_numpy()

        # Stream the full continuous recording sample-by-sample
        processor = dsp_utils.StreamingEMGProcessor()
        streamed_windows = []
        for row in raw:
            feats = processor.process_sample(row)
            if feats is not None:
                streamed_windows.append(feats)
        streamed_matrix = np.asarray(streamed_windows, dtype=float)

        # Total windows in 200 samples with W=40, S=20 is 9:
        # [0:40] (rest), [20:60] (half rest/half g2), [40:80], [60:100], [80:120], [100:140], [120:160], [140:180], [160:200]
        # process_raw_dataframe removes class 0 (samples 0..39) before windowing [40:200] -> 7 windows:
        # [40:80], [60:100], [80:120], [100:140], [120:160], [140:180], [160:200]
        self.assertEqual(len(streamed_matrix), 9)
        self.assertEqual(len(batch_feature_matrix), 7)
        np.testing.assert_allclose(streamed_matrix[2:], batch_feature_matrix, atol=1e-13, rtol=1e-13)

        # Also verify chunked StreamingEMGProcessor matches sample-by-sample identically
        chunk_processor = dsp_utils.StreamingEMGProcessor()
        chunk_windows = (
            chunk_processor.process_chunk(raw[:73])
            + chunk_processor.process_chunk(raw[73:141])
            + chunk_processor.process_chunk(raw[141:])
        )
        np.testing.assert_allclose(
            np.asarray(chunk_windows, dtype=float), streamed_matrix, atol=1e-14, rtol=1e-14
        )

    def test_predict_live_matches_training_predictions(self):
        rng = np.random.default_rng(42)
        t_train = np.arange(240) / float(dsp_utils.SAMPLE_RATE_HZ)

        def _make_gesture_block(gesture_id, n_samples):
            t = np.arange(n_samples) / float(dsp_utils.SAMPLE_RATE_HZ)
            amp = 0.002 * gesture_id
            freq = 30.0 + gesture_id * 5.0
            data = amp * np.sin(2.0 * np.pi * freq * t[:, None] + np.arange(8) * 0.2)
            data += rng.normal(0.0, 1e-4, size=(n_samples, 8))
            return data

        # Build two recordings for training (gesture 1 and gesture 3)
        emg_train = np.vstack([
            _make_gesture_block(1, len(t_train)),
            _make_gesture_block(3, len(t_train)),
        ])
        df_train_raw = pd.DataFrame(emg_train, columns=dsp_utils.EMG_CHANNELS)
        df_train_raw['class'] = [1] * len(t_train) + [3] * len(t_train)
        df_train_raw['recording'] = [1] * len(t_train) + [2] * len(t_train)

        df_train_feat = dsp_utils.process_raw_dataframe(df_train_raw, group_col='recording')
        X_train = df_train_feat[dsp_utils.FEATURE_COLUMN_NAMES]
        y_train = df_train_feat['gesture']
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)

        # Build continuous live stream: 120 samples of gesture 1 then 120 samples of gesture 3
        emg_live = np.vstack([_make_gesture_block(1, 120), _make_gesture_block(3, 120)])
        df_live_raw = pd.DataFrame(emg_live, columns=dsp_utils.EMG_CHANNELS)
        df_live_raw['class'] = [1] * 120 + [3] * 120
        df_live_feat = dsp_utils.process_raw_dataframe(df_live_raw)
        expected_preds = model.predict(df_live_feat[dsp_utils.FEATURE_COLUMN_NAMES]).tolist()

        serial_lines = [
            (','.join(f'{v:.8f}' for v in row) + '\n').encode('utf-8')
            for row in emg_live
        ]
        # Insert a malformed line and empty line to verify robustness
        serial_lines.insert(10, b'bad,data\n')
        serial_lines.insert(25, b'\n')

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, 'model.pkl')
            joblib.dump(model, model_path)

            live_preds = predict_live.run_live_prediction(
                model_filename=model_path,
                serial_factory=lambda *args, **kwargs: _FakeSerial(serial_lines),
                max_predictions=len(expected_preds),
                connect_delay_sec=0.0,
            )

        self.assertEqual(live_preds, expected_preds)
        self.assertEqual(live_preds[0], 1)
        self.assertEqual(live_preds[-1], 3)

    def test_predict_from_file_uses_consistent_causal_streaming(self):
        rng = np.random.default_rng(55)
        rows = []
        for subj in (1, 2):
            t = 0.0
            for g in (1, 4):
                for _ in range(40):
                    ch = rng.normal(0.0, 1e-4, size=8) + 0.2 * subj
                    rows.append([t, *ch, 0, subj])
                    t += 5.0
                for k in range(100):
                    phase = 2.0 * np.pi * (30.0 + g * 5.0) * (k / dsp_utils.SAMPLE_RATE_HZ)
                    ch = (0.005 * g) * np.sin(phase) + 0.2 * subj + rng.normal(0.0, 1e-4, size=8)
                    rows.append([t, *ch, g, subj])
                    t += 5.0

        df_raw = pd.DataFrame(rows, columns=['time'] + dsp_utils.EMG_CHANNELS + ['class', 'label'])
        df_features = dsp_utils.process_raw_dataframe(df_raw, group_col='label')

        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(df_features[dsp_utils.FEATURE_COLUMN_NAMES], df_features['gesture'])

        # Verify extract_streamed_window_features matches process_raw_dataframe on recording 0
        recordings = predict_from_file.build_simulation_recordings(df_raw)
        self.assertEqual(len(recordings), 2)
        emg0, labels0, valid_starts0 = recordings[0]
        # First valid window in recording 0 starts at index 40 (right after 40 rest samples)
        self.assertEqual(valid_starts0[0], 40)
        streamed_first_feats = predict_from_file.extract_streamed_window_features(emg0, 40)
        batch_first_feats = df_features[dsp_utils.FEATURE_COLUMN_NAMES].iloc[0].to_numpy()
        np.testing.assert_allclose(streamed_first_feats, batch_first_feats, atol=1e-13, rtol=1e-13)

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = os.path.join(tmpdir, 'raw.csv')
            model_path = os.path.join(tmpdir, 'model.pkl')
            df_raw.to_csv(raw_path, index=False)
            joblib.dump(model, model_path)

            import random
            results = predict_from_file.run_file_simulation(
                model_filename=model_path,
                raw_data_filepath=raw_path,
                max_predictions=5,
                sleep_seconds=0.0,
                rng=random.Random(123),
            )

        self.assertEqual(len(results), 5)
        for actual, pred in results:
            self.assertIn(actual, (1, 4))
            self.assertEqual(pred, actual)

    def test_no_filtfilt_used_in_dsp_module(self):
        dsp_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'dsp_utils.py')
        with open(dsp_path, 'r', encoding='utf-8') as f:
            src = f.read()
        self.assertNotIn('filtfilt', src)
        self.assertIn('sosfilt', src)


if __name__ == '__main__':
    unittest.main()
