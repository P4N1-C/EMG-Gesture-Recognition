import os
import sys
import tempfile
import types
import unittest
import numpy as np
import pandas as pd

import dsp_utils


def _make_subject_dataframe(
    n_subjects=12,
    samples_per_gesture=100,
    subjects_with_class7=(2, 5, 8, 11),
    seed=0,
    include_subject_col=True,
    subject_col_name='label',
):
    rng = np.random.default_rng(seed)
    rows = []
    for subj in range(1, n_subjects + 1):
        t = 0.0
        gestures = [1, 2, 3, 4, 5, 6]
        if subj in subjects_with_class7:
            gestures.append(7)
        for g in gestures:
            # 30 rest samples (class 0) before each gesture
            for _ in range(30):
                ch = rng.normal(0.0, 1e-4, size=8)
                row = [t, *ch, 0]
                if include_subject_col:
                    row.append(subj)
                rows.append(row)
                t += 5.0

            # Gesture samples with distinct amplitude signature per gesture and subject offset
            amp = 1e-3 * g + 1e-4 * subj
            for k in range(samples_per_gesture):
                phase = 2.0 * np.pi * (30.0 + g * 5.0) * (k / dsp_utils.SAMPLE_RATE_HZ)
                ch = amp * np.sin(phase + np.arange(8) * 0.3) + rng.normal(0.0, 1e-5, size=8)
                row = [t, *ch, g]
                if include_subject_col:
                    row.append(subj)
                rows.append(row)
                t += 5.0

    cols = ['time'] + dsp_utils.EMG_CHANNELS + ['class']
    if include_subject_col:
        cols.append(subject_col_name)
    return pd.DataFrame(rows, columns=cols)


class TestPreWindowSplitting(unittest.TestCase):
    def test_subject_wise_split_disjoint_and_stratified(self):
        df_raw = _make_subject_dataframe(n_subjects=12, subjects_with_class7=(2, 5, 8, 11))
        df_train_raw, df_test_raw, info = dsp_utils.split_raw_data(df_raw, test_size=0.3, random_state=42)

        self.assertEqual(info['mode'], 'subject')
        self.assertEqual(info['group_col'], 'label')

        train_subjects = set(df_train_raw['label'].unique())
        test_subjects = set(df_test_raw['label'].unique())
        self.assertTrue(train_subjects)
        self.assertTrue(test_subjects)
        self.assertEqual(train_subjects & test_subjects, set())
        self.assertEqual(train_subjects | test_subjects, set(range(1, 13)))

        # Rare class 7 should appear in both train and test
        self.assertIn(7, set(df_train_raw['class'].unique()))
        self.assertIn(7, set(df_test_raw['class'].unique()))

    def test_36_subjects_sparse_class7_split(self):
        df_raw = _make_subject_dataframe(
            n_subjects=36,
            samples_per_gesture=60,
            subjects_with_class7=(11, 14, 19, 23, 28, 33),
        )
        df_train_raw, df_test_raw, info = dsp_utils.split_raw_data(df_raw, test_size=0.3, random_state=42)
        self.assertEqual(info['mode'], 'subject')
        self.assertEqual(set(info['train_groups']) & set(info['test_groups']), set())
        self.assertIn(7, set(df_train_raw['class'].unique()))
        self.assertIn(7, set(df_test_raw['class'].unique()))

    def test_process_raw_data_file_compat(self):
        df_raw = _make_subject_dataframe(n_subjects=2, samples_per_gesture=60, subjects_with_class7=(2,))
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, 'sample.csv')
            df_raw.to_csv(csv_path, index=False)
            df_features = dsp_utils.process_raw_data_file(csv_path)
            self.assertIsNotNone(df_features)
            self.assertEqual(len(df_features.columns), 49)
            self.assertGreater(len(df_features), 0)

    def test_zero_leakage_across_splits_during_dsp(self):
        df_raw = _make_subject_dataframe(n_subjects=10, subjects_with_class7=(1, 4, 7, 10))
        df_train_raw, df_test_raw, info = dsp_utils.split_raw_data(df_raw, test_size=0.3, random_state=42)

        df_train_a = dsp_utils.process_raw_dataframe(df_train_raw, group_col=info['group_col'])

        # Corrupt every test subject's channels massively and re-split/process
        df_raw_perturbed = df_raw.copy()
        test_mask = df_raw_perturbed['label'].isin(info['test_groups'])
        df_raw_perturbed.loc[test_mask, dsp_utils.EMG_CHANNELS] += 999.0

        df_train_raw_b, _, _ = dsp_utils.split_raw_data(df_raw_perturbed, test_size=0.3, random_state=42)
        df_train_b = dsp_utils.process_raw_dataframe(df_train_raw_b, group_col=info['group_col'])

        pd.testing.assert_frame_equal(df_train_a, df_train_b)

    def test_windows_never_cross_rest_gaps_or_subject_boundaries(self):
        # Construct 2 subjects, each with two 40-sample gesture blocks separated by class 0
        # Exact 40-sample blocks also verify the 1-window view_as_windows edge case.
        rows = []
        for subj in (1, 2):
            for idx in range(40):
                rows.append([float(idx), *([0.01 * subj] * 8), 1, subj])
            for idx in range(40, 60):
                rows.append([float(idx), *([0.0] * 8), 0, subj])
            for idx in range(60, 100):
                rows.append([float(idx), *([0.02 * subj] * 8), 2, subj])

        df_raw = pd.DataFrame(rows, columns=['time'] + dsp_utils.EMG_CHANNELS + ['class', 'label'])
        df_features = dsp_utils.process_raw_dataframe(df_raw, group_col='label')

        # Exactly 4 windows total: 2 per subject (1 for class 1, 1 for class 2)
        self.assertEqual(len(df_features), 4)
        self.assertEqual(df_features['gesture'].tolist(), [1, 2, 1, 2])

    def test_recording_wise_split_via_time_resets(self):
        # No subject column, but time resets across 4 recordings
        df_raw = _make_subject_dataframe(
            n_subjects=4,
            subjects_with_class7=(2, 4),
            include_subject_col=False,
        )
        df_train_raw, df_test_raw, info = dsp_utils.split_raw_data(df_raw, test_size=0.25, random_state=42)

        self.assertEqual(info['mode'], 'recording')
        self.assertIsNone(info['group_col'])
        self.assertTrue(set(info['train_groups']).isdisjoint(set(info['test_groups'])))
        self.assertTrue(set(df_train_raw.index).isdisjoint(set(df_test_raw.index)))

        df_train = dsp_utils.process_raw_dataframe(df_train_raw)
        df_test = dsp_utils.process_raw_dataframe(df_test_raw)
        self.assertGreater(len(df_train), 0)
        self.assertGreater(len(df_test), 0)

    def test_single_recording_fallback_splits_before_windowing(self):
        # Single continuous recording without subject or recording IDs
        rng = np.random.default_rng(7)
        rows = []
        t = 0.0
        for g in (1, 2):
            for k in range(120):
                ch = (g * 1e-3) * np.sin(2 * np.pi * 40 * k / 200.0) + rng.normal(0, 1e-5, size=8)
                rows.append([t, *ch, g])
                t += 5.0
        df_raw = pd.DataFrame(rows, columns=['time'] + dsp_utils.EMG_CHANNELS + ['class'])

        df_train_raw, df_test_raw, info = dsp_utils.split_raw_data(df_raw, test_size=0.3, random_state=42)
        self.assertEqual(info['mode'], 'segment')
        self.assertTrue(set(df_train_raw.index).isdisjoint(set(df_test_raw.index)))

        df_train = dsp_utils.process_raw_dataframe(df_train_raw)
        df_test = dsp_utils.process_raw_dataframe(df_test_raw)
        self.assertGreater(len(df_train), 0)
        self.assertGreater(len(df_test), 0)

    def test_train_model_end_to_end(self):
        # Provide lightweight shims only if optional plotting/resampling packages aren't installed in test env
        injected = []
        if 'imblearn.over_sampling' not in sys.modules:
            try:
                import imblearn.over_sampling  # noqa: F401
            except ImportError:
                imblearn_mod = types.ModuleType('imblearn')
                over_mod = types.ModuleType('imblearn.over_sampling')

                class _IdentitySMOTE:
                    def __init__(self, **kwargs):
                        pass

                    def fit_resample(self, X, y):
                        return X, y

                over_mod.SMOTE = _IdentitySMOTE
                imblearn_mod.over_sampling = over_mod
                sys.modules['imblearn'] = imblearn_mod
                sys.modules['imblearn.over_sampling'] = over_mod
                injected.extend(['imblearn', 'imblearn.over_sampling'])

        if 'seaborn' not in sys.modules:
            try:
                import seaborn  # noqa: F401
            except ImportError:
                sns_mod = types.ModuleType('seaborn')
                sns_mod.heatmap = lambda *args, **kwargs: None
                sns_mod.barplot = lambda *args, **kwargs: None
                sys.modules['seaborn'] = sns_mod
                injected.append('seaborn')

        try:
            import train_model

            df_raw = _make_subject_dataframe(n_subjects=8, subjects_with_class7=(2, 6))
            with tempfile.TemporaryDirectory() as tmpdir:
                old_cwd = os.getcwd()
                os.chdir(tmpdir)
                try:
                    raw_path = os.path.join(tmpdir, 'raw.csv')
                    proc_path = os.path.join(tmpdir, 'features.csv')
                    model_path = os.path.join(tmpdir, 'model.pkl')
                    df_raw.to_csv(raw_path, index=False)

                    train_model.run_training_and_analysis(raw_path, proc_path, model_path)

                    self.assertTrue(os.path.exists(proc_path))
                    self.assertTrue(os.path.exists(model_path))
                    df_proc = pd.read_csv(proc_path)
                    self.assertEqual(len(df_proc.columns), 49)
                    self.assertIn('gesture', df_proc.columns)
                finally:
                    os.chdir(old_cwd)
        finally:
            for name in injected:
                sys.modules.pop(name, None)


if __name__ == '__main__':
    unittest.main()
