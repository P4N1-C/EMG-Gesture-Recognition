import ast
import os
import py_compile
import unittest

import dsp_utils


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSUMER_SCRIPTS = (
    'train_model.py',
    'predict_from_file.py',
    'predict_live.py',
    'generate_visualization.py',
)


class TestAuthoritativeGestureLabels(unittest.TestCase):
    def test_authoritative_mapping_matches_dataset(self):
        expected = {
            1: "Hand at Rest",
            2: "Hand Clenched (Fist)",
            3: "Wrist Flexion",
            4: "Wrist Extension",
            5: "Radial Deviations",
            6: "Ulnar Deviations",
            7: "Extended Palm",
        }
        self.assertEqual(dsp_utils.UNMARKED_CLASS_ID, 0)
        self.assertEqual(dsp_utils.GESTURE_MAP, expected)
        self.assertEqual(dsp_utils.ALL_CLASS_LABELS[0], "Unmarked Data")
        for class_id, name in expected.items():
            self.assertEqual(dsp_utils.get_gesture_name(class_id), name)
        self.assertEqual(dsp_utils.get_gesture_name(99, "Unknown"), "Unknown")

    def test_no_duplicate_hardcoded_gesture_maps_in_scripts(self):
        for filename in CONSUMER_SCRIPTS:
            path = os.path.join(REPO_ROOT, filename)
            with open(path, 'r', encoding='utf-8') as f:
                source = f.read()
            tree = ast.parse(source, filename=filename)

            # Verify dsp_utils is imported and no script defines a literal dict for gesture_map
            imported_dsp = any(
                (isinstance(node, ast.Import) and any(alias.name == 'dsp_utils' for alias in node.names))
                or (isinstance(node, ast.ImportFrom) and node.module == 'dsp_utils')
                for node in ast.walk(tree)
            )
            self.assertTrue(imported_dsp, f"{filename} should import dsp_utils")

            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == 'gesture_map':
                            self.assertNotIsInstance(
                                node.value,
                                ast.Dict,
                                f"{filename} must reuse dsp_utils.GESTURE_MAP instead of hardcoding gesture_map",
                            )

    def test_all_python_files_compile(self):
        for filename in ('dsp_utils.py',) + CONSUMER_SCRIPTS:
            py_compile.compile(os.path.join(REPO_ROOT, filename), doraise=True)


if __name__ == '__main__':
    unittest.main()
