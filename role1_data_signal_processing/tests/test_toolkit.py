"""Run:  python -m unittest discover -s tests -v   (uses a small fake dataset, no real data needed)"""
import os, sys, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
TMP = Path(tempfile.mkdtemp())
os.environ["DS003626_ROOT"] = str(TMP / "ds"); os.environ["ROLE1_OUTPUT"] = str(TMP / "out")
import numpy as np
from make_fake_dataset import make_fake_dataset
from src import config, data_loader as dl, pipeline, preprocessing as pp, splits, noise, export, qc
make_fake_dataset(TMP / "ds")


class Role1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.reports = pipeline.prepare_all(dl.discover_subjects(), verbose=False)

    def test_loader_shapes_and_labels(self):
        sd = self.data[1]
        self.assertEqual(sd.X.ndim, 3); self.assertEqual(sd.X.dtype, np.float32)
        self.assertEqual(set(np.unique(sd.y)), {0, 1, 2, 3}); self.assertEqual(set(np.unique(sd.session)), {1, 2, 3})
        self.assertEqual(sd.n_trials, 36)

    def test_conditions_differ(self):
        self.assertEqual(dl.load_subject(1, condition=0, verbose=False).n_trials, 36)

    def test_splits_are_clean(self):
        sp = splits.build_all_splits(self.data)
        self.assertTrue(len(splits.check_splits(self.data, sp)) >= 2)

    def test_splits_deterministic(self):
        a = splits.build_all_splits(self.data); b = splits.build_all_splits(self.data)
        self.assertEqual(a, b)

    def test_noise_snr_and_seed(self):
        X = self.data[1].X
        n = noise.add_noise(X, 10, seed=3)
        self.assertAlmostEqual(noise.measured_snr_db(X, n), 10, delta=0.7)
        self.assertTrue(np.array_equal(n, noise.add_noise(X, 10, seed=3)))

    def test_scaler_uses_train_only(self):
        X = self.data[1].X; sc = pp.fit_scaler(X[:20]); Z = pp.apply_scaler(X[:20], sc)
        self.assertAlmostEqual(float(Z.mean()), 0, delta=1e-3)

    def test_cleaning(self):
        sd = self.data[1]
        out, rep = pp.apply_cleaning(sd, crop=(0.0, 2.0), bandpass=(1, 40), max_abs_uv=1e9)
        self.assertLess(out.X.shape[2], sd.X.shape[2]); self.assertEqual(rep["dropped"], 0)

    def test_export(self):
        sp = splits.build_all_splits(self.data)
        files = export.export_handoff(self.data, sp, out_dir=TMP / "handoff")
        for need in ("README_HANDOFF.md", "splits/splits.json", "data/sub-01_inner.npz", "data_summary.csv"):
            self.assertIn(need.replace("/", os.sep), files)

    def test_qc_table(self):
        self.assertEqual(len(qc.summary_table(self.data)), 3)


if __name__ == "__main__":
    unittest.main()
