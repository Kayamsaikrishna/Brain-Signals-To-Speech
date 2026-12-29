"""Make a SMALL fake dataset in the same folder layout as ds003626, to test the code without real data.
Usage:  python scripts/make_fake_dataset.py fake_ds003626
Then:   set DS003626_ROOT=fake_ds003626   (Windows)   and run the notebooks."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def make_fake_dataset(root, n_subjects=3, n_sessions=3, trials_per_condition=12, n_channels=16,
                      sfreq=128, tmin=-0.5, tmax=3.5, seed=0):
    import mne
    rng = np.random.default_rng(seed)
    n_times = int((tmax - tmin) * sfreq) + 1
    for sub in range(1, n_subjects + 1):
        for ses in range(1, n_sessions + 1):
            d = Path(root) / "derivatives" / f"sub-{sub:02d}" / f"ses-{ses:02d}"
            d.mkdir(parents=True, exist_ok=True)
            cond = np.repeat([0, 1, 2], trials_per_condition)
            cls = np.tile([0, 1, 2, 3], trials_per_condition // 4 * 3)
            n = len(cls)
            X = rng.standard_normal((n, n_channels, n_times)) * 5e-6
            for i in range(n):                      # pronounced speech: class-dependent power (decodable)
                if cond[i] == 0:
                    X[i, : 4 + cls[i]] *= 3.0
            info = mne.create_info([f"A{i + 1}" for i in range(n_channels)], sfreq, "eeg")
            ev = np.c_[np.arange(n) * 1000, np.zeros(n, int), cls + 31]
            ep = mne.EpochsArray(X, info, events=ev, tmin=tmin, verbose="ERROR")
            stem = f"sub-{sub:02d}_ses-{ses:02d}"
            ep.save(d / f"{stem}_eeg-epo.fif", overwrite=True, verbose="ERROR")
            pd.DataFrame({"Time": ev[:, 0], "Code": cls, "condition": cond, "Block": ses}).to_csv(d / f"{stem}_events.dat")
    return Path(root)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "fake_ds003626"
    print("Fake dataset written to", make_fake_dataset(target))
