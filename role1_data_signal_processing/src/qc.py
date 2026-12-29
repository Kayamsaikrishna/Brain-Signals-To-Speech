"""Quality checks and plots."""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import welch
from . import config


def summary_table(data):
    rows = []
    for s, sd in sorted(data.items()):
        counts = np.bincount(sd.y, minlength=4)
        rows.append({"subject": s, "sessions": len(np.unique(sd.session)), "trials": sd.n_trials,
                     **{n: int(c) for n, c in zip(config.CLASS_NAMES, counts)},
                     "min/max class": f"{counts.min()}/{counts.max()}", "channels": sd.X.shape[1],
                     "time points": sd.X.shape[2], "sfreq": sd.sfreq, "NaN values": int(np.isnan(sd.X).sum()),
                     "peak uV (median)": round(float(np.median(np.abs(sd.X).max(axis=(1, 2))) * 1e6), 1)})
    return pd.DataFrame(rows)


def plot_class_counts(data, path=None):
    df = summary_table(data).set_index("subject")[config.CLASS_NAMES]
    ax = df.plot(kind="bar", figsize=(9, 4)); ax.set_ylabel("trials"); ax.set_title("Trials per class per person")
    plt.tight_layout(); _save(path); return ax


def plot_amplitude_hist(sd, path=None):
    peaks = np.abs(sd.X).max(axis=(1, 2)) * 1e6
    plt.figure(figsize=(7, 3.5)); plt.hist(peaks, bins=40, color="#2F5D8A")
    plt.xlabel("peak amplitude per trial (microvolts)"); plt.ylabel("trials")
    plt.title(f"sub-{sd.subject:02d}: peak amplitude per trial"); plt.tight_layout(); _save(path)


def plot_time_profile(sd, path=None):
    """Mean absolute amplitude over time: helps choose the time window to keep."""
    prof = np.abs(sd.X).mean(axis=(0, 1)) * 1e6
    plt.figure(figsize=(8, 3.5)); plt.plot(sd.times, prof, color="#1B2A41")
    plt.xlabel("time (s)"); plt.ylabel("mean |amplitude| (uV)"); plt.title(f"sub-{sd.subject:02d}: activity over time")
    plt.tight_layout(); _save(path)


def plot_psd(sd_list, labels, path=None):
    plt.figure(figsize=(7, 3.8))
    for sd, lab in zip(sd_list, labels):
        f, p = welch(sd.X, fs=sd.sfreq, nperseg=min(256, sd.X.shape[-1]), axis=-1)
        plt.semilogy(f, p.mean(axis=(0, 1)), label=lab)
    plt.xlim(0, 60); plt.xlabel("frequency (Hz)"); plt.ylabel("power"); plt.legend(); plt.title("Average power spectrum")
    plt.tight_layout(); _save(path)


def plot_example_trial(sd, trial=0, n_channels=4, extra=None, path=None):
    plt.figure(figsize=(9, 4))
    for ch in range(n_channels):
        plt.plot(sd.times, sd.X[trial, ch] * 1e6 + ch * 60, color="#1B2A41", lw=.8)
        if extra is not None:
            plt.plot(sd.times, extra[trial, ch] * 1e6 + ch * 60, color="#B86E14", lw=.8)
    plt.xlabel("time (s)"); plt.yticks([]); plt.title("Example trial" + (" (dark = clean, orange = noisy)" if extra is not None else ""))
    plt.tight_layout(); _save(path)


def _save(path):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True); plt.savefig(path, dpi=150)
