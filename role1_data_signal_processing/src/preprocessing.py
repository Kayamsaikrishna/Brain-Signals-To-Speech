"""Light, leak-free cleaning on top of the authors' preprocessing.
Fixed filters and per-trial rules are safe. Anything fitted on data (scalers) uses TRAINING trials only."""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from . import config
from .data_loader import SubjectData


def crop_window(sd, tmin, tmax):
    keep = (sd.times >= tmin) & (sd.times <= tmax)
    if keep.sum() < 2:
        raise ValueError(f"Window {tmin}-{tmax}s is outside the epoch ({sd.times[0]:.2f}-{sd.times[-1]:.2f}s)")
    return SubjectData(sd.subject, sd.X[:, :, keep], sd.y, sd.session, sd.sfreq, sd.times[keep],
                       sd.ch_names, sd.condition)


def extra_bandpass(sd, low, high, order=4):
    sos = butter(order, [low, high], btype="band", fs=sd.sfreq, output="sos")
    X = sosfiltfilt(sos, sd.X, axis=-1).astype(sd.X.dtype)
    return SubjectData(sd.subject, X, sd.y, sd.session, sd.sfreq, sd.times, sd.ch_names, sd.condition)


def drop_bad_trials(sd, max_abs_uv):
    peak_uv = np.abs(sd.X).max(axis=(1, 2)) * 1e6
    keep = peak_uv <= max_abs_uv
    return sd.subset(np.where(keep)[0]), int((~keep).sum())


def apply_cleaning(sd, crop=None, bandpass=None, max_abs_uv=None):
    """Apply the cleaning choices in config.py (or the ones you pass). Returns (data, report)."""
    crop = config.CROP if crop is None else crop
    bandpass = config.EXTRA_BANDPASS if bandpass is None else bandpass
    max_abs_uv = config.MAX_ABS_UV if max_abs_uv is None else max_abs_uv
    report = {"subject": sd.subject, "trials_in": sd.n_trials, "crop": crop, "bandpass": bandpass,
              "max_abs_uv": max_abs_uv, "dropped": 0}
    if bandpass:
        sd = extra_bandpass(sd, *bandpass)
    if crop:
        sd = crop_window(sd, *crop)
    if max_abs_uv:
        sd, report["dropped"] = drop_bad_trials(sd, max_abs_uv)
    report["trials_out"] = sd.n_trials
    return sd, report


def fit_scaler(X_train):
    """Per-channel mean and std from TRAINING trials only."""
    return X_train.mean(axis=(0, 2), keepdims=True), X_train.std(axis=(0, 2), keepdims=True) + 1e-12


def apply_scaler(X, scaler):
    return (X - scaler[0]) / scaler[1]
