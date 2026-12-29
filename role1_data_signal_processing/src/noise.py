"""Controlled noise for the robustness test."""
import numpy as np


def add_noise(X, snr_db, seed=0):
    """Add white Gaussian noise so each trial and channel reaches the given SNR (dB). Same seed = same noise."""
    rng = np.random.default_rng(seed)
    power = (X.astype(np.float64) ** 2).mean(axis=-1, keepdims=True)
    noise = rng.standard_normal(X.shape) * np.sqrt(power / (10 ** (snr_db / 10)))
    return (X + noise).astype(X.dtype)


def measured_snr_db(clean, noisy):
    n = noisy.astype(np.float64) - clean.astype(np.float64)
    return float(10 * np.log10((clean.astype(np.float64) ** 2).mean() / (n ** 2).mean()))
