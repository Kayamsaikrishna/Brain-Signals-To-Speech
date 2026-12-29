"""Find and load the preprocessed Inner Speech epochs (derivatives folder)."""
import warnings
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from . import config


@dataclass
class SubjectData:
    subject: int
    X: np.ndarray          # (trials, channels, time) float32, in volts
    y: np.ndarray          # 0 Up, 1 Down, 2 Right, 3 Left
    session: np.ndarray    # 1, 2 or 3
    sfreq: float
    times: np.ndarray
    ch_names: list
    condition: int

    @property
    def n_trials(self):
        return len(self.y)

    def subset(self, idx):
        idx = np.asarray(idx)
        return SubjectData(self.subject, self.X[idx], self.y[idx], self.session[idx],
                           self.sfreq, self.times, self.ch_names, self.condition)


def discover_subjects(derivatives=None):
    d = Path(derivatives or config.DERIVATIVES)
    return sorted(int(p.name.split("-")[1]) for p in d.glob("sub-*") if p.is_dir())


def discover_sessions(subject, derivatives=None):
    d = Path(derivatives or config.DERIVATIVES) / f"sub-{subject:02d}"
    return sorted(int(p.name.split("-")[1]) for p in d.glob("ses-*") if p.is_dir())


def session_files(subject, session, derivatives=None):
    d = Path(derivatives or config.DERIVATIVES) / f"sub-{subject:02d}" / f"ses-{session:02d}"
    stem = f"sub-{subject:02d}_ses-{session:02d}"
    return {"eeg": d / f"{stem}_eeg-epo.fif", "events": d / f"{stem}_events.dat",
            "baseline": d / f"{stem}_baseline-epo.fif", "exg": d / f"{stem}_exg-epo.fif",
            "report": d / f"{stem}_report.pkl"}


def read_events(path):
    try:
        ev = pd.read_csv(path)
    except UnicodeDecodeError:
        import pickle
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, pd.DataFrame):
            ev = obj
        else:
            arr = np.asarray(obj)
            cols = ["sample", "class", "condition", "session"] if arr.ndim == 2 and arr.shape[1] == 4 else None
            ev = pd.DataFrame(arr, columns=cols)
    return ev.loc[:, ~ev.columns.astype(str).str.startswith("Unnamed")]


def _find_col(ev, start):
    return next((c for c in ev.columns if str(c).lower().startswith(start)), None)


def _labels_from_epochs(epochs):
    codes = epochs.events[:, 2].astype(int)
    y = codes - 31 if set(np.unique(codes)) <= {31, 32, 33, 34} else codes
    if not set(np.unique(y)) <= {0, 1, 2, 3}:
        raise ValueError(f"Unexpected event codes in epochs: {sorted(set(codes))}")
    return y


def _read_session(subject, session):
    import mne
    f = session_files(subject, session)
    epochs = mne.read_epochs(f["eeg"], preload=True, verbose="ERROR")
    ev = read_events(f["events"])
    cond_col = _find_col(ev, "cond")
    if cond_col is None:
        raise ValueError(f"No condition column in {f['events'].name}. Columns: {list(ev.columns)}")
    if len(ev) != len(epochs):
        raise ValueError(f"sub-{subject:02d} ses-{session:02d}: {len(ev)} rows in events.dat but "
                         f"{len(epochs)} epochs. Run notebook 01 and send the output to the team.")
    y = _labels_from_epochs(epochs)
    code_col = _find_col(ev, "code")
    if code_col is not None:
        agree = float((ev[code_col].to_numpy().astype(int) == y).mean())
        if agree < 1.0:
            warnings.warn(f"sub-{subject:02d} ses-{session:02d}: labels in events.dat match the epochs "
                          f"for only {agree:.1%} of trials. Check alignment.")
    return epochs, y, ev[cond_col].to_numpy().astype(int), ev


def inspect_session(subject, session):
    """Everything worth checking about one session, as a dict (used in notebook 01)."""
    epochs, y, cond, ev = _read_session(subject, session)
    table = pd.crosstab(pd.Series(cond, name="condition").map(config.CONDITION_NAMES),
                        pd.Series(y, name="class").map(dict(enumerate(config.CLASS_NAMES))))
    return {"n_epochs": len(epochs), "n_channels": len(epochs.ch_names), "n_times": len(epochs.times),
            "sfreq": epochs.info["sfreq"], "tmin": float(epochs.times[0]), "tmax": float(epochs.times[-1]),
            "event_columns": list(ev.columns), "event_head": ev.head(), "counts": table}


def load_subject(subject, condition=None, sessions=None, dtype=np.float32, verbose=True):
    """Load one person's trials for one condition (default: inner speech) from all sessions."""
    condition = config.CONDITION if condition is None else condition
    sessions = sessions or discover_sessions(subject)
    Xs, ys, ss, meta = [], [], [], None
    for ses in sessions:
        if not session_files(subject, ses)["eeg"].exists():
            if verbose:
                print(f"  [skip] sub-{subject:02d} ses-{ses:02d}: files not found")
            continue
        epochs, y, cond, _ = _read_session(subject, ses)
        keep = cond == condition
        Xs.append(epochs.get_data()[keep].astype(dtype)); ys.append(y[keep])
        ss.append(np.full(int(keep.sum()), ses))
        meta = meta or (epochs.info["sfreq"], epochs.times.copy(), list(epochs.ch_names))
    if not Xs:
        raise FileNotFoundError(f"No data found for sub-{subject:02d} in {config.DERIVATIVES}")
    return SubjectData(subject, np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss),
                       meta[0], meta[1], meta[2], condition)
