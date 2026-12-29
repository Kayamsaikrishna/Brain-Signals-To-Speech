"""Frozen train/test splits. Saved to JSON so every role uses exactly the same ones."""
import json
import numpy as np
from . import config


def per_subject_splits(sd, test_fraction=None, sizes=None, seed=None):
    """For one person: a fixed test set, a practice pool, and NESTED practice subsets (balanced per class),
    plus leave-one-session-out folds."""
    test_fraction = config.TEST_FRACTION if test_fraction is None else test_fraction
    sizes = sizes or config.PRACTICE_SIZES
    seed = config.SEED if seed is None else seed
    rng = np.random.default_rng(seed + sd.subject)
    test, pools = [], []
    for c in range(len(config.CLASS_NAMES)):
        idx = np.where(sd.y == c)[0]
        rng.shuffle(idx)
        k = int(round(len(idx) * test_fraction))
        test += list(idx[:k]); pools.append(idx[k:])
    fit = [n for n in sizes if n <= min(len(p) for p in pools)]
    practice = {str(n): sorted(int(i) for p in pools for i in p[:n]) for n in fit}
    loso = [{"test_session": int(s), "train": np.where(sd.session != s)[0].tolist(),
             "test": np.where(sd.session == s)[0].tolist()} for s in np.unique(sd.session)]
    return {"subject": sd.subject, "n_trials": sd.n_trials, "test": sorted(int(i) for i in test),
            "pool": sorted(int(i) for p in pools for i in p), "practice": practice,
            "leave_one_session_out": loso}


def leave_one_person_out(subjects):
    return {str(s): [t for t in subjects if t != s] for s in subjects}


def build_all_splits(data):
    subjects = sorted(data)
    return {"seed": config.SEED, "test_fraction": config.TEST_FRACTION,
            "practice_sizes_per_class": config.PRACTICE_SIZES,
            "per_subject": {str(s): per_subject_splits(data[s]) for s in subjects},
            "leave_one_person_out": leave_one_person_out(subjects)}


def check_splits(data, splits):
    """Raises AssertionError if anything is leaky. Returns a list of what was checked."""
    notes = []
    for s, sp in splits["per_subject"].items():
        sd = data[int(s)]
        test, pool = set(sp["test"]), set(sp["pool"])
        assert not test & pool, f"sub-{s}: test and practice pool overlap"
        assert test | pool == set(range(sd.n_trials)), f"sub-{s}: trials missing from split"
        prev = set()
        for n in sorted(sp["practice"], key=int):
            cur = set(sp["practice"][n])
            assert cur <= pool, f"sub-{s}: practice size {n} uses test trials"
            assert prev <= cur, f"sub-{s}: practice sets are not nested at size {n}"
            counts = np.bincount(sd.y[sorted(cur)], minlength=4)
            assert len(set(counts)) == 1, f"sub-{s}: practice size {n} not balanced {counts}"
            prev = cur
        for f in sp["leave_one_session_out"]:
            assert not set(f["train"]) & set(f["test"]), f"sub-{s}: session fold overlaps"
        notes.append(f"sub-{s}: test/pool disjoint, practice nested and balanced, session folds clean")
    for s, train in splits["leave_one_person_out"].items():
        assert int(s) not in train, f"sub-{s} appears in its own training set"
    notes.append("leave-one-person-out: test person never in training")
    return notes


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def load_json(path):
    return json.loads(path.read_text())
