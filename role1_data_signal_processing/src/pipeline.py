"""Load + clean in one call, using the choices in config.py."""
from . import config
from .data_loader import load_subject
from .preprocessing import apply_cleaning


def prepare_subject(subject, condition=None, verbose=True):
    sd = load_subject(subject, condition=condition, verbose=verbose)
    return apply_cleaning(sd)


def prepare_all(subjects, condition=None, verbose=True):
    data, reports = {}, []
    for s in subjects:
        data[s], rep = prepare_subject(s, condition, verbose)
        reports.append(rep)
        if verbose:
            print(f"sub-{s:02d}: {rep['trials_in']} -> {rep['trials_out']} trials")
    return data, reports
