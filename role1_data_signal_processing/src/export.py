"""Hand-off package for Roles 2, 3 and 4."""
import json
import numpy as np
import pandas as pd
from . import config, qc, splits as sp


def export_handoff(data, split_dict, out_dir=None, reports=None):
    out = out_dir or config.HANDOFF_DIR
    (out / "data").mkdir(parents=True, exist_ok=True)
    for s, sd in data.items():
        np.savez_compressed(out / "data" / f"sub-{s:02d}_inner.npz", X=sd.X, y=sd.y, session=sd.session,
                            times=sd.times, sfreq=sd.sfreq, ch_names=np.array(sd.ch_names))
    sp.save_json(split_dict, out / "splits" / "splits.json")
    sp.save_json({"snr_db_levels": config.NOISE_SNR_DB, "seed": config.SEED,
                  "how": "from src.noise import add_noise; add_noise(X_test, snr_db, seed)"}, out / "noise_config.json")
    summary = qc.summary_table(data); summary.to_csv(out / "data_summary.csv", index=False)
    cfg = {"condition": config.CONDITION_NAMES[config.CONDITION], "crop": config.CROP,
           "extra_bandpass": config.EXTRA_BANDPASS, "max_abs_uv": config.MAX_ABS_UV, "seed": config.SEED,
           "test_fraction": config.TEST_FRACTION, "practice_sizes_per_class": config.PRACTICE_SIZES,
           "noise_snr_db": config.NOISE_SNR_DB, "cleaning_reports": reports or []}
    sp.save_json(cfg, out / "settings_used.json")
    (out / "README_HANDOFF.md").write_text(_readme(summary, data), encoding="utf-8")
    return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())


def _readme(summary, data):
    any_sd = next(iter(data.values()))
    return f"""# Role 1 hand-off: Inner Speech EEG, ready to use

Dataset: Nieto et al. (2022), Inner Speech, OpenNeuro ds003626 (CC0). Task: 4 imagined words.
Classes: 0 Up, 1 Down, 2 Right, 3 Left. **Chance level: 25%.** Condition used: {config.CONDITION_NAMES[config.CONDITION]}.

## Files
- `data/sub-XX_inner.npz`: `X` (trials, channels, time) float32 in volts, `y` labels, `session` 1-3, `times`, `sfreq`, `ch_names`.
- `splits/splits.json`: frozen splits (do not regenerate). Contents: per person a fixed `test` set, a practice `pool`,
  nested balanced `practice` subsets (sizes are trials per class), `leave_one_session_out` folds; plus `leave_one_person_out`.
- `noise_config.json`: SNR levels {config.NOISE_SNR_DB} dB and the seed. Apply noise to TEST data only, with `src/noise.py`.
- `data_summary.csv`: trials per class per person. `settings_used.json`: every cleaning choice.

## Shape of the data
{any_sd.X.shape[1]} channels, {any_sd.X.shape[2]} time points at {any_sd.sfreq:g} Hz.

## Load example
```python
import numpy as np, json
d = np.load("data/sub-01_inner.npz"); X, y = d["X"], d["y"]
splits = json.load(open("splits/splits.json"))
test_idx = splits["per_subject"]["1"]["test"]
```

## Rules
1. Anything fitted on data (scalers, feature selection, models) uses TRAINING trials only.
2. Use the frozen splits as they are. Report same-person and new-person results side by side.
3. Always write the chance level (25%) next to any accuracy.

## Trials per class per person
{summary.to_markdown(index=False) if _has_tabulate() else summary.to_string(index=False)}
"""


def _has_tabulate():
    try:
        import tabulate  # noqa
        return True
    except ImportError:
        return False
