# Role 1 hand-off: Inner Speech EEG, ready to use

Dataset: Nieto et al. (2022), Inner Speech, OpenNeuro ds003626 (CC0). Task: 4 imagined words.
Classes: 0 Up, 1 Down, 2 Right, 3 Left. **Chance level: 25%.** Condition used: inner speech.

## Files
- `data/sub-XX_inner.npz`: `X` (trials, channels, time) float32 in volts, `y` labels, `session` 1-3, `times`, `sfreq`, `ch_names`.
- `splits/splits.json`: frozen splits (do not regenerate). Contents: per person a fixed `test` set, a practice `pool`,
  nested balanced `practice` subsets (sizes are trials per class), `leave_one_session_out` folds; plus `leave_one_person_out`.
- `noise_config.json`: SNR levels [20, 10, 5, 0] dB and the seed. Apply noise to TEST data only, with `src/noise.py`.
- `data_summary.csv`: trials per class per person. `settings_used.json`: every cleaning choice.

## Shape of the data
128 channels, 1153 time points at 256 Hz.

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
 subject  sessions  trials  Up  Down  Right  Left min/max class  channels  time points  sfreq  NaN values  peak uV (median)
       1         3     200  50    50     50    50         50/50       128         1153  256.0           0              74.2
