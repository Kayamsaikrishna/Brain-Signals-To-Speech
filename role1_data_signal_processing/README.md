# Role 1: Data and Signal Processing Engineer (CalibCheck-Speech)

Turns the public **Inner Speech** EEG dataset (OpenNeuro ds003626, 10 people, 4 words: Up, Down, Right, Left) into clean,
leak-free trials, frozen splits and noisy test sets that Roles 2, 3 and 4 can use.

## 1. One-time setup (Windows)
1. Install Python 3.10, 3.11 or 3.12 (tick "Add Python to PATH").
2. Unzip this folder anywhere. Open the folder, then double-click **`setup_windows.bat`** (takes a few minutes).
   *Manual alternative:* open Command Prompt in this folder and run
   `python -m venv .venv` then `.venv\Scripts\activate` then `pip install -r requirements.txt`.
3. Your data path is already set in `src/config.py`:
   `D:\MTECH SRMR\Brain Signals to Speech\data\ds003626`. Change `DATA_ROOT` there if you move the data.
   The code reads the preprocessed files in `derivatives\sub-XX\ses-XX\` (`*_eeg-epo.fif` and `*_events.dat`).

## 2. Run
Double-click **`start_jupyter.bat`**, then open the notebooks in order:

| Notebook | What it does |
|----------|--------------|
| 01_check_files_and_inspect | Checks every file exists; looks inside one session |
| 02_load_all_and_quality_checks | Loads all people; counts per class; NaN and imbalance checks |
| 03_cleaning_and_windowing | Choose time window / filter / amplitude limit; leak-free scaling demo |
| 04_splits_and_practice_subsets | Frozen splits, nested practice subsets, leak checks |
| 05_noise_robustness | Controlled noise at set SNR levels, verified |
| 06_sanity_check_positive_control | Simple check that labels and loading are right |
| 07_handoff_package | Writes `outputs/handoff/` for the other roles |

No notebooks? Run everything in one go: `python scripts/run_pipeline.py`

## 3. Folder map
```
role1_data_signal_processing/
  README.md                 this file
  requirements.txt          packages
  setup_windows.bat         one-time setup
  start_jupyter.bat         opens JupyterLab
  src/
    config.py               ALL settings (paths, window, splits, noise levels)
    data_loader.py          find and load the .fif / .dat files
    preprocessing.py        crop, extra band-pass, drop bad trials, leak-free scaler
    pipeline.py             load + clean in one call
    splits.py               frozen splits and leak checks
    noise.py                add noise at a chosen SNR
    qc.py                   summary table and plots
    export.py               hand-off package writer
  notebooks/                01 to 07 (run in order)
  scripts/                  run_pipeline.py, make_fake_dataset.py
  tests/                    test_toolkit.py (runs on fake data)
  docs/                     PROGRESS_TRACKER.md, Role 1 infographic
  outputs/                  figures/ and handoff/ are created here
```

## 4. Rules that keep results honest
1. Anything learned from data (scalers, feature selection, models) uses **training trials only**.
2. Splits are frozen once the team agrees. Do not regenerate with different settings.
3. Always write the **chance level (25%)** next to any accuracy.
4. Report same-person and new-person results side by side.

## 5. Check the toolkit without real data
`python -m unittest discover -s tests -v` builds a small fake dataset and tests everything.

## 6. Troubleshooting
- **"Folder found: False"**: fix `DATA_ROOT` in `src/config.py` (keep the `r"..."` prefix; spaces in the path are fine).
- **"No module named mne"**: the environment is not active. Run `start_jupyter.bat`, not plain `jupyter`.
- **Error about events.dat rows not matching epochs**: copy the full message from notebook 01 and send it to the team.
- **Out of memory**: load fewer people at once (`SUBJECTS` in the notebook) or close other programs.
- **Files missing**: you need `derivatives\sub-XX\ses-XX\*_eeg-epo.fif` and `*_events.dat` for each person.

## 7. Source
Nieto N., Peterson V., Rufiner H., Kamienkowski J., Spies R. (2022). Inner Speech. OpenNeuro, doi:10.18112/openneuro.ds003626.v2.1.2 (CC0).
Paper: doi:10.1038/s41597-022-01147-2.
