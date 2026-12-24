from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import mne

st.set_page_config(
    page_title="ds003626 Derivatives Viewer",
    page_icon="🧠",
    layout="wide",
)

DERIVATIVES_DIR = Path(__file__).parent / "data" / "ds003626" / "derivatives"


@st.cache_resource(show_spinner="Loading epochs...")
def load_epochs(fif_path: str) -> mne.Epochs:
    return mne.read_epochs(fif_path, preload=True, verbose=False)


@st.cache_data(show_spinner="Loading events...")
def load_events_dat(dat_path: str):
    path = Path(dat_path)
    try:
        arr = np.loadtxt(path)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        cols = ["Sample", "Previous", "Event ID"] if arr.shape[1] == 3 else [f"Col {i}" for i in range(arr.shape[1])]
        return pd.DataFrame(arr, columns=cols), None
    except Exception:
        try:
            events = mne.read_events(path)
            return pd.DataFrame(events, columns=["Sample", "Previous", "Event ID"]), None
        except Exception as e:
            return None, str(e)


@st.cache_data(show_spinner="Loading report.pkl...")
def load_report_pkl(pkl_path: str):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def discover_sessions(base_dir: Path):
    if not base_dir.exists():
        return {}
    tree = {}
    for sub_dir in sorted(base_dir.glob("sub-*")):
        if sub_dir.is_dir():
            sessions = [s.name for s in sorted(sub_dir.glob("ses-*")) if s.is_dir()]
            if sessions:
                tree[sub_dir.name] = sessions
    return tree


st.title("🧠 ds003626 Derivatives Viewer")
st.caption(f"Data directory: `{DERIVATIVES_DIR}`")

tree = discover_sessions(DERIVATIVES_DIR)
if not tree:
    st.error(f"No `sub-*/ses-*` directories found in `{DERIVATIVES_DIR}`.")
    st.stop()

with st.sidebar:
    st.header("Dataset Selection")
    subject = st.selectbox("Subject", list(tree.keys()))
    session = st.selectbox("Session", tree[subject])
    ses_dir = DERIVATIVES_DIR / subject / session

    fif_files = sorted(ses_dir.glob("*-epo.fif"))
    dat_files = sorted(ses_dir.glob("*_events.dat"))
    pkl_files = sorted(ses_dir.glob("*_report.pkl"))

    st.divider()
    st.markdown("**Files in session:**")
    for p in sorted(ses_dir.iterdir()):
        size_mb = p.stat().st_size / (1024 * 1024)
        st.text(f"• {p.name} ({size_mb:.2f} MB)")

tab_epochs, tab_events, tab_report = st.tabs(["📈 Epochs (.fif)", "🏷️ Events (.dat)", "📋 Report (.pkl)"])

with tab_epochs:
    if not fif_files:
        st.info("No `*-epo.fif` files found in this session.")
    else:
        selected_fif = st.selectbox(
            "Select Epochs File",
            fif_files,
            format_func=lambda p: p.name,
        )
        epochs = load_epochs(str(selected_fif))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Epochs", len(epochs))
        c2.metric("Channels", len(epochs.ch_names))
        c3.metric("Sampling Rate", f"{epochs.info['sfreq']:.1f} Hz")
        c4.metric("Time Window", f"{epochs.tmin:.2f}s to {epochs.tmax:.2f}s")

        with st.expander("Event IDs & Counts", expanded=False):
            if epochs.event_id:
                counts = {
                    name: int(np.sum(epochs.events[:, 2] == code))
                    for name, code in epochs.event_id.items()
                }
                ev_df = pd.DataFrame(
                    [{"Event": k, "Code": epochs.event_id[k], "Count": v} for k, v in counts.items()]
                )
                st.dataframe(ev_df, use_container_width=True, hide_index=True)
            else:
                st.write("No event_id mapping found.")

        view_mode = st.radio(
            "Visualization Mode",
            ["Single Epoch Waveform", "Average Evoked (ERP)", "Power Spectral Density (PSD)"],
            horizontal=True,
        )

        default_chs = epochs.ch_names[: min(4, len(epochs.ch_names))]
        selected_chs = st.multiselect("Channels", epochs.ch_names, default=default_chs)

        if not selected_chs:
            st.warning("Select at least one channel.")
        else:
            ch_indices = [epochs.ch_names.index(ch) for ch in selected_chs]

            if view_mode == "Single Epoch Waveform":
                if len(epochs) == 0:
                    st.warning("No epochs available in this file.")
                    st.stop()
                ep_idx = 0 if len(epochs) == 1 else st.slider("Epoch Index", 0, len(epochs) - 1, 0)
                data = epochs.get_data(picks=ch_indices)[ep_idx]
                times = epochs.times

                fig = go.Figure()
                for i, ch in enumerate(selected_chs):
                    fig.add_trace(go.Scatter(x=times, y=data[i], mode="lines", name=ch))
                fig.update_layout(
                    title=f"{selected_fif.name} — Epoch {ep_idx}",
                    xaxis_title="Time (s)",
                    yaxis_title="Amplitude",
                    height=450,
                )
                st.plotly_chart(fig, use_container_width=True)

            elif view_mode == "Average Evoked (ERP)":
                event_options = ["All"] + list(epochs.event_id.keys())
                ev_choice = st.selectbox("Event Condition", event_options)
                sub_epochs = epochs if ev_choice == "All" else epochs[ev_choice]
                evoked = sub_epochs.average(picks=ch_indices)

                fig = go.Figure()
                for i, ch in enumerate(selected_chs):
                    fig.add_trace(go.Scatter(x=evoked.times, y=evoked.data[i], mode="lines", name=ch))
                fig.update_layout(
                    title=f"Average Evoked ({ev_choice}, n={len(sub_epochs)})",
                    xaxis_title="Time (s)",
                    yaxis_title="Amplitude",
                    height=450,
                )
                st.plotly_chart(fig, use_container_width=True)

            elif view_mode == "Power Spectral Density (PSD)":
                fmax = st.slider("Max Frequency (Hz)", 10.0, float(epochs.info["sfreq"] / 2), min(60.0, float(epochs.info["sfreq"] / 2)))
                psd = epochs.compute_psd(picks=ch_indices, fmin=0.5, fmax=fmax, verbose=False)
                psds, freqs = psd.get_data(return_freqs=True)
                mean_psd = psds.mean(axis=0)

                fig = go.Figure()
                for i, ch in enumerate(selected_chs):
                    fig.add_trace(
                        go.Scatter(
                            x=freqs,
                            y=10 * np.log10(np.maximum(mean_psd[i], 1e-30)),
                            mode="lines",
                            name=ch,
                        )
                    )
                fig.update_layout(
                    title=f"Mean PSD — {selected_fif.name}",
                    xaxis_title="Frequency (Hz)",
                    yaxis_title="Power (dB)",
                    height=450,
                )
                st.plotly_chart(fig, use_container_width=True)

with tab_events:
    if not dat_files:
        st.info("No `*_events.dat` files found in this session.")
    else:
        selected_dat = st.selectbox("Select Events File", dat_files, format_func=lambda p: p.name)
        df, err = load_events_dat(str(selected_dat))
        if err:
            st.error(f"Could not parse `{selected_dat.name}`: {err}")
        elif df is not None:
            st.write(f"Total rows: **{len(df)}**")
            st.dataframe(df.head(500), use_container_width=True)
            if "Event ID" in df.columns:
                counts = df["Event ID"].value_counts().sort_index()
                st.bar_chart(counts)

with tab_report:
    if not pkl_files:
        st.info("No `*_report.pkl` files found in this session.")
    else:
        selected_pkl = st.selectbox("Select Report File", pkl_files, format_func=lambda p: p.name)
        try:
            obj = load_report_pkl(str(selected_pkl))
            st.write(f"Loaded object type: `{type(obj).__name__}`")
            if isinstance(obj, dict):
                for k, v in obj.items():
                    with st.expander(f"Key: {k} ({type(v).__name__})", expanded=False):
                        st.write(v)
            else:
                st.write(obj)
        except Exception as e:
            st.error(f"Failed to load `{selected_pkl.name}`: {e}")
