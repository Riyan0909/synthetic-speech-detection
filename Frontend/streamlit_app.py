"""Streamlit entry point for the speech detection studio."""

import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import streamlit as st

# Let Streamlit find the sibling Backend folder.
project_path = str(Path(__file__).resolve().parents[1])
if project_path not in sys.path:
    sys.path.insert(0, project_path)

from Backend.speech_inference import (
    MODEL_DIR,
    PROJECT_DIR,
    NoVoiceDetected,
    OtherSoundDetected,
    SpeechDetector,
    predict_recording,
    read_recording,
)
from audio_graph import build_waveform, record_audio, show_waveform
from studio_views import (
    load_evaluation,
    show_audio_details,
    show_benchmarks,
    show_evaluation_snapshot,
    show_hero,
    show_history,
    show_prediction_tiles,
)


SETTINGS_PATH = MODEL_DIR / "deployed.json"
STYLE_PATH = Path(__file__).with_name("studio.css")
DEMO_DIR = PROJECT_DIR / "Test Audio"
DEMO_CLIPS = {
    "Real · Male-sounding": "real_male.wav",
    "Real · Female-sounding": "real_female.wav",
    "Fake · Male-sounding": "ai_male.wav",
    "Fake · Female-sounding": "ai_female.wav",
}
HISTORY_LIMIT = 20


@st.cache_resource(max_entries=1)
def prepare_detector(settings_text):
    """Start loading the models while the user chooses or records audio."""
    loader = ThreadPoolExecutor(max_workers=1)
    detector = loader.submit(SpeechDetector, json.loads(settings_text))
    loader.shutdown(wait=False)
    return detector


def load_detector(settings_text):
    try:
        return prepare_detector(settings_text).result()
    except Exception:
        prepare_detector.clear(settings_text)
        raise


def read_input(source):
    if source == "Record":
        st.caption("Speak into your microphone. Stop recording to analyze the full clip.")
        recording = record_audio()
        if recording is not None:
            return "Microphone recording", recording
    elif source == "Upload":
        upload = st.file_uploader(
            "Upload a WAV or FLAC file",
            type=["wav", "flac"],
            key="audio_upload",
            label_visibility="collapsed",
        )
        if upload is not None:
            return upload.name, upload.getvalue()
    else:
        choices = [label for label, name in DEMO_CLIPS.items() if (DEMO_DIR / name).is_file()]
        if not choices:
            st.info("Demo clips are unavailable.")
            return None
        label = st.selectbox(
            "Choose a labeled demo clip",
            choices,
            index=None,
            key="demo_clip",
            placeholder="Select a demo clip",
        )
        if label is not None:
            path = DEMO_DIR / DEMO_CLIPS[label]
            return path.name, path.read_bytes()
    return None


def analyze_clip(name, source, clip, settings_text):
    identity = (source, name, sha256(clip).hexdigest(), settings_text)
    recent = st.session_state.recent_analyses
    previous = next(
        (entry for entry in recent if entry["identity"] == identity and "waveform" in entry),
        None,
    )
    if previous is not None:
        return previous

    audio, info = read_recording(clip)
    start = perf_counter()
    with st.spinner("Analyzing speech…", show_time=True):
        entry = {
            "identity": identity,
            "waveform": build_waveform(audio) if audio.size else None,
        }
        try:
            authenticity, voice_type = predict_recording(audio, lambda: load_detector(settings_text))
        except (NoVoiceDetected, OtherSoundDetected) as issue:
            entry["issue"] = issue
            return entry

    report = {
        "File": name,
        "Source": source,
        "Duration (s)": round(info.duration, 3),
        "Input sample rate (Hz)": info.samplerate,
        "Input channels": info.channels,
        "Authenticity": authenticity,
        "Voice type": voice_type,
        "Analysis time (s)": round(perf_counter() - start, 2),
        "Analyzed at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    entry["report"] = report
    st.session_state.recent_analyses = [entry, *recent[: HISTORY_LIMIT - 1]]
    return entry


st.set_page_config(
    page_title="Speech Studio · Synthetic Speech Detection",
    page_icon=":material/graphic_eq:",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.html(STYLE_PATH)
st.session_state.setdefault("recent_analyses", [])

with st.container(key="studio_shell", gap="medium"):
    with st.container(
        key="studio_header",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.html(
            """
            <div class="studio-brand">
              <span class="studio-brand-mark" aria-hidden="true">
                <i style="--size:7px"></i><i style="--size:13px"></i>
                <i style="--size:18px"></i><i style="--size:12px"></i>
                <i style="--size:6px"></i>
              </span>
              <span>Speech Studio</span>
            </div>
            """,
            width="content",
        )
        page = st.segmented_control(
            "Studio navigation",
            ["Analyze", "Benchmarks", "History"],
            default="Analyze",
            required=True,
            key="studio_page",
            label_visibility="collapsed",
        )

    settings_text = None
    evaluation = None
    try:
        active_settings_text = SETTINGS_PATH.read_text(encoding="utf-8")
        settings = json.loads(active_settings_text)
    except (OSError, ValueError):
        logging.getLogger(__name__).warning("The model settings could not be read.", exc_info=True)
    else:
        settings_text = active_settings_text
        try:
            evaluation = load_evaluation(MODEL_DIR, settings)
        except (OSError, KeyError, ValueError, StopIteration):
            logging.getLogger(__name__).warning("The evaluation reports could not be read.", exc_info=True)

    if page == "Benchmarks":
        show_benchmarks(evaluation)
    elif page == "History":
        show_history(st.session_state.recent_analyses)
    else:
        if settings_text is not None:
            prepare_detector(settings_text)
        show_hero()
        left, right = st.columns([1.12, 1], gap="medium")
        with left, st.container(key="audio_workbench", border=True, height="stretch"):
            st.subheader("Audio source")
            source = st.segmented_control(
                "Input method",
                ["Record", "Upload", "Demo clips"],
                default="Record",
                required=True,
                key="input_method",
                label_visibility="collapsed",
                persist_state="session",
            )
            clip_input = read_input(source)
            if clip_input is None:
                if source != "Demo clips":
                    st.caption("Use at least 1 second of audible speech.")
            else:
                clip_name, clip = clip_input
                mime_type = "audio/flac" if Path(clip_name).suffix.lower() == ".flac" else "audio/wav"
                st.audio(clip, format=mime_type, alt="Playback for the selected speech clip")
            graph_slot = st.empty()

        with right, st.container(key="result_panel", border=True, height="stretch"):
            st.subheader("Analysis results")
            result_slot = st.empty()

        show_evaluation_snapshot(evaluation)
        with result_slot.container():
            if clip_input is None:
                show_prediction_tiles()
                st.caption("Results appear here after analysis.")
            elif settings_text is None:
                st.error("The model settings are unavailable.", title="Analysis unavailable")
            else:
                clip_name, clip = clip_input
                try:
                    entry = analyze_clip(clip_name, source, clip, settings_text)
                except (OSError, ValueError) as error:
                    st.error(str(error), title="Invalid audio", icon=":material/error:")
                except RuntimeError as error:
                    st.error(str(error), title="Analysis unavailable", icon=":material/error:")
                else:
                    issue = entry.get("issue")
                    if isinstance(issue, NoVoiceDetected):
                        st.warning(
                            "Record again or upload a clip with audible speech.",
                            title="No voice detected",
                            icon=":material/mic_off:",
                        )
                    elif isinstance(issue, OtherSoundDetected):
                        st.info(
                            "The clip contains audible sound. Try a clip with someone speaking clearly.",
                            title="Other sound detected",
                            icon=":material/hearing:",
                        )
                    else:
                        report = entry["report"]
                        show_prediction_tiles(report)
                        if report["Voice type"] == "Unclear":
                            st.caption("The voice type score is close to the model's decision threshold.")
                        show_audio_details(report)
                        st.download_button(
                            "Download result",
                            json.dumps(report, ensure_ascii=False, indent=2),
                            "speech-analysis.json",
                            mime="application/json",
                            icon=":material/download:",
                            on_click="ignore",
                        )
                    if entry["waveform"] is not None:
                        with graph_slot.container():
                            show_waveform(entry["waveform"], entry["identity"][2])
