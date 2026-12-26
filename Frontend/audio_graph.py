"""Mount the browser recorder and render waveforms for completed clips."""

from base64 import b64decode, b64encode
from pathlib import Path

import numpy as np
import streamlit as st

from Backend.speech_inference import SAMPLE_RATE


MICROPHONE_KEY = "studio_microphone"

_audio_graph = st.components.v2.component(
    "speech_studio_audio_graph",
    html="""
    <div class="audio-graph">
      <div class="capture-controls" hidden>
        <button type="button" class="capture-button">Record</button>
        <span class="capture-status" role="status">Ready</span>
        <span class="capture-time" aria-label="Recording duration">0:00</span>
      </div>
      <p class="capture-error" role="alert" hidden></p>
      <div class="waveform-panel">
        <div class="waveform-header">
          <strong class="waveform-title">Audio waveform</strong>
          <span class="waveform-hint">Taller waves mean louder sound</span>
        </div>
        <canvas role="img" aria-label="Audio waveform showing sound level over time"></canvas>
      </div>
    </div>
    """,
    css="""
    .audio-graph { color: var(--st-text-color); font: inherit; }
    .audio-graph [hidden] { display: none; }
    .capture-controls { display: flex; align-items: center; flex-wrap: wrap; gap: .7rem; margin-bottom: .65rem; }
    .capture-button {
      display: inline-flex; align-items: center; gap: .55rem; padding: .5rem .85rem;
      cursor: pointer; border: 1px solid #7564bd; border-radius: .66rem;
      background: #26233d; color: #f3efff; font: inherit; font-weight: 650;
    }
    .capture-button::before {
      content: ""; width: .63rem; height: .63rem; border-radius: 50%; background: #ff967f;
    }
    .capture-controls[data-recording="true"] .capture-button::before { border-radius: 2px; }
    .capture-button:hover:not(:disabled) { background: #383051; }
    .capture-button:focus-visible { outline: 2px solid #c4b8ff; outline-offset: 3px; }
    .capture-button:disabled { cursor: wait; opacity: .65; }
    .capture-status, .capture-time, .waveform-hint { font-size: .83rem; color: #c3cbe3; }
    .capture-controls[data-recording="true"] .capture-status { color: #ffb29f; }
    .capture-time { margin-inline-start: auto; font-variant-numeric: tabular-nums; }
    .capture-error { color: #ffc3b7; margin: .5rem 0; font-size: .9rem; }
    .waveform-panel {
      padding: .72rem .7rem .35rem; border-radius: .8rem; border: 1px solid #343e5a;
      background: radial-gradient(ellipse at 70% 48%, #19243a, #101728 75%);
    }
    .waveform-header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: .4rem; }
    .waveform-header strong { font-size: .92rem; letter-spacing: -.01em; }
    canvas { display: block; width: 100%; height: 126px; margin-top: .22rem; }
    """,
    js=Path(__file__).with_suffix(".js").read_text(encoding="utf-8"),
)


def record_audio():
    previous = st.session_state.get(MICROPHONE_KEY, {}).get("wav")
    result = _audio_graph(
        key=MICROPHONE_KEY,
        default={"wav": None},
        data={
            "capture": True,
            "has_recording": bool(previous),
            "sample_rate": SAMPLE_RATE,
        },
        on_wav_change=lambda: None,
    )
    return b64decode(result.wav) if result.wav else None


def build_waveform(audio):
    """Keep the positive and negative peaks throughout the whole clip."""
    columns = min(320, audio.size)
    starts = np.arange(columns, dtype=np.int64) * audio.size // columns
    peaks = np.stack(
        (np.minimum.reduceat(audio, starts), np.maximum.reduceat(audio, starts)),
        axis=1,
    )
    levels = np.rint(np.clip(peaks, -1, 1) * 127).astype(np.int8)
    return {
        "levels": b64encode(levels.tobytes()).decode("ascii"),
        "columns": columns,
        "duration": audio.size / SAMPLE_RATE,
    }


def show_waveform(waveform, clip_id):
    _audio_graph(
        key="completed_audio_graph",
        data={**waveform, "clip_id": clip_id},
    )
