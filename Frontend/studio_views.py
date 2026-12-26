"""Presentation for the speech workbench and its evaluation charts."""

import json
from html import escape

import altair as alt
import pandas as pd
import streamlit as st


SIGNAL_BARS = (
    9, 12, 18, 11, 26, 39, 24, 48, 65, 38, 20, 30, 53, 80, 96,
    62, 44, 70, 88, 100, 77, 59, 35, 52, 73, 92, 66, 43, 26, 47,
    57, 33, 19, 31, 23, 13, 19, 10, 7,
)
VIOLET = "#AA9BFF"
TEAL = "#59DFC8"
CORAL = "#FF9B88"
BLUE = "#A5C6FF"


def show_hero():
    bars = "".join(
        f'<i style="--level:{height}%;--phase:-{index * 79}ms"></i>'
        for index, height in enumerate(SIGNAL_BARS)
    )
    st.html(
        f"""
        <section class="studio-hero" aria-labelledby="studio-title">
          <div class="studio-hero-copy">
            <h1 id="studio-title">Synthetic speech<br><span>detection</span></h1>
            <p>Record or upload a voice clip to check if it sounds real or synthetic
               and identify its voice type.</p>
          </div>
          <div class="studio-signal" aria-hidden="true">
            <div class="studio-signal-grid"></div>
            <div class="studio-signal-orbit"></div>
            <div class="studio-signal-bars">{bars}</div>
            <div class="studio-signal-sweep"></div>
          </div>
        </section>
        """
    )


def duration_label(seconds):
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes, remainder = divmod(round(seconds), 60)
    return f"{minutes}m {remainder:02d}s"


def show_prediction_tiles(report=None):
    if report is None:
        values = ("Awaiting audio", "Awaiting audio")
        tones = ("pending", "pending")
    else:
        values = (report["Authenticity"], report["Voice type"])
        tones = (
            "genuine" if values[0] == "Real" else "synthetic",
            "unclear" if values[1] == "Unclear" else "voice",
        )

    tiles = "".join(
        f"""
        <div class="studio-result studio-result--{tone}">
          <span>{name}</span>
          <strong>{escape(value)}</strong>
        </div>
        """
        for name, value, tone in zip(("Authenticity", "Voice type"), values, tones)
    )
    st.html(f'<div class="studio-result-grid">{tiles}</div>')


def show_audio_details(report):
    values = (
        ("Duration", duration_label(report["Duration (s)"])),
        ("Input rate", f'{report["Input sample rate (Hz)"] / 1000:g} kHz'),
        ("Analysis time", f'{report["Analysis time (s)"]:.1f} s'),
    )
    details = "".join(
        f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in values
    )
    st.html(f'<dl class="studio-details">{details}</dl>')


def load_evaluation(model_dir, settings):
    authenticity = json.loads((model_dir / "tropa_benchmark.json").read_bytes())
    voice = json.loads((model_dir / "voice_benchmark.json").read_bytes())
    authenticity_settings = settings["authenticity"]
    voice_settings = settings["voice_type"]
    if authenticity_settings != {"model": "tropa", "cutoff": authenticity["deployed_cutoff"]}:
        return None
    binary_voice_settings = {
        key: value for key, value in voice_settings.items() if key != "uncertain_margin"
    }
    if binary_voice_settings != {
        "model": "ensemble",
        "cutoff": voice["thresholds"]["ensemble"],
        "coefficients": voice["coefficients"],
        "intercept": voice["intercept"],
    }:
        return None

    comparison = authenticity["cutoff_comparison"]
    selected_cutoff = next(
        name
        for name, cutoff in comparison["cutoffs"].items()
        if cutoff == authenticity_settings["cutoff"]
    )
    return {
        length: {
            "authenticity": {
                "recordings": comparison["test"][length]["recordings"],
                **comparison["test"][length]["metrics"][selected_cutoff],
            },
            "voice": {
                "recordings": voice["test"][length]["recordings"],
                **voice["test"][length]["ensemble"],
            },
        }
        for length in ("short", "full")
    }


def show_evaluation_snapshot(evaluation):
    if evaluation is None:
        return

    short = evaluation["short"]
    authenticity, voice = short["authenticity"], short["voice"]
    authenticity_correct = round(authenticity["accuracy"] * authenticity["recordings"])
    voice_correct = round(voice["accuracy"] * voice["recordings"])
    st.html(
        f"""
        <section class="studio-snapshot" aria-label="Short-clip benchmark accuracy">
          <div class="studio-snapshot-title">
            <strong>Benchmark accuracy</strong>
            <span>ASVspoof 5 test set</span>
            <span>Each clip is 2–3 seconds long.</span>
          </div>
          <div class="studio-snapshot-metric">
            <h3>Real vs. fake speech</h3>
            <strong>{authenticity["accuracy"]:.1%}</strong>
            <span>{authenticity_correct} of {authenticity["recordings"]} test clips classified correctly.</span>
          </div>
          <div class="studio-snapshot-metric studio-snapshot-metric--voice">
            <h3>Male- vs. female-sounding</h3>
            <strong>{voice["accuracy"]:.1%}</strong>
            <span>{voice_correct} of {voice["recordings"]} test clips classified correctly.</span>
          </div>
        </section>
        """
    )


def show_score_chart(rows, height, alt_text):
    data = pd.DataFrame(rows)
    order = data["Measure"].tolist()
    palette = data.drop_duplicates("Group").set_index("Group")["Color"]
    base = alt.Chart(data).encode(
        x=alt.X(
            "Score:Q",
            title=None,
            scale=alt.Scale(domain=[0, 1.15]),
            axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1], format=".0%", grid=True),
        ),
        y=alt.Y(
            "Measure:N",
            title=None,
            sort=order,
            axis=alt.Axis(labelPadding=9, labelLimit=150, ticks=False),
        ),
        tooltip=[
            alt.Tooltip("Measure:N"),
            alt.Tooltip("Score:Q", format=".1%"),
            alt.Tooltip("Test clips:Q", format="d"),
        ],
    )
    tracks = (
        alt.Chart(data)
        .mark_bar(size=12, cornerRadius=6, color="#252E48")
        .encode(x=alt.datum(1), y=alt.Y("Measure:N", sort=order))
    )
    bars = base.mark_bar(size=12, cornerRadius=6).encode(
        color=alt.Color(
            "Group:N",
            scale=alt.Scale(domain=palette.index.tolist(), range=palette.tolist()),
            legend=None,
        )
    )
    labels = base.mark_text(align="left", dx=8, fontWeight="bold", color="#EDF0FE").encode(
        text=alt.Text("Score:Q", format=".1%")
    )
    chart = (
        (tracks + bars + labels)
        .properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(labelColor="#B6C0DB", domain=False, gridColor="#27314A", tickColor="#34405C")
    )
    st.altair_chart(chart, width="stretch", alt=alt_text)


def show_benchmarks(evaluation):
    st.title("Model benchmarks")
    st.caption("ASVspoof 5 evaluation results. Short clips are 2–3 second excerpts.")
    if evaluation is None:
        st.info("Benchmark data is unavailable for the active models.")
        return

    show_evaluation_snapshot(evaluation)
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True, key="accuracy_panel"):
        st.subheader("Overall accuracy")
        st.caption("Share of clips classified correctly.")
        accuracy = [
            {
                "Measure": f"{label} · {length}",
                "Group": label,
                "Color": color,
                "Score": evaluation[length][task]["accuracy"],
                "Test clips": evaluation[length][task]["recordings"],
            }
            for task, label, color in (
                ("authenticity", "Real/Fake", VIOLET),
                ("voice", "Voice type", TEAL),
            )
            for length in ("short", "full")
        ]
        show_score_chart(accuracy, 196, "Real/Fake and voice type accuracy for short and full clips")
    with right, st.container(border=True, key="recall_panel"):
        st.subheader("Class recall")
        length = st.segmented_control(
            "Clip length",
            ["Short clips", "Full recordings"],
            default="Short clips",
            required=True,
            key="benchmark_length",
            label_visibility="collapsed",
        )
        selected = evaluation["full" if length == "Full recordings" else "short"]
        classes = [
            {
                "Measure": label,
                "Group": label,
                "Color": color,
                "Score": selected[task][metric],
                "Test clips": selected[task]["recordings"] // 2,
            }
            for label, task, metric, color in (
                ("Real", "authenticity", "real_recall", TEAL),
                ("Fake", "authenticity", "fake_recall", CORAL),
                ("Male-sounding", "voice", "positive_recall", BLUE),
                ("Female-sounding", "voice", "negative_recall", VIOLET),
            )
        ]
        show_score_chart(classes, 196, "Correct detection rate for each of the four labels")
    st.caption(
        "The classifiers were evaluated on separate samples. Voice type benchmark scores use "
        "binary decisions. Hover over a bar to see its test count."
    )


def show_history(entries):
    st.title("Session history")
    st.caption("Recent results from this session. The history stores predictions and clip details.")
    if not entries:
        st.info("Analyze a recording, upload, or demo clip to start your history.", icon=":material/history:")
        return

    table = pd.DataFrame([entry["report"] for entry in entries])
    export = table.copy()
    export["File"] = export["File"].map(
        lambda name: "'" + name if name.lstrip().startswith(("=", "+", "-", "@")) else name
    )
    columns = ["File", "Source", "Duration (s)", "Authenticity", "Voice type", "Analyzed at"]
    st.dataframe(
        table[columns],
        hide_index=True,
        alt="Recent speech authenticity and voice type predictions",
    )
    with st.container(horizontal=True):
        st.download_button(
            "Export history",
            export.to_csv(index=False),
            "speech-analysis-history.csv",
            mime="text/csv",
            icon=":material/download:",
            on_click="ignore",
        )
        st.button(
            "Clear history",
            on_click=st.session_state.update,
            args=({"recent_analyses": []},),
            icon=":material/delete_outline:",
        )
