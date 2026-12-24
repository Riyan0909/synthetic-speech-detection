"""Compare the original model and the specialists on the extracted ASVspoof 5 splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from speech_inference import (
    PROJECT_DIR,
    SAMPLE_RATE,
    AuthenticityModel,
    BaselineModel,
    HubertAuthenticityModel,
    TropaAuthenticityModel,
    VoiceTypeModel,
    WavLMAuthenticityModel,
    read_audio,
    voice_ensemble_features,
)


def select_clips(folder, protocol_name, per_group):
    audio_ids = {path.stem for path in folder.glob("*.flac")}
    protocol = pd.read_csv(PROJECT_DIR / protocol_name, sep=r"\s+", header=None, usecols=[0, 1, 2, 8])
    protocol.columns = ["speaker", "audio_id", "voice_type", "authenticity"]
    local_clips = protocol[protocol["audio_id"].isin(audio_ids)]
    return local_clips.groupby(["authenticity", "voice_type"]).sample(n=per_group, random_state=42)


def score_clips(folder, clips, models):
    authenticity, voice_type, baseline = models
    results = []
    for count, clip in enumerate(clips.itertuples(index=False), start=1):
        audio = read_audio(folder / f"{clip.audio_id}.flac")
        full_seconds = audio.size // SAMPLE_RATE
        if full_seconds < 2:
            continue

        short_seconds = min(3, full_seconds)
        start = (full_seconds - short_seconds) // 2 * SAMPLE_RATE
        short_audio = audio[start : start + short_seconds * SAMPLE_RATE]
        for duration, waveform in (("full", audio), ("short", short_audio)):
            baseline_fake, baseline_male = baseline.score(waveform)
            results.append({
                "audio_id": clip.audio_id,
                "duration": duration,
                "fake": clip.authenticity == "spoof",
                "male": clip.voice_type == "M",
                "candidate_fake": authenticity.score(waveform) if authenticity is not None else None,
                "ecapa": voice_type.score(waveform),
                "baseline_fake": baseline_fake,
                "baseline_male": baseline_male,
            })
        if count % 20 == 0 or count == len(clips):
            print(f"{folder.name}: {count}/{len(clips)} recordings scored", flush=True)
    return pd.DataFrame(results)


def validation_cutoff(labels, scores):
    false_positive, true_positive, cutoffs = roc_curve(labels, scores, drop_intermediate=False)
    finite = np.isfinite(cutoffs)
    balance = true_positive[finite] - false_positive[finite]
    return float(cutoffs[finite][np.argmax(balance)])


def metrics(labels, scores, cutoff):
    labels = labels.to_numpy(dtype=bool)
    predicted = scores.to_numpy() >= cutoff
    return {
        "accuracy": float(np.mean(predicted == labels)),
        "negative_recall": float(np.mean(~predicted[~labels])),
        "positive_recall": float(np.mean(predicted[labels])),
        "roc_auc": float(roc_auc_score(labels, scores)),
    }


def summarize(results, thresholds):
    summary = {}
    for duration, rows in results.groupby("duration"):
        summary[duration] = {
            "recordings": len(rows),
            "baseline_authenticity": metrics(rows["fake"], rows["baseline_fake"], 0.55),
            "baseline_voice_type": metrics(rows["male"], rows["baseline_male"], 0.50),
            "candidate_authenticity": metrics(rows["fake"], rows["candidate_fake"], thresholds["authenticity"]),
            "ecapa": metrics(rows["male"], rows["ecapa"], thresholds["voice_type"]),
        }
    return summary


def evaluate_voice_ensemble(validation, test, models, example):
    def features(rows):
        return voice_ensemble_features(rows["baseline_male"], rows["ecapa"])

    ensemble = LogisticRegression().fit(features(validation), validation["male"])
    thresholds = {
        "ecapa": validation_cutoff(validation["male"], validation["ecapa"]),
        "ensemble": validation_cutoff(validation["male"], ensemble.decision_function(features(validation))),
    }
    report = {
        "coefficients": ensemble.coef_[0].tolist(),
        "intercept": float(ensemble.intercept_[0]),
        "thresholds": thresholds,
    }
    for split, results in (("validation", validation), ("test", test)):
        report[split] = {}
        for duration, rows in results.groupby("duration"):
            ensemble_scores = pd.Series(ensemble.decision_function(features(rows)))
            report[split][duration] = {
                "recordings": len(rows),
                "baseline": metrics(rows["male"], rows["baseline_male"], 0.50),
                "ecapa": metrics(rows["male"], rows["ecapa"], thresholds["ecapa"]),
                "ensemble": metrics(rows["male"], ensemble_scores, thresholds["ensemble"]),
            }
    if example:
        audio = read_audio(example)
        ecapa_score = models[1].score(audio)
        _, baseline_score = models[2].score(audio)
        example_features = voice_ensemble_features(baseline_score, ecapa_score)
        score = float(ensemble.decision_function(example_features[np.newaxis, :])[0])
        report["example"] = {
            "file": example.name,
            "ensemble_male_score": score,
            "predicted_voice_type": "Male-sounding" if score >= thresholds["ensemble"] else "Female-sounding",
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-per-group", type=int, default=25)
    parser.add_argument("--test-per-group", type=int, default=50)
    authenticity_models = {
        "hubert": HubertAuthenticityModel,
        "wavlm": WavLMAuthenticityModel,
        "aasist": AuthenticityModel,
        "xlsr": lambda: HubertAuthenticityModel("xlsr_antideepfake.onnx", SAMPLE_RATE),
        "tropa": TropaAuthenticityModel,
    }
    parser.add_argument("--authenticity-model", choices=authenticity_models, default="hubert")
    parser.add_argument("--voice-only", action="store_true")
    parser.add_argument("--example", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    authenticity_model = None if arguments.voice_only else authenticity_models[arguments.authenticity_model]()
    models = authenticity_model, VoiceTypeModel(), BaselineModel()
    validation_folder = PROJECT_DIR / "flac_D"
    test_folder = PROJECT_DIR / "flac_E_eval"
    validation_clips = select_clips(validation_folder, "ASVspoof5.dev.track_1.tsv", arguments.validation_per_group)
    test_clips = select_clips(test_folder, "ASVspoof5.eval.track_1.tsv", arguments.test_per_group)
    assert not set(validation_clips["speaker"]) & set(test_clips["speaker"])

    validation = score_clips(validation_folder, validation_clips, models)
    if arguments.voice_only:
        test = score_clips(test_folder, test_clips, models)
        report = evaluate_voice_ensemble(validation, test, models, arguments.example)
        arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return

    thresholds = {
        "authenticity": validation_cutoff(validation["fake"], validation["candidate_fake"]),
        "voice_type": validation_cutoff(validation["male"], validation["ecapa"]),
    }
    report = {
        "authenticity_model": arguments.authenticity_model,
        "thresholds": thresholds,
        "validation": summarize(validation, thresholds),
    }
    print(json.dumps(report, indent=2), flush=True)

    if arguments.example:
        audio = read_audio(arguments.example)
        fake_score = models[0].score(audio)
        male_score = models[1].score(audio)
        report["example"] = {
            "file": arguments.example.name,
            "fake_score": fake_score,
            "male_score": male_score,
            "predicted_authenticity": "Fake" if fake_score >= thresholds["authenticity"] else "Real",
            "predicted_voice_type": "Male-sounding" if male_score >= thresholds["voice_type"] else "Female-sounding",
        }
        print(json.dumps(report["example"], indent=2), flush=True)

    test = score_clips(test_folder, test_clips, models)
    report["test"] = summarize(test, thresholds)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
