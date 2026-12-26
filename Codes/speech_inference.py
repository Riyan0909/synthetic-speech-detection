"""Speech Studio backend. Start with predict_recording and SpeechDetector."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "speech_models"
SAMPLE_RATE = 16000
VOICE_WINDOW_SAMPLES = 4 * SAMPLE_RATE
VAD_MODEL_PATH = MODEL_DIR / "silero_vad.onnx"


class NoVoiceDetected(ValueError):
    """The clip is empty or too quiet for speech analysis."""


class OtherSoundDetected(ValueError):
    """The clip has audible sound without a usable speech segment."""


def predict_recording(audio, get_detector):
    """Check for speech, then return the Real/Fake and voice-type labels."""
    try:
        validate_audio(audio)
        require_speech(audio)
        return get_detector().predict(audio)
    except ValueError:
        raise
    except Exception as error:
        logging.getLogger(__name__).exception("Audio analysis failed")
        raise RuntimeError("The model could not analyze this audio. Please try again.") from error


class SpeechDetector:
    """Load the selected models and turn their scores into two labels."""

    def __init__(self, settings):
        authenticity_settings = settings["authenticity"]
        voice_settings = settings["voice_type"]
        if authenticity_settings["model"] != "tropa" or voice_settings["model"] != "ensemble":
            raise ValueError("Select the Tropa authenticity model and the voice ensemble in deployed.json.")

        self.authenticity_model = TropaAuthenticityModel()
        self.voice_model = VoiceTypeModel()
        self.baseline_model = BaselineModel()
        self.authenticity_cutoff = authenticity_settings["cutoff"]
        self.voice_cutoff = voice_settings["cutoff"]
        self.voice_uncertainty_margin = voice_settings.get("uncertain_margin", 0.0)
        self.voice_coefficients = np.array(voice_settings["coefficients"])
        self.voice_intercept = voice_settings["intercept"]

    def voice_score(self, audio):
        """Combine the two voice-type models into one score."""
        _, baseline_male_score = self.baseline_model.score(audio)
        ecapa_male_score = self.voice_model.score(audio)
        features = voice_ensemble_features(baseline_male_score, ecapa_male_score)
        return float(features @ self.voice_coefficients + self.voice_intercept)

    def predict(self, audio):
        fake_score = self.authenticity_model.score(audio)
        male_margin = self.voice_score(audio) - self.voice_cutoff
        authenticity = "Fake" if fake_score >= self.authenticity_cutoff else "Real"
        if abs(male_margin) < self.voice_uncertainty_margin:
            voice_type = "Unclear"
        else:
            voice_type = "Male-sounding" if male_margin >= 0 else "Female-sounding"
        return authenticity, voice_type


def read_recording(clip):
    """Read uploaded or recorded bytes and retain the original audio metadata."""
    try:
        return decode_audio(clip), sf.info(BytesIO(clip))
    except sf.LibsndfileError as error:
        raise ValueError("This file could not be read. Try another WAV or FLAC recording.") from error


def decode_audio(source):
    """Decode a path or WAV/FLAC upload into a mono 16 kHz waveform."""
    if isinstance(source, bytes):
        source = BytesIO(source)
    audio, sample_rate = sf.read(source, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError("The recording contains no usable audio.")
    if audio.size and sample_rate != SAMPLE_RATE:
        from scipy.signal import resample_poly

        common_factor = gcd(sample_rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // common_factor, sample_rate // common_factor)
    return audio


def validate_audio(audio):
    if audio.size == 0 or np.max(np.abs(audio)) < 0.0001:
        raise NoVoiceDetected()
    if audio.size < SAMPLE_RATE:
        raise ValueError("Please provide at least one second of audio.")


@lru_cache(maxsize=1)
def load_voice_activity_session():
    """Load the bundled Silero VAD v6.2.3 model once per process."""
    return load_onnx_session(VAD_MODEL_PATH, threads=1, inter_op_threads=1)


def load_onnx_session(checkpoint, threads, inter_op_threads=None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    if inter_op_threads is not None:
        options.inter_op_num_threads = inter_op_threads
    return ort.InferenceSession(str(checkpoint), options, providers=["CPUExecutionProvider"])


def require_speech(audio):
    """Check for a short run of speech before running either classifier."""
    session = load_voice_activity_session()
    frame_size, context_size = 512, 64
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros(context_size, dtype=np.float32)
    sample_rate = np.array(SAMPLE_RATE, dtype=np.int64)
    speech_frames = 0

    for start in range(0, audio.size, frame_size):
        frame = audio[start : start + frame_size]
        if frame.size < frame_size:
            frame = np.pad(frame, (0, frame_size - frame.size))
        window = np.concatenate((context, frame))
        probability, state = session.run(
            None, {"input": window[np.newaxis, :], "state": state, "sr": sample_rate}
        )
        context = frame[-context_size:]
        speech_frames = speech_frames + 1 if probability.item() >= 0.5 else 0
        if speech_frames >= 4:
            return

    # AC energy separates quiet microphone noise from audible non-speech sounds.
    energy_window = SAMPLE_RATE // 50
    frames = audio[: audio.size // energy_window * energy_window].reshape(-1, energy_window)
    if np.max(frames.std(axis=1)) >= 0.003:
        raise OtherSoundDetected()
    raise NoVoiceDetected()


def audio_windows(audio, window_samples):
    """Cover the recording with fixed windows, including its final samples."""
    if audio.size <= window_samples:
        return [audio]

    last_start = audio.size - window_samples
    starts = list(range(0, last_start + 1, window_samples))
    if starts[-1] != last_start:
        starts.append(last_start)
    return [audio[start : start + window_samples] for start in starts]


class TropaAuthenticityModel:
    """Tropa Voice Mini's ONNX classifier. Its waveform normalization is built in."""

    def __init__(self, checkpoint=MODEL_DIR / "tropa_antideepfake.onnx"):
        self.session = load_onnx_session(checkpoint, threads=4)

    def score_window(self, window):
        return float(self.session.run(None, {"wav": window[np.newaxis, :]})[0][0])

    def score(self, audio):
        windows = audio_windows(audio, 6 * SAMPLE_RATE)
        if len(windows) == 1:
            return self.score_window(windows[0])

        # Each window gets its own model call. Two calls can run at the same time.
        with ThreadPoolExecutor(max_workers=2) as workers:
            scores = list(workers.map(self.score_window, windows))
        return float(np.mean(scores))


class VoiceTypeModel:
    """ECAPA-TDNN voice-type classifier. Higher scores point toward male-sounding speech."""

    def __init__(self):
        labels = json.loads((MODEL_DIR / "voice_type_config.json").read_text())["label2id"]
        self.male_index = labels["male"]
        self.female_index = labels["female"]
        self.session = load_onnx_session(MODEL_DIR / "voice_type.onnx", threads=2)
        self.input_name = self.session.get_inputs()[0].name

    def score(self, audio):
        scores = []
        for window in audio_windows(audio, VOICE_WINDOW_SAMPLES):
            logits = self.session.run(None, {self.input_name: window[np.newaxis, :]})[0][0]
            scores.append(logits[self.male_index] - logits[self.female_index])
        return float(np.mean(scores))


class BaselineModel:
    """The original log-Mel model used in the voice-type ensemble."""

    def __init__(self):
        import keras

        self.model = keras.models.load_model(PROJECT_DIR / "speech_model_augmented.keras", compile=False)
        # Prepare the feature extraction and model before the user's first prediction.
        self.score(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def score(self, audio):
        import librosa

        full_samples = audio.size // SAMPLE_RATE * SAMPLE_RATE
        segments = audio[:full_samples].reshape(-1, SAMPLE_RATE)
        spectrograms = []
        for segment in segments:
            mel = librosa.feature.melspectrogram(
                y=segment, sr=SAMPLE_RATE, n_fft=400, hop_length=160, n_mels=64
            )
            spectrograms.append(librosa.power_to_db(mel, ref=np.max))
        model_inputs = np.array(spectrograms, dtype=np.float32)[..., np.newaxis]
        scores = self.model(model_inputs, training=False)
        return float(np.mean(scores["authenticity"])), float(np.mean(scores["voice_type"]))


def voice_ensemble_features(baseline_male_score, ecapa_male_score):
    """Convert the Keras probability and ECAPA margin into comparable input features."""
    probability = np.clip(baseline_male_score, 1e-5, 1 - 1e-5)
    return np.stack((np.log(probability / (1 - probability)), ecapa_male_score), axis=-1)


DEPLOYED_MODEL = (
    "tropa_antideepfake.onnx",
    "https://huggingface.co/ali-kuba/tropa-voice-mini-onnx/resolve/"
    "25f5b204da15e552c35e4a35cbdc2667b3d7f8eb/model_int8.onnx",
    "3fbd370c4087895574ea9c8b4f8651b6888a117fe044cbda88825766fe7baefe",
)


def sha256_file(path):
    import hashlib

    with path.open("rb") as model_file:
        return hashlib.file_digest(model_file, "sha256").hexdigest()


def download_model():
    """Install the pinned Tropa checkpoint and verify its checksum."""
    import shutil
    from tempfile import NamedTemporaryFile
    from urllib.request import urlopen

    filename, url, checksum = DEPLOYED_MODEL
    MODEL_DIR.mkdir(exist_ok=True)
    target = MODEL_DIR / filename
    if target.is_file() and sha256_file(target) == checksum:
        print(f"Verified {filename}")
        return

    print(f"Downloading {filename}", flush=True)
    with NamedTemporaryFile(dir=MODEL_DIR, suffix=".part", delete=False) as output:
        temporary = Path(output.name)
    try:
        with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if sha256_file(temporary) != checksum:
            raise ValueError(f"Checksum mismatch for {filename}.")
        temporary.replace(target)
        print(f"Verified {filename}")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download or verify the Speech Studio checkpoint.")
    parser.add_argument("command", choices=["download-models"])
    parser.parse_args()
    try:
        download_model()
    except (OSError, ValueError) as error:
        parser.exit(1, f"Model setup failed. {error}\n")
