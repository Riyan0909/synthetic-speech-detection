"""Audio preprocessing and local inference for both app input methods."""

import json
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


def read_audio(source):
    """Read audio and validate it for speech analysis."""
    audio = decode_audio(source)
    validate_audio(audio)
    return audio


@lru_cache(maxsize=1)
def load_voice_activity_session():
    """Load the bundled Silero VAD v6.2.3 model once per process."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(VAD_MODEL_PATH), options, providers=["CPUExecutionProvider"]
    )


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


class AuthenticityModel:
    """ASVspoof 5 AASIST. Higher scores point toward synthetic speech."""

    def __init__(self):
        import torch

        from aasist_architecture import Model

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        config = json.loads((MODEL_DIR / "aasist_config.json").read_text())["model_config"]
        self.window_samples = config["nb_samp"]
        self.torch = torch
        self.model = Model(config)
        weights = torch.load(MODEL_DIR / "aasist_asvspoof5.pth", map_location="cpu", weights_only=True)
        self.model.load_state_dict(weights)
        self.model.eval()

    def score(self, audio):
        windows = audio_windows(audio, self.window_samples)
        # The published AASIST evaluation tiles waveforms shorter than 64,600 samples.
        model_inputs = np.stack([np.resize(window, self.window_samples) for window in windows])
        scores = []
        with self.torch.inference_mode():
            for start in range(0, len(model_inputs), 4):
                batch = self.torch.from_numpy(model_inputs[start : start + 4])
                _, output = self.model(batch)
                scores.extend((-output[:, 1]).tolist())
        return float(np.mean(scores))


class WavLMAuthenticityModel:
    """GPTTrace WavLM anti-spoofing checkpoint, exported to ONNX."""

    def __init__(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(MODEL_DIR / "wavlm_antideepfake.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def score(self, audio):
        padded = np.stack([
            np.resize(window, VOICE_WINDOW_SAMPLES)
            for window in audio_windows(audio, VOICE_WINDOW_SAMPLES)
        ])
        waveform = (padded - padded.mean(axis=1, keepdims=True)) / np.sqrt(
            padded.var(axis=1, keepdims=True) + 1e-7
        )
        scores = []
        for start in range(0, len(waveform), 4):
            logits = self.session.run(None, {self.input_name: waveform[start : start + 4]})[0]
            scores.extend(logits[:, 1] - logits[:, 0])
        return float(np.mean(scores))


class HubertAuthenticityModel:
    """Codec-augmented HuBERT detector. Higher scores point toward synthetic speech."""

    def __init__(self, checkpoint="hubert_antideepfake.onnx", window_samples=VOICE_WINDOW_SAMPLES):
        import onnxruntime as ort

        self.window_samples = window_samples
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(MODEL_DIR / checkpoint), options, providers=["CPUExecutionProvider"]
        )

    def score(self, audio):
        windows = np.stack(audio_windows(audio, self.window_samples))
        waveform = (windows - windows.mean(axis=1, keepdims=True)) / np.sqrt(
            windows.var(axis=1, keepdims=True) + 1e-7
        )
        scores = []
        for start in range(0, len(waveform), 4):
            logits = self.session.run(None, {"input_values": waveform[start : start + 4]})[0]
            scores.extend(logits[:, 0] - logits[:, 1])
        return float(np.mean(scores))


class TropaAuthenticityModel:
    """Tropa Voice Mini's ONNX classifier. Its waveform normalization is built in."""

    def __init__(self, checkpoint=MODEL_DIR / "tropa_antideepfake.onnx"):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(checkpoint), options, providers=["CPUExecutionProvider"]
        )

    def score(self, audio):
        scores = [
            float(self.session.run(None, {"wav": window[np.newaxis, :]})[0][0])
            for window in audio_windows(audio, 6 * SAMPLE_RATE)
        ]
        return float(np.mean(scores))


class VoiceTypeModel:
    """ECAPA-TDNN voice-type classifier. Higher scores point toward male-sounding speech."""

    def __init__(self):
        import onnxruntime as ort

        labels = json.loads((MODEL_DIR / "voice_type_config.json").read_text())["label2id"]
        self.male_index = labels["male"]
        self.female_index = labels["female"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(MODEL_DIR / "voice_type.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def score(self, audio):
        scores = []
        for window in audio_windows(audio, VOICE_WINDOW_SAMPLES):
            logits = self.session.run(None, {self.input_name: window[np.newaxis, :]})[0][0]
            scores.append(logits[self.male_index] - logits[self.female_index])
        return float(np.mean(scores))


class BaselineModel:
    """Existing two-output log-Mel model, retained for comparisons."""

    def __init__(self):
        import keras

        self.model = keras.models.load_model(PROJECT_DIR / "speech_model_augmented.keras", compile=False)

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


class SpeechDetector:
    """The model configuration selected on the project's validation recordings."""

    def __init__(self, settings):
        authenticity_settings = settings["authenticity"]
        voice_settings = settings["voice_type"]
        authenticity_models = {
            "aasist": AuthenticityModel,
            "wavlm": WavLMAuthenticityModel,
            "hubert": HubertAuthenticityModel,
            "xlsr": lambda: HubertAuthenticityModel("xlsr_antideepfake.onnx", SAMPLE_RATE),
            "tropa": TropaAuthenticityModel,
        }
        self.authenticity_model = authenticity_models[authenticity_settings["model"]]()
        self.authenticity_cutoff = authenticity_settings["cutoff"]
        self.voice_model_name = voice_settings["model"]
        self.voice_cutoff = voice_settings["cutoff"]
        self.voice_uncertainty_margin = voice_settings.get("uncertain_margin", 0.0)
        if self.voice_model_name in {"ecapa", "ensemble"}:
            self.voice_model = VoiceTypeModel()
        if self.voice_model_name in {"baseline", "ensemble"}:
            self.baseline_model = BaselineModel()
        if self.voice_model_name == "ensemble":
            self.voice_coefficients = np.array(voice_settings["coefficients"])
            self.voice_intercept = voice_settings["intercept"]

    def predict(self, audio):
        fake_score = self.authenticity_model.score(audio)
        if self.voice_model_name == "ecapa":
            male_score = self.voice_model.score(audio)
        else:
            _, baseline_male_score = self.baseline_model.score(audio)
            male_score = baseline_male_score
            if self.voice_model_name == "ensemble":
                features = voice_ensemble_features(baseline_male_score, self.voice_model.score(audio))
                male_score = float(features @ self.voice_coefficients + self.voice_intercept)

        authenticity = "Fake" if fake_score >= self.authenticity_cutoff else "Real"
        margin = male_score - self.voice_cutoff
        if abs(margin) < self.voice_uncertainty_margin:
            voice_type = "Unclear"
        else:
            voice_type = "Male-sounding" if margin >= 0 else "Female-sounding"
        return authenticity, voice_type
