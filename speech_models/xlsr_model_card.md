---
license: apache-2.0
language:
  - en
  - de
  - fr
  - it
  - es
  - ja
  - zh
base_model: facebook/wav2vec2-xls-r-300m
pipeline_tag: audio-classification
library_name: transformers
datasets:
  - Tamarillo/voice-deepfake-codecs-2026
  - jungjee/asvspoof5
  - SpeechAntiSpoofingBenchmarks/CD-ADD
  - SpeechAntiSpoofingBenchmarks/CVoiceFake_small
  - edinburghcstr/ami
  - PolyAI/minds14
  - openslr/librispeech_asr
tags:
  - audio-deepfake-detection
  - anti-spoofing
  - voice-security
  - agent-forensics
  - wav2vec2
  - xls-r
  - onnx
  - voice-deepfake
  - deepfake-detection
  - tamarillo
  - audio-deepfake
  - deepfake-audio
  - deepfake
model-index:
  - name: Tamarillo/voice-deepfake-guard-base
    results:
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: garystafford/deepfake-audio-detection
          name: OOD Commercial TTS (Zero-Touch)
        metrics:
          - type: eer
            name: Commercial TTS EER
            value: 10.72
          - type: roc_auc
            name: Commercial TTS ROC-AUC
            value: 0.951
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: dfadd-diffusion
          name: OOD DFADD Diffusion (Zero-Touch)
        metrics:
          - type: eer
            name: DFADD EER
            value: 0.52
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: in-the-wild
          name: OOD In-The-Wild (Zero-Touch)
        metrics:
          - type: eer
            name: In-The-Wild EER
            value: 3.25
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: asvspoof2021-la
          name: OOD ASVspoof2021 LA (Zero-Touch)
        metrics:
          - type: eer
            name: ASVspoof2021 LA EER
            value: 12.65
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: jungjee/asvspoof5
          name: ASVspoof5 Eval (Unseen Attacks A17-A32)
        metrics:
          - type: eer
            name: ASVspoof5 EER
            value: 16.45
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: decro-zh
          name: OOD DECRO Chinese (Zero-Touch)
        metrics:
          - type: eer
            name: DECRO_zh EER
            value: 1.31
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: Tamarillo/voice-deepfake-codecs-2026
          name: Held-Out Kokoro-2026 (Cross-Generator)
        metrics:
          - type: eer
            name: Kokoro-2026 EER
            value: 9.29
---

# Tamarillo/voice-deepfake-guard-base

**v3 Flagship OC-Softmax + SupCon Multilingual Voice Forensics Tier (315.7M, XLS-R)** — an **Apache-2.0**, `OC-Softmax` + `SupCon` hardened, multi-layer acoustic forensics audio deepfake detector (`25 fused states (CNN + 24 transformer layers)`, native `use_weighted_layer_sum=True`, zero `trust_remote_code`) designed with **1-line API & schema compatibility** (`id2label = {0: "fake", 1: "real"}`, identical to `mo-thecreator/Deepfake-audio-detection` and `MelodyMachine/Deepfake-audio-detection-V2`; calibrate decision threshold `τ` on target-channel audio as noted below) for Hugging Face `audio-classification` pipelines, SOC forensic review pipelines, and GPU / quantized CPU voice-security gateways.

### v3 Key Highlights
- **New #1 Across ALL 9 Models on 4-Suite Strict Zero-Touch Out-of-Distribution Mean (`[Z4]`: `6.78%` Equal Error Rate / `0.9692` ROC-AUC vs. v2 `7.05%` / `0.9659` and `Gustking` `12.01%`)** — driven by alpha-normalized **Asymmetric One-Class Softmax (`OC-Softmax`, `m_real=0.90`, `m_fake=0.20`)** + **Supervised Contrastive (`SupCon`)** + **35% short-window streaming curriculum**.
- **Major Unseen Commercial & 2026 Neural TTS Gains:** Cuts `OOD Commercial TTS` EER to **`10.72%`** (`0.9510` AUC, **`71.8%` True Positive Rate at 5% False Positive Rate — `+20.7pp` over v2 `51.1%`**), doubles fixed-`0.50` recall (`10.8% -> 21.2%` at `0.4%` real FPR), cuts held-out **`Kokoro-2026` EER by `-6.38pp`** (`15.66% -> 9.29%`, `0.9720` AUC), and sets new #1 records on **`DFADD` (`0.52%`)** and zero-touch Chinese **`DECRO_zh` (`1.31%`)**.
- **Sharper `1.0s` Streaming + Parity-Verified `INT8` ONNX (`355.5 MB`):** Cuts `1.0s` streaming EER by **`-4.50pp`** on telephony `ASVspoof2021_LA` (`36.45% -> 31.95%`) and **`-1.88pp`** on `Commercial TTS` (`15.49% -> 13.61%`). Dynamic INT8 ONNX (`onnx/model_quantized.onnx`, `355.5 MB`, `32/32` spot-check argmax agreement / `max Δp = 0.00233`) runs in **`76.1 ms` per `1.0s` audio** (vs. `Gustking` FP32 ONNX `143.4 ms`; FP32-to-FP32 latency is `148.5 ms`). The FP16 ONNX export was withheld by our parity gate due to XLS-R FP16 activation overflow.

![Strict Zero-Touch OOD Pareto Frontier](assets/pareto.svg)

---

## Model Family & Recommended Tier

- **Interactive Browser WASM Demo:** [`Tamarillo/voice-deepfake-guard-demo`](https://huggingface.co/spaces/Tamarillo/voice-deepfake-guard-demo) (100% client-side microphone & audio-drop inference running `tiny-en` v2 locally).
- **Companion Open Apache-2.0 Corpus:** [`Tamarillo/voice-deepfake-codecs-2026`](https://huggingface.co/datasets/Tamarillo/voice-deepfake-codecs-2026) (`3,770` matched 2025–2026 zero-shot clones/VC + 9 clean/PSTN/VoIP `ffmpeg` codecs + balanced held-out cross-generator `Kokoro-82M` OOD test split).

| Model | Backbone | Params | Scope | 4-Suite Zero-Touch [Z4] (EER ↓ / AUC ↑) | 5-Suite Mean [5S] (EER ↓ / AUC ↑) | CPU INT8 @ 1.0s | Shipped ONNX |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [`Tamarillo/voice-deepfake-guard-tiny-en`](https://huggingface.co/Tamarillo/voice-deepfake-guard-tiny-en) (v2) | `ntu-spml/distilhubert` | 23.7M | English | 14.61% / 0.9216 | 14.74% / 0.9228 | 23.0 ms (INT8) | 50.6 MB (INT8) / 47.5 MB (FP16) |
| [`Tamarillo/voice-deepfake-guard-small-en`](https://huggingface.co/Tamarillo/voice-deepfake-guard-small-en) (v3) | `facebook/hubert-base-ls960` | 94.6M | English | 10.49% / 0.9504 | 10.68% / 0.9495 | 35.6 ms (INT8) | 122.2 MB (INT8) / 189.4 MB (FP16) |
| [`Tamarillo/voice-deepfake-guard-base`](https://huggingface.co/Tamarillo/voice-deepfake-guard-base) (v3) *(this repo)* | `facebook/wav2vec2-xls-r-300m` | 315.7M | Multilingual | 6.78% / 0.9692 | 8.72% / 0.9540 | 76.1 ms (INT8) | 355.5 MB (INT8) / 1263.4 MB (FP32) |

---

## 30-Second Quickstart (Exact 1-Line `transformers` Drop-In)

> **Operating-Point Note:** Default `0.50` argmax yields `0.4%` real-speaker FPR / `21.2%` fake recall on clean `Commercial TTS`, `0.0%` real FPR / `93.3%` fake recall on `DFADD`, and `0.0%` real FPR / `80.3%` fake recall on `In-The-Wild`. `pipeline()` returns uncalibrated softmax scores; optional validation temperature `T = 0.9314` is saved in [`calibration.json`](calibration.json). Calibrate your threshold on target-channel audio when screening high-risk calls.

```bash
pip install transformers torch numpy  # add librosa soundfile to load .wav/.mp3/.flac files
```

```python
import numpy as np
from transformers import pipeline

detector = pipeline("audio-classification", model="Tamarillo/voice-deepfake-guard-base")
wav = np.zeros(2 * 16000, dtype=np.float32)  # replace with librosa.load("call.wav", sr=16000, mono=True)[0][:4*16000]
scores = detector({"array": wav, "sampling_rate": 16000})
print(scores)
# [{'score': ..., 'label': 'fake'}, {'score': ..., 'label': 'real'}]
```

### Direct PyTorch with Temperature Calibration ([`calibration.json`](calibration.json))

```python
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

repo_id = "Tamarillo/voice-deepfake-guard-base"
fe = AutoFeatureExtractor.from_pretrained(repo_id)
model = AutoModelForAudioClassification.from_pretrained(repo_id).eval()

wav = np.zeros(2 * 16000, dtype=np.float32)
inputs = fe(wav, sampling_rate=16000, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits[0]
    raw_probs = torch.softmax(logits, dim=-1)
    cal_probs = torch.softmax(logits / 0.9314, dim=-1)

p_fake = float(cal_probs[0])
verdict = "FAKE" if p_fake >= 0.50 else "REAL"  # fixed 0.50 cutoff (Table 2); calibrate on target audio for higher commercial-TTS recall
print(f"{verdict} | raw P(fake)={float(raw_probs[0]):.4f} | cal P(fake)={p_fake:.4f}")
```

### ONNX Runtime (Real-Time Quantized CPU / Server)

```bash
pip install onnxruntime huggingface_hub numpy
```

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

repo_id = "Tamarillo/voice-deepfake-guard-base"
onnx_path = hf_hub_download(repo_id=repo_id, filename="onnx/model_quantized.onnx")  # 355.5 MB INT8 (76.1 ms / 1s audio); also onnx/model.onnx (1263.4 MB FP32)
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

wav = np.zeros(2 * 16000, dtype=np.float32)
wav = (wav - wav.mean()) / np.sqrt(np.var(wav) + 1e-7)  # matches Wav2Vec2FeatureExtractor
logits = sess.run(None, {"input_values": wav[None, :].astype(np.float32)})[0][0]
scaled = logits / 0.9314
ex = np.exp(scaled - scaled.max())
probs = ex / ex.sum()
print(f"cal P(fake)={probs[0]:.4f} | cal P(real)={probs[1]:.4f}")
```

> **Server / SOC flagship (`v3`):** Ships spot-checked FP32 (`1263.4 MB`) & INT8 (`355.5 MB`, `76.1 ms` / 1s CPU). For `<50 MB` browser WASM (`47.5 MB` FP16 / `50.6 MB` INT8), use [`Tamarillo/voice-deepfake-guard-tiny-en`](https://huggingface.co/Tamarillo/voice-deepfake-guard-tiny-en). For fast `35.6 ms` English CPU gateways with FP16 ONNX, use [`Tamarillo/voice-deepfake-guard-small-en`](https://huggingface.co/Tamarillo/voice-deepfake-guard-small-en).

---

## Benchmarks (Identical NVIDIA A100-SXM4-40GB Evaluation)

All models were evaluated head-to-head on **identical frozen 16 kHz untrimmed audio clips** (`4.0s` max window, zero silence trimming). Reproducible v3 scripts are bundled in this repo: [`scripts/train_audio_v3_effort.py`](scripts/train_audio_v3_effort.py), [`scripts/export_audio_onnx_v2.py`](scripts/export_audio_onnx_v2.py), [`scripts/eval_audio_v2.py`](scripts/eval_audio_v2.py), and [`scripts/build_audio_cache_v2.py`](scripts/build_audio_cache_v2.py). Bold marks the best value per column.

- **4-Suite Strict Zero-Touch OOD Mean (`[Z4]`):** Equal mean over `ood_commercial_tts` (`n=1,866`: ElevenLabs, HumeAI, Amazon Polly, Luvvoice, Kokoro, Speechify), `ood_dfadd_diffusion` (`n=1,755`), `ood_in_the_wild` (`n=2,000`), and `ood_asvspoof2021_la` (`n=2,000`: PSTN/VoIP telephony codecs) — **100% unseen corpora, speakers, and attacks for Tamarillo**.
- **5-Suite Public Mean (`[5S]`):** Adds `ood_asvspoof5` (`n=2,000`, unseen Eval attacks `A17–A32`; Tamarillo trains on disjoint Train `A01–A08` + Dev `A09–A16`).

### 1. Core 5-Suite Public Benchmark (EER % ↓ and ROC-AUC ↑)

| Model | Params | Shipped ONNX | Commercial TTS [Z] | DFADD Diffusion [Z] | In-The-Wild [Z] | ASVspoof2021 LA [Z] | ASVspoof5 Eval | 4-Suite Zero-Touch [Z4] | 5-Suite Mean [5S] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tamarillo v3 `base` (XLS-R-300M)** | 315.7M | FP32+INT8 | **10.72%** (0.951) | **0.52%** (1.000) | 3.25% (0.991) | 12.65% (0.935) | 16.45% (0.893) | **6.78%** / **0.9692** | 8.72% / 0.9540 |
| Tamarillo v3 `small-en` (HuBERT-B) | 94.6M | FP32+FP16+INT8 | 16.67% (0.913) | 1.54% (0.999) | 7.15% (0.979) | 16.60% (0.911) | 11.45% (0.946) | 10.49% / 0.9504 | 10.68% / 0.9495 |
| Tamarillo v2 `tiny-en` (DistilHuBERT) | 23.7M | FP32+FP16+INT8 | 19.83% (0.891) | 6.49% (0.985) | 8.65% (0.965) | 23.45% (0.846) | 15.25% (0.928) | 14.61% / 0.9216 | 14.74% / 0.9228 |
| Tamarillo v2 `base` (prev) | 315.7M | FP32+FP16+INT8 | 11.74% (0.939) | 0.91% (1.000) | **3.00%** (0.990) | 12.55% (0.934) | 13.60% (0.924) | 7.05% / 0.9659 | **8.36%** / **0.9576** |
| Tamarillo v2 `small-en` (prev) | 94.6M | FP32+FP16+INT8 | 19.29% (0.887) | 1.99% (0.998) | 8.60% (0.968) | 14.40% (0.931) | **9.65%** (0.959) | 11.07% / 0.9461 | 10.79% / 0.9488 |
| `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | 315.7M | None | 18.92% (0.888) | 11.81% (0.947) | 15.05% (0.926) | 2.25% (0.998) | 21.75% (0.841) | 12.01% / 0.9396 | 13.96% / 0.9199 |
| `mo-thecreator/Deepfake-audio-detection` | 94.6M | None | 23.85% (0.834) | 47.21% (0.509) | 10.60% (0.953) | **0.50%** (0.998) | 29.40% (0.756) | 20.54% / 0.8236 | 22.31% / 0.8101 |
| `MelodyMachine/Deepfake-audio-detection-V2` | 94.6M | None | 50.48% (0.487) | 48.42% (0.516) | 55.50% (0.411) | 16.25% (0.855) | 35.60% (0.666) | 42.66% / 0.5673 | 41.25% / 0.5869 |
| Spectral High-Frequency Heuristic | 0.0M | — | 64.95% (0.299) | 52.13% (0.478) | 49.60% (0.516) | 49.15% (0.547) | 43.70% (0.570) | 53.96% / 0.4601 | 51.91% / 0.4820 |

### 2. Streaming Windows (`1.0s`/`2.0s`), Zero-Touch Chinese (`DECRO_zh`), Held-Out `Kokoro-82M` & Fixed `τ=0.50`

| Model | Params | Comm TTS `1.0s` EER ↓ | Comm TTS `2.0s` EER ↓ | ASV2021 LA `1.0s` EER ↓ | Zero-Touch Chinese `DECRO_zh` (EER ↓ / AUC ↑) | Held-Out `Kokoro-2026` (EER ↓ / AUC ↑)* | Comm TTS @0.50 (Rec / Real FPR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tamarillo v3 `base` (XLS-R-300M)** | 315.7M | **13.61%** | **11.52%** | 31.95% | **1.31%** / **0.999** | **9.29%** (0.972) | 21.2% / 0.4% |
| Tamarillo v3 `small-en` (HuBERT-B) | 94.6M | 26.31% | 19.18% | 40.80% | 9.06% / 0.976 | 35.64% (0.686) | 35.0% / 0.6% |
| Tamarillo v2 `tiny-en` (DistilHuBERT) | 23.7M | 23.26% | 21.76% | 28.55% | 5.12% / 0.991 | 32.27% (0.727) | 40.0% / 1.9% |
| Tamarillo v2 `base` (prev) | 315.7M | 15.49% | 12.16% | 36.45% | 2.25% / 0.997 | 15.66% (0.932) | 10.8% / 0.5% |
| Tamarillo v2 `small-en` (prev) | 94.6M | 25.83% | 21.81% | 32.75% | 4.12% / 0.993 | 35.35% (0.695) | 32.3% / 2.1% |
| `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | 315.7M | 26.42% | 22.19% | 16.95% | 2.44% / 0.994 | 37.17% (0.653) | 75.6% / 16.4% |
| `mo-thecreator/Deepfake-audio-detection` | 94.6M | 25.30% | 23.42% | **12.65%** | 29.50% / 0.698 | 36.17% (0.654) | 78.9% / 26.2% |
| `MelodyMachine/Deepfake-audio-detection-V2` | 94.6M | 50.91% | 51.77% | 36.75% | 47.62% / 0.506 | 47.68% (0.514) | 4.9% / 8.8% |
| Spectral High-Frequency Heuristic | 0.0M | — | — | — | 62.62% / 0.331 | 61.69% (0.343) | 98.7% / 99.9% |

*\*Note on `Kokoro-2026`: `hexgrad/Kokoro-82M` (`n=400` unseen synthetic clips) vs. disjoint `LibriSpeech validation` speakers (`n=2,703` in cache). Because `openslr/librispeech_asr` train speakers are included in training, cross-corpus channel differences may influence this split; it is therefore excluded from `[Z4]` and `[5S]` headline aggregates.*

---

## ONNX Parity & Same-Machine 4-Thread x86 CPU Latency (`bs=1`)

Hardware: GCP `a2-highgpu-1g` (Intel Xeon Cascade Lake @ 2.20 GHz, AVX-512, 4 ORT intra-op threads, `bs=1`, median p50 ms over 15 runs). Parity spot-checked against PyTorch FP32 on `n=32` held-out `Commercial TTS` clips spanning `1.0s`, `2.0s`, and `4.0s` (note: `n=32` is a sanity spot-check rather than a full-suite quantized EER evaluation; all EER/AUC metrics in Tables 1–2 were measured on PyTorch FP32). Same-machine incumbent FP32 ONNX baselines (exported locally): `mo-thecreator` **`51.29 ms`** (`1.0s`), `Gustking` **`143.38 ms`** (`1.0s`).

| Artifact | File Size | Parity (`n=32` spot-check: Argmax / Max Δp / Mean Δp) | CPU @ `1.0s` (RTF) | CPU @ `2.0s` (RTF) | CPU @ `4.0s` (RTF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `onnx/model.onnx` (FP32) | 1263.4 MB | 100.0% / `0.00000` / `0.00000` | 148.50 ms (`0.1485`) | 245.68 ms (`0.1228`) | 479.61 ms (`0.1199`) |
| `onnx/model_quantized.onnx` (INT8) | 355.5 MB | 100.0% / `0.00233` / `0.00043` | 76.08 ms (`0.0761`) | 117.59 ms (`0.0588`) | 225.61 ms (`0.0564`) |

---

## v3 Training Recipe & Commercially Permissive Provenance

- **v3 Training Recipe (`base`, `315.7M`):** Fine-tuned canonical `facebook/wav2vec2-xls-r-300m` (`use_weighted_layer_sum=True`, CNN unfrozen at `1.0×` LR, `3×` head/SLS LR) for `5` epochs on `42,971` multilingual clips (`3,200` val; `val_eer = 0.22%`, `val_auc = 1.0000`) with **Focal CE + Alpha-Normalized Asymmetric `OC-Softmax` (`w=0.35`, `α=20`, `m_real=0.90`, `m_fake=0.20`) + `SupCon` (`w=0.15`)**, codec-aware **RawBoost Algo 4 + Telephony**, **35% short-window (`1.0–2.0s`) streaming curriculum**, EMA (`0.996`), and worst-condition (`clean` vs `codec`) validation EER selection. Controlled ablation vs. Audio *Effort*-SVD (`keep_ratio=0.80`, `7.90%` `[Z4]` EER) selected full fine-tuning + `OC-Softmax`/`SupCon` (`6.78%` `[Z4]` EER).
- **Training Corpora (100% Commercially Permissive — matching YAML `datasets`):**
  1. Official **ASVspoof 5 Train/Dev** (`jungjee/asvspoof5`, `ODC-BY`) — speaker- and attack-disjoint from ASVspoof 5 Eval (`A17–A32`).
  2. **CD-ADD** (`SpeechAntiSpoofingBenchmarks/CD-ADD`, `CC-BY-4.0`).
  3. **CVoiceFake (small)** (`SpeechAntiSpoofingBenchmarks/CVoiceFake_small`, `CC-BY-4.0`) — multilingual split (`en, de, fr, it, es, ja, zh`, matching YAML `language` metadata on `base`; `en` and `zh` are formally benchmarked, while `de/fr/it/es/ja` are present in training only and not yet formally evaluated).
  4. **Matched 2025–2026 Voice Clones & Real-Speaker Pairings** ([`Tamarillo/voice-deepfake-codecs-2026`](https://huggingface.co/datasets/Tamarillo/voice-deepfake-codecs-2026), `Apache-2.0`/`MIT`) paired 1:1 with bonafide human speech from `openslr/librispeech_asr` (`CC-BY-4.0`), `edinburghcstr/ami` (`CC-BY-4.0`), and `PolyAI/minds14` (`CC-BY-4.0`), plus `16,000` symmetric real `ffmpeg` PSTN/VoIP codec copies (`mulaw_8k`, `alaw_8k`, `opus_8k/12k/16k`, `g722`, `mp3_32k`, `aac_32k`).
- **Validation Calibration (`n=3,200` speaker-disjoint val):** Val EER = `0.22%`, Val ROC-AUC = `1.0000`, temperature `T = 0.9314`, calibrated ECE = `0.0102`, reference cutoffs `τ_5%FPR = 0.0100`, `τ_1%FPR = 0.0143`.

---

## Honest Limitations & Where Baselines Win

1. **Telephony `ASVspoof2021_LA` vs. ASVspoof2019-Trained Incumbents:** `mo-thecreator` (`0.50%`) and `Gustking` (`2.25%`) win `ASVspoof2021_LA` because they trained on ASVspoof 2019 LA (sharing VCTK speakers and legacy attacks with 2021 LA), whereas `ASVspoof2021_LA` is strictly zero-touch for Tamarillo (and both incumbents degrade sharply on `Commercial TTS`, `DFADD`, `ASVspoof5`, and `Kokoro-2026`).
2. **Tier-Specific Tradeoffs:** While `base` v3 sets new #1 records on `[Z4]` (`6.78%`), `Commercial TTS` (`10.72%`, `71.8%` TPR@5%), `DFADD` (`0.52%`), `DECRO_zh` (`1.31%`), and `Kokoro-2026` (`9.29%`), `ASVspoof5` Eval shifted from v2 `13.60%` -> `16.45%` (`small-en` v2 `9.65%` & `small-en` v3 `11.45%` lead `ASVspoof5`; `base` v3 still beats `Gustking` `21.75%` and `mo-thecreator` `29.40%`), and `base` v2 retains a slight edge on `In-The-Wild` (`3.00%` vs `3.25%`). Additionally, the FP16 ONNX export was withheld on `base` v3 after triggering NaN overflow under XLS-R activations during our strict `n=32` parity gate (use `onnx/model_quantized.onnx` `355.5 MB` INT8 or `onnx/model.onnx` FP32).
3. **Operating Threshold & Edge Cases:** Default `0.50` prioritizes ultra-low real-speaker FPR (`0.4%` on `Commercial TTS`); tune threshold `τ` on target-channel audio when screening high-risk calls. Whole-clip classifiers can miss localized word splicing, `<1.0s` utterances, and heavy musical background mixing.
4. **Language Coverage:** English (5 suites) and zero-touch Mandarin Chinese (`DECRO_zh`) are formally benchmarked; other languages are not yet formally evaluated.

---

## Repository Files

| File | Purpose |
| :--- | :--- |
| `README.md` | Model card, benchmarks, ONNX parity/latency tables, and quickstarts |
| `model.safetensors` | PyTorch weights (315.7M params, canonical `AutoModelForAudioClassification`) |
| `config.json` & `preprocessor_config.json` | Model config (`use_weighted_layer_sum=True`) and 16 kHz feature extractor config |
| `calibration.json` | Validation temperature scaling (`T=0.9314`) and reference FPR thresholds |
| `train_summary.json` & `onnx_bench.json` | Reproducible training history and same-machine ONNX parity/CPU benchmark JSONs |
| `onnx/model.onnx` | FP32 ONNX export (1263.4 MB, 100.0% argmax parity) |
| `onnx/model_quantized.onnx` | Dynamic INT8 MatMul ONNX export (355.5 MB, 76.1 ms / 1s CPU, 100.0% parity) |
| `assets/pareto.svg` | 2-panel Zero-Touch OOD Pareto frontier chart |
| `scripts/*` | Reproducible v3 training, ONNX export, cache builder, and 7-suite evaluation scripts |

## License & Citation

Released under the **Apache-2.0 License** by **Tamarillo**. All base models and training datasets carry commercially permissive licenses (`Apache-2.0`, `MIT`, `ODC-BY`, `CC-BY-4.0`).

```bibtex
@misc{tamarillo_voice_deepfake_guard_v3_2026,
  title        = {Tamarillo Voice Deepfake Guard v3: Apache-2.0 OC-Softmax + SupCon Multi-Layer Audio Forensics},
  author       = {Tamarillo Open-Model Lab},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/Tamarillo/voice-deepfake-guard-base}},
  license      = {Apache-2.0}
}
```
