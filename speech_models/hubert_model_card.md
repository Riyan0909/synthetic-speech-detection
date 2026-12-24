---
license: apache-2.0
language:
  - en
base_model: facebook/hubert-base-ls960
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
  - hubert
  - onnx
  - voice-deepfake
  - deepfake-detection
  - tamarillo
  - audio-deepfake
  - deepfake-audio
  - deepfake
model-index:
  - name: Tamarillo/voice-deepfake-guard-small-en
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
            value: 16.67
          - type: roc_auc
            name: Commercial TTS ROC-AUC
            value: 0.9125
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: dfadd-diffusion
          name: OOD DFADD Diffusion (Zero-Touch)
        metrics:
          - type: eer
            name: DFADD EER
            value: 1.54
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: in-the-wild
          name: OOD In-The-Wild (Zero-Touch)
        metrics:
          - type: eer
            name: In-The-Wild EER
            value: 7.15
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: asvspoof2021-la
          name: OOD ASVspoof2021 LA (Zero-Touch)
        metrics:
          - type: eer
            name: ASVspoof2021 LA EER
            value: 16.6
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: jungjee/asvspoof5
          name: OOD ASVspoof5 Eval
        metrics:
          - type: eer
            name: ASVspoof5 EER
            value: 11.45
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: decro-zh
          name: OOD DECRO Chinese (Zero-Touch)
        metrics:
          - type: eer
            name: DECRO_zh EER
            value: 9.06
      - task:
          type: audio-classification
          name: Audio Deepfake Detection
        dataset:
          type: Tamarillo/voice-deepfake-codecs-2026
          name: Held-Out Kokoro-2026 (Cross-Generator)
        metrics:
          - type: eer
            name: Kokoro-2026 EER
            value: 35.64
---

# Tamarillo/voice-deepfake-guard-small-en

**v3 OC-Softmax + Distilled Fast CPU HuBERT-Base Tier (94.6M, EN)** — an **Apache-2.0**, `OC-Softmax` + `SupCon` hardened, multi-layer acoustic forensics audio deepfake detector (`13 fused states (CNN + 12 transformer layers)`, native `use_weighted_layer_sum=True`, zero `trust_remote_code`) designed as a **1-line drop-in replacement** (`id2label = {0: "fake", 1: "real"}`) for `mo-thecreator/Deepfake-audio-detection` and `MelodyMachine/Deepfake-audio-detection-V2` in Hugging Face `audio-classification` pipelines, real-time CPU voice-agent gateways, and GPU inference microservices.

### v3 Key Highlights
- **New `small-en` Records on BOTH `[Z4]` (`10.49%` EER / `0.9504` AUC vs. v2 `11.07%` / `0.9461` — beating `3.3×` larger `Gustking` `12.01%`!) AND `[5S]` (`10.68%` EER / `0.9495` AUC vs. v2 `10.79%` & `Gustking` `13.96%`)!**
- **Distilled from Flagship `base` v3 + `OC-Softmax` + `SupCon`:** Cuts `OOD Commercial TTS` EER by **`-2.63pp`** (`19.29% -> 16.67%`, `0.9125` AUC, `35.0%` recall at `0.6%` real FPR), cuts `In-The-Wild` EER by **`-1.45pp`** (`8.60% -> 7.15%`, `72.6%` recall@0.50), and cuts `DFADD` to **`1.54%` (`0.9991` AUC)**!
- **All 3/3 `100.0%`-Argmax-Parity ONNX Exports (`FP32` + `FP16` + `INT8`):** Ships **`122.2 MB` INT8** (`max Δp = 0.00043`, **`35.6 ms` / 1s** — `1.44×` faster than `mo-thecreator` `51.3 ms` and `28×` faster than real-time!) plus **`189.4 MB` FP16** (`max Δp = 0.00003`).

![Strict Zero-Touch OOD Pareto Frontier](assets/pareto.svg)

---

## Model Family & Recommended Tier

- **Interactive Browser WASM Demo:** [`Tamarillo/voice-deepfake-guard-demo`](https://huggingface.co/spaces/Tamarillo/voice-deepfake-guard-demo) (100% client-side microphone & audio-drop inference running `tiny-en` v2 locally).
- **Companion Open Apache-2.0 Corpus:** [`Tamarillo/voice-deepfake-codecs-2026`](https://huggingface.co/datasets/Tamarillo/voice-deepfake-codecs-2026) (`3,770` matched 2025–2026 zero-shot clones/VC + 9 clean/PSTN/VoIP `ffmpeg` codecs + balanced held-out cross-generator `Kokoro-82M` OOD test split).

| Model | Backbone | Params | Scope | 4-Suite Zero-Touch [Z4] (EER ↓ / AUC ↑) | 5-Suite Mean [5S] (EER ↓ / AUC ↑) | CPU INT8 @ 1.0s | Shipped ONNX |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [`Tamarillo/voice-deepfake-guard-tiny-en`](https://huggingface.co/Tamarillo/voice-deepfake-guard-tiny-en) (v2) | `ntu-spml/distilhubert` | 23.7M | English | 14.61% / 0.9216 | 14.74% / 0.9228 | 23.0 ms (INT8) | 50.6 MB (INT8) / 47.5 MB (FP16) |
| [`Tamarillo/voice-deepfake-guard-small-en`](https://huggingface.co/Tamarillo/voice-deepfake-guard-small-en) (v3) *(this repo)* | `facebook/hubert-base-ls960` | 94.6M | English | 10.49% / 0.9504 | 10.68% / 0.9495 | 35.6 ms (INT8) | 122.2 MB (INT8) / 189.4 MB (FP16) |
| [`Tamarillo/voice-deepfake-guard-base`](https://huggingface.co/Tamarillo/voice-deepfake-guard-base) (v3) | `facebook/wav2vec2-xls-r-300m` | 315.7M | Multilingual | 6.78% / 0.9692 | 8.72% / 0.9540 | 76.1 ms (INT8) | 355.5 MB (INT8) / 1263.4 MB (FP32) |

---

## 30-Second Quickstart (Exact 1-Line `transformers` Drop-In)

> **Operating-Point Note:** Default `0.50` argmax yields `0.6%` real-speaker FPR / `35.0%` fake recall on clean `Commercial TTS`, `0.1%` real FPR / `91.9%` fake recall on `DFADD`, and `1.0%` real FPR / `72.6%` fake recall on `In-The-Wild`. `pipeline()` returns uncalibrated softmax scores; optional validation temperature `T = 1.5206` is saved in [`calibration.json`](calibration.json). Calibrate your threshold on target-channel audio when screening high-risk calls.

```bash
pip install transformers torch numpy  # add librosa soundfile to load .wav/.mp3/.flac files
```

```python
import numpy as np
from transformers import pipeline

detector = pipeline("audio-classification", model="Tamarillo/voice-deepfake-guard-small-en")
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

repo_id = "Tamarillo/voice-deepfake-guard-small-en"
fe = AutoFeatureExtractor.from_pretrained(repo_id)
model = AutoModelForAudioClassification.from_pretrained(repo_id).eval()

wav = np.zeros(2 * 16000, dtype=np.float32)
inputs = fe(wav, sampling_rate=16000, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits[0]
    raw_probs = torch.softmax(logits, dim=-1)
    cal_probs = torch.softmax(logits / 1.5206, dim=-1)

p_fake = float(cal_probs[0])
verdict = "FAKE" if p_fake >= 0.20 else "REAL"  # lower cutoff for commercial-TTS recall; 0.50 for ultra-low real FPR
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

repo_id = "Tamarillo/voice-deepfake-guard-small-en"
onnx_path = hf_hub_download(repo_id=repo_id, filename="onnx/model_quantized.onnx")  # 122.2 MB INT8 (35.6 ms / 1s audio); also onnx/model_fp16.onnx (189.4 MB) & onnx/model.onnx (378.6 MB)
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

wav = np.zeros(2 * 16000, dtype=np.float32)
wav = (wav - wav.mean()) / np.sqrt(np.var(wav) + 1e-7)  # matches Wav2Vec2FeatureExtractor
logits = sess.run(None, {"input_values": wav[None, :].astype(np.float32)})[0][0]
scaled = logits / 1.5206
ex = np.exp(scaled - scaled.max())
probs = ex / ex.sum()
print(f"cal P(fake)={probs[0]:.4f} | cal P(real)={probs[1]:.4f}")
```

> **Deployment note:** `small-en` v3 ships all 3 `100.0%`-parity ONNX variants (`122.2 MB` INT8 at `35.6 ms` / 1s, `189.4 MB` FP16, `378.6 MB` FP32). For `<50 MB` browser WASM (`47.5 MB` FP16 / `50.6 MB` INT8), use [`Tamarillo/voice-deepfake-guard-tiny-en`](https://huggingface.co/Tamarillo/voice-deepfake-guard-tiny-en). For `#1` overall multilingual forensics (`6.78%` `[Z4]` EER), use [`Tamarillo/voice-deepfake-guard-base`](https://huggingface.co/Tamarillo/voice-deepfake-guard-base).

---

## Benchmarks (Identical NVIDIA A100-SXM4-40GB Evaluation)

All models were evaluated head-to-head on **identical frozen 16 kHz untrimmed audio clips** (`4.0s` max window, zero silence trimming). Reproducible v3 scripts are bundled in this repo: [`scripts/train_audio_v3_effort.py`](scripts/train_audio_v3_effort.py), [`scripts/export_audio_onnx_v2.py`](scripts/export_audio_onnx_v2.py), [`scripts/eval_audio_v2.py`](scripts/eval_audio_v2.py), and [`scripts/build_audio_cache_v2.py`](scripts/build_audio_cache_v2.py). Bold marks the best value per column.

- **4-Suite Strict Zero-Touch OOD Mean (`[Z4]`):** Equal mean over `ood_commercial_tts` (`n=1,866`: ElevenLabs, HumeAI, Amazon Polly, Luvvoice, Kokoro, Speechify), `ood_dfadd_diffusion` (`n=1,755`), `ood_in_the_wild` (`n=2,000`), and `ood_asvspoof2021_la` (`n=2,000`: PSTN/VoIP telephony codecs) — **100% unseen corpora, speakers, and attacks for Tamarillo**.
- **5-Suite Public Mean (`[5S]`):** Adds `ood_asvspoof5` (`n=2,000`, unseen Eval attacks `A17–A32`; Tamarillo trains on disjoint Train `A01–A08` + Dev `A09–A16`).

### 1. Core 5-Suite Public Benchmark (EER % ↓ and ROC-AUC ↑)

| Model | Params | Shipped ONNX | Commercial TTS [Z] | DFADD Diffusion [Z] | In-The-Wild [Z] | ASVspoof2021 LA [Z] | ASVspoof5 Eval | 4-Suite Zero-Touch [Z4] | 5-Suite Mean [5S] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tamarillo v3 `base` (XLS-R-300M) | 315.7M | FP32+INT8 | **10.72%** (0.951) | **0.52%** (1.000) | 3.25% (0.991) | 12.65% (0.935) | 16.45% (0.893) | **6.78%** / **0.9692** | 8.72% / 0.9540 |
| **Tamarillo v3 `small-en` (HuBERT-B)** | 94.6M | FP32+FP16+INT8 | 16.67% (0.913) | 1.54% (0.999) | 7.15% (0.979) | 16.60% (0.911) | 11.45% (0.946) | 10.49% / 0.9504 | 10.68% / 0.9495 |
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
| Tamarillo v3 `base` (XLS-R-300M) | 315.7M | **13.61%** | **11.52%** | 31.95% | **1.31%** / **0.999** | **9.29%** (0.972) | 21.2% / 0.4% |
| **Tamarillo v3 `small-en` (HuBERT-B)** | 94.6M | 26.31% | 19.18% | 40.80% | 9.06% / 0.976 | 35.64% (0.686) | 35.0% / 0.6% |
| Tamarillo v2 `tiny-en` (DistilHuBERT) | 23.7M | 23.26% | 21.76% | 28.55% | 5.12% / 0.991 | 32.27% (0.727) | 40.0% / 1.9% |
| Tamarillo v2 `base` (prev) | 315.7M | 15.49% | 12.16% | 36.45% | 2.25% / 0.997 | 15.66% (0.932) | 10.8% / 0.5% |
| Tamarillo v2 `small-en` (prev) | 94.6M | 25.83% | 21.81% | 32.75% | 4.12% / 0.993 | 35.35% (0.695) | 32.3% / 2.1% |
| `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | 315.7M | 26.42% | 22.19% | 16.95% | 2.44% / 0.994 | 37.17% (0.653) | 75.6% / 16.4% |
| `mo-thecreator/Deepfake-audio-detection` | 94.6M | 25.30% | 23.42% | **12.65%** | 29.50% / 0.698 | 36.17% (0.654) | 78.9% / 26.2% |
| `MelodyMachine/Deepfake-audio-detection-V2` | 94.6M | 50.91% | 51.77% | 36.75% | 47.62% / 0.506 | 47.68% (0.514) | 4.9% / 8.8% |
| Spectral High-Frequency Heuristic | 0.0M | — | — | — | 62.62% / 0.331 | 61.69% (0.343) | 98.7% / 99.9% |

*\*Note on `Kokoro-2026`: `hexgrad/Kokoro-82M` (`n=400` unseen synthetic clips) vs. disjoint `LibriSpeech validation` speakers (`n=2,703` in cache). Excluded from `[Z4]` and `[5S]` headline aggregates.*

---

## ONNX Parity & Same-Machine 4-Thread x86 CPU Latency (`bs=1`)

Hardware: GCP `a2-highgpu-1g` (Intel Xeon Cascade Lake @ 2.20 GHz, AVX-512, 4 ORT intra-op threads, `bs=1`, median p50 ms over 15 runs). Parity verified against PyTorch FP32 on `n=32` held-out `Commercial TTS` clips spanning `1.0s`, `2.0s`, and `4.0s`. Same-machine incumbent FP32 ONNX baselines (exported locally): `mo-thecreator` **`51.29 ms`** (`1.0s`), `Gustking` **`143.38 ms`** (`1.0s`).

| Artifact | File Size | Parity (`n=32`: Argmax / Max Δp / Mean Δp) | CPU @ `1.0s` (RTF) | CPU @ `2.0s` (RTF) | CPU @ `4.0s` (RTF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `onnx/model.onnx` (FP32) | 378.6 MB | 100.0% / `0.00000` / `0.00000` | 51.31 ms (`0.0513`) | 90.13 ms (`0.0451`) | 167.84 ms (`0.0420`) |
| `onnx/model_fp16.onnx` (FP16) | 189.4 MB | 100.0% / `0.00003` / `0.00000` | 55.29 ms (`0.0553`) | 96.67 ms (`0.0483`) | 181.20 ms (`0.0453`) |
| `onnx/model_quantized.onnx` (INT8) | 122.2 MB | 100.0% / `0.00043` / `0.00017` | 35.62 ms (`0.0356`) | 61.76 ms (`0.0309`) | 117.27 ms (`0.0293`) |

---

## v3 Training Recipe & Commercially Permissive Provenance

- **v3 Training Recipe (`small-en`, `94.6M`):** Distilled canonical `facebook/hubert-base-ls960` (`use_weighted_layer_sum=True`, CNN unfrozen) from flagship `Tamarillo/voice-deepfake-guard-base` v3 (`bf16` online Logit-KD `w=0.40, T=2.0`) + **Focal CE + Alpha-Normalized Asymmetric `OC-Softmax` (`w=0.35`, `m_real=0.90`, `m_fake=0.20`) + `SupCon` (`w=0.15`)** for `5` epochs on `37,690` English clips (`2,826` val; `val_eer = 1.99%`, `val_auc = 0.9982`) with codec-aware RawBoost 4 + Telephony, 35% short-window streaming curriculum, and worst-condition validation selection.
- **Training Corpora (100% Commercially Permissive):** Official ASVspoof 5 Train/Dev (`ODC-BY`), CD-ADD (`CC-BY-4.0`), CVoiceFake small (`CC-BY-4.0`), and [`Tamarillo/voice-deepfake-codecs-2026`](https://huggingface.co/datasets/Tamarillo/voice-deepfake-codecs-2026) (`Apache-2.0`/`MIT`/`CC-BY-4.0`) with `16,000` symmetric real `ffmpeg` PSTN/VoIP codec copies (`mulaw_8k`, `alaw_8k`, `opus_8k/12k/16k`, `g722`, `mp3_32k`, `aac_32k`).
- **Validation Calibration (`n=2,826` speaker-disjoint val):** Val EER = `1.99%`, Val ROC-AUC = `0.9982`, temperature `T = 1.5206`, calibrated ECE = `0.0308`, reference cutoffs `τ_5%FPR = 0.0554`, `τ_1%FPR = 0.2646`.

---

## Honest Limitations & Where Baselines Win

1. **Telephony `ASVspoof2021_LA` vs. ASVspoof2019-Trained Incumbents:** `mo-thecreator` (`0.50%`) and `Gustking` (`2.25%`) win `ASVspoof2021_LA` because they trained on ASVspoof 2019 LA (sharing VCTK speakers and legacy attacks with 2021 LA), whereas `ASVspoof2021_LA` is strictly zero-touch for Tamarillo (and both incumbents degrade sharply on `Commercial TTS`, `DFADD`, `ASVspoof5`, and `Kokoro-2026`).
2. **Tier-Specific Tradeoffs:** While `small-en` v3 improves over `small-en` v2 on `[Z4]` (`11.07% -> 10.49%`), `[5S]` (`10.79% -> 10.68%`), `Commercial TTS` (`-2.62pp`), `In-The-Wild` (`-1.45pp`), and `DFADD` (`-0.45pp`), `small-en` v2 retains lower EER on `ASVspoof5` (`9.65%` vs `11.45%`), `ASVspoof2021_LA` (`14.40%` vs `16.60%`), and out-of-scope Mandarin `DECRO_zh` (`4.12%` vs `9.06%`; use multilingual `base` v3 `1.31%` for non-English audio).
3. **Operating Threshold & Edge Cases:** Default `0.50` prioritizes ultra-low real-speaker FPR (`0.6%` on `Commercial TTS`); tune threshold `τ` on target-channel audio when screening high-risk calls. Whole-clip classifiers can miss localized word splicing, `<1.0s` utterances, and heavy musical background mixing.
4. **Language Coverage:** English (5 suites) and zero-touch Mandarin Chinese (`DECRO_zh`) are formally benchmarked; other languages are not yet formally evaluated.

---

## Repository Files

| File | Purpose |
| :--- | :--- |
| `README.md` | Model card, benchmarks, ONNX parity/latency tables, and quickstarts |
| `model.safetensors` | PyTorch weights (94.6M params, canonical `AutoModelForAudioClassification`) |
| `config.json` & `preprocessor_config.json` | Model config (`use_weighted_layer_sum=True`) and 16 kHz feature extractor config |
| `calibration.json` | Validation temperature scaling (`T=1.5206`) and reference FPR thresholds |
| `train_summary.json` & `onnx_bench.json` | Reproducible training history and same-machine ONNX parity/CPU benchmark JSONs |
| `onnx/model.onnx` | FP32 ONNX export (378.6 MB, 100.0% argmax parity) |
| `onnx/model_fp16.onnx` | FP16 ONNX export (189.4 MB, 100.0% argmax parity) |
| `onnx/model_quantized.onnx` | Dynamic INT8 MatMul ONNX export (122.2 MB, 35.6 ms / 1s CPU, 100.0% parity) |
| `assets/pareto.svg` | 2-panel Zero-Touch OOD Pareto frontier chart |
| `scripts/*` | Reproducible v3 training, ONNX export, cache builder, and 7-suite evaluation scripts |

## License & Citation

Released under the **Apache-2.0 License** by **Tamarillo**. All base models and training datasets carry commercially permissive licenses (`Apache-2.0`, `MIT`, `ODC-BY`, `CC-BY-4.0`).

```bibtex
@misc{tamarillo_voice_deepfake_guard_v3_2026,
  title        = {Tamarillo Voice Deepfake Guard v3: Apache-2.0 OC-Softmax + SupCon Multi-Layer Audio Forensics},
  author       = {Tamarillo Open-Model Lab},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/Tamarillo/voice-deepfake-guard-small-en}},
  license      = {Apache-2.0}
}
```
