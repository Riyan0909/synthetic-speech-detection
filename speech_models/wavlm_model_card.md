---
license: cc-by-sa-4.0
library_name: onnx
pipeline_tag: audio-classification
base_model: microsoft/wavlm-base-plus
tags: [audio-deepfake-detection, voice-clone-detection, anti-spoofing, onnx, gpttrace]
---

# GPTTrace voice-clone detector: WavLM-base-plus v3 (int8 ONNX)

This model detects synthetic (cloned or TTS) speech. It is the neural voice
check on [gpttrace.com](https://gpttrace.com/ai-voice-detector/) and runs in
the browser.

- **Base:** [microsoft/wavlm-base-plus](https://huggingface.co/microsoft/wavlm-base-plus) (MIT)
- **Fine-tuned on:**
  - ASVspoof 2019 LA (ODC-By)
  - WaveFake (CC BY-SA 4.0)
  - LJSpeech (public domain)

  Training adds codec augmentation (ffmpeg MP3/Opus/AAC round-trips).
- **Licence:** CC BY-SA 4.0, because of the WaveFake share-alike terms.
- **File:** `onnx/model_quantized.onnx`, int8 on MatMul only, 122 MB. Quantising
  the convolutional feature encoder too broke the model (EER 5.7% → 29%).

## Measured results (EER, lower is better)

| Test set | This model | Reference |
|---|---|---|
| In-the-Wild (6k-clip sample) | **5.8%** | XLSR-SLS reports 7.46% |
| ASVspoof 2021 DF | 4.2% | XLSR-SLS reports 3.93% |
| ASVspoof 2019 LA eval | 1.9% | |

## Input

- 16 kHz mono float32, in windows of 64,000 samples (4 s).
- Each window is normalised to zero mean and unit variance.
- Clips shorter than one window are repeat-padded.
- GPTTrace averages the logit (AI minus human) over up to 4 evenly spaced windows.

Training and evaluation code: [github.com/andrewnakas/gpttrace](https://github.com/andrewnakas/gpttrace) (`eval/`).
