---
license: apache-2.0
base_model:
- wasitaigeneratedcom/ai-voice-detector-small
pipeline_tag: audio-classification
library_name: onnx
tags:
- onnx
- int8
- audio-deepfake-detection
- synthetic-speech-detection
- ai-voice-detector
---

# tropa-voice-mini — ONNX int8

ONNX export with int8 weights of
[wasitaigeneratedcom/ai-voice-detector-small](https://huggingface.co/wasitaigeneratedcom/ai-voice-detector-small)
(tropa-voice-mini by wasitaigenerated.com), revision `4858b4064b1f8530def904e6340d2780ad847160`,
Apache-2.0. Backbone: [facebook/wav2vec2-xls-r-300m](https://huggingface.co/facebook/wav2vec2-xls-r-300m)
(Apache-2.0) with an SLS attention head. All credit for the model and its training goes to the
original authors; this repository only changes the file format so it runs with ONNX Runtime on CPU
without PyTorch.

## Conversion

- `torch.onnx.export`, opset 17, dynamic batch and length.
- `onnxruntime.quantization.quantize_dynamic`, int8 weights, **MatMul only**, per-channel.
  Default dynamic quantization of all ops drifted noticeably; MatMul-only stays close to fp32
  (mean |Δlogit| 0.04 over 638 test windows).
- Size: 357 MB (fp32 original: 1.26 GB).

## Usage

- Input `wav`: float32 `[batch, samples]`, mono, 16 kHz, one window of up to 6 s (96,000 samples).
  The graph normalizes each window itself (zero mean, unit variance).
- Output `logit`: float32 `[batch]`, AI-voice logit for the window.
- Calibrated probability, from the original `serving_head.json`:
  `p = sigmoid(1.4467909565475723 * logit + 1.3162840910986644)`.
  Original thresholds: p ≥ 0.819 (1% false-positive rate), p ≥ 0.961 (0.5%).

```python
import numpy as np, onnxruntime as ort
s = ort.InferenceSession("model_int8.onnx", providers=["CPUExecutionProvider"])
logit = s.run(None, {"wav": window[None].astype(np.float32)})[0][0]
p = 1 / (1 + np.exp(-(1.4467909565475723 * logit + 1.3162840910986644)))
```

## Limitations

Not an independent accuracy claim. Our own small check (98 synthetic clips incl. ElevenLabs v3/v4,
14 real YouTube interviews/lectures) is promising but far too small to establish a false-positive
rate. See the original model card for the authors' benchmarks and limitations.

## License

Apache-2.0, same as the original model (see `LICENSE`).
