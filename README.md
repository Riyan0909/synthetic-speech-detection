# Speech Studio

Speech Studio is a Streamlit app for synthetic speech detection. Record in the browser, upload a WAV or FLAC file, or choose a labeled demo. The app displays a live or completed waveform, a Real/Fake result, and an estimated voice type of Male-sounding, Female-sounding, or Unclear.

The app checks for speech before classification and shows feedback for blank recordings, other sounds, and unreadable files. The Benchmarks page shows evaluation results, and History lets you export the results from your session.

## Run locally

Use Python 3.12, Git, and [Git LFS](https://git-lfs.com/). The setup script downloads the deployed Tropa Voice Mini checkpoint from a pinned upstream revision and checks its SHA-256 hash.

On Windows, run these commands in PowerShell.

```powershell
git lfs install
git clone https://github.com/Riyan0909/synthetic-speech-detection.git
cd synthetic-speech-detection
git lfs pull
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe Codes\speech_inference.py download-models
.\.venv\Scripts\python.exe -m streamlit run Codes/streamlit_app.py
```

Open the local URL shown by Streamlit. Allow microphone access in the browser to use Record. For a quick check, select any of the four labeled examples under Demo clips.

## Project files

- [`Codes/streamlit_app.py`](Codes/streamlit_app.py) runs the app. The waveform, views, and styles are in the same folder.
- [`Codes/speech_inference.py`](Codes/speech_inference.py) contains the backend. Start with `predict_recording` and `SpeechDetector` to follow the speech check and the two predictions.
- [`Codes/dataset_exploration.ipynb`](Codes/dataset_exploration.ipynb) contains data exploration and the original two-output log-Mel training experiment.
- [`speech_models/deployed.json`](speech_models/deployed.json) contains the model settings and decision thresholds.

The deployed app uses Tropa Voice Mini for Real/Fake analysis, Silero VAD to check for speech, and an ECAPA-TDNN and Keras ensemble for voice type. Third-party attributions and terms are in [`speech_models/`](speech_models).

The scripts for rerunning the full ASVspoof 5 comparisons are available in the [evaluation version of the project](https://github.com/Riyan0909/synthetic-speech-detection/tree/0013ad5).

## Evaluation

| Task | Short clips | Full recordings |
| --- | --- | --- |
| Real/Fake | 70/80 correct (87.5%) | 27/32 correct (84.4%) |
| Voice type | 139/160 correct (86.9%) | 142/160 correct (88.8%) |

The two classifiers were evaluated on separate samples. Short clips are 2–3-second excerpts. The voice-type benchmark uses the two labeled voice categories. The percentages summarize the test sets. See the [Real/Fake report](speech_models/tropa_benchmark.json) and [voice-type report](speech_models/voice_benchmark.json).

## Training data and demo clips

The repository includes the Keras checkpoint, supporting models, benchmark reports, and four demo clips. To rerun the notebook, download the training, development, and evaluation archives and `ASVspoof5_protocols.tar.gz` from the [official ASVspoof 5 dataset](https://zenodo.org/records/14498691). Keep the protocol TSVs at the project root. Each dataset folder has a guide in GitHub, and the downloaded FLAC files are stored locally in those folders.

| Extracted folder | Project folder | Purpose |
| --- | --- | --- |
| `flac_T` | [ASVspoof 5 - Training Audio](<Dataset/ASVspoof 5 - Training Audio>) | Fit the model. |
| `flac_D` | [ASVspoof 5 - Validation Audio](<Dataset/ASVspoof 5 - Validation Audio>) | Check the model and choose prediction thresholds. |
| `flac_E_eval` | [ASVspoof 5 - Final Evaluation Audio](<Dataset/ASVspoof 5 - Final Evaluation Audio>) | Measure performance after model and threshold selection. |

Run the notebook from the project root or the `Codes/` folder.

The demo excerpts and codec configuration come from ASVspoof 5, copyright 2024 by the ASVspoof 5 organizing committee. The database is distributed under the [Open Data Commons Attribution License 1.0](https://zenodo.org/records/14498691/files/LICENSE.txt?download=1).

| Demo file | Evaluation recording |
| --- | --- |
| `real_male.wav` | `E_0000826601` |
| `real_female.wav` | `E_0000302135` |
| `ai_male.wav` | `E_0000139022` |
| `ai_female.wav` | `E_0000693318` |
