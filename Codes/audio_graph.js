const instances = new WeakMap();
const startingSeconds = 8;
const updatesPerSecond = 20;
const historyColumns = startingSeconds * updatesPerSecond;

const workletCode = `
  class SpeechRecorder extends AudioWorkletProcessor {
    constructor() {
      super();
      this.buffer = new Float32Array(2048);
      this.used = 0;
      this.finished = false;
      this.port.onmessage = () => {
        this.finished = true;
        if (this.used) {
          const tail = this.buffer.slice(0, this.used);
          this.port.postMessage(tail, [tail.buffer]);
        }
        this.port.postMessage(null);
      };
    }

    process(inputs) {
      const samples = inputs[0]?.[0];
      if (this.finished || !samples) return true;
      for (const sample of samples) {
        this.buffer[this.used++] = sample;
        if (this.used === this.buffer.length) {
          this.port.postMessage(this.buffer, [this.buffer.buffer]);
          this.buffer = new Float32Array(2048);
          this.used = 0;
        }
      }
      return true;
    }
  }
  registerProcessor("speech-studio-recorder", SpeechRecorder);
`;

function toWav(chunks, sampleRate) {
  const samples = chunks.reduce((total, chunk) => total + chunk.length, 0);
  const wav = new DataView(new ArrayBuffer(44 + samples * 2));
  const writeText = (offset, value) => {
    [...value].forEach((letter, index) => wav.setUint8(offset + index, letter.charCodeAt(0)));
  };
  writeText(0, "RIFF");
  wav.setUint32(4, 36 + samples * 2, true);
  writeText(8, "WAVEfmt ");
  wav.setUint32(16, 16, true);
  wav.setUint16(20, 1, true);
  wav.setUint16(22, 1, true);
  wav.setUint32(24, sampleRate, true);
  wav.setUint32(28, sampleRate * 2, true);
  wav.setUint16(32, 2, true);
  wav.setUint16(34, 16, true);
  writeText(36, "data");
  wav.setUint32(40, samples * 2, true);
  let position = 44;
  for (const chunk of chunks) {
    for (const value of chunk) {
      const sample = Math.max(-1, Math.min(1, value));
      wav.setInt16(position, sample * (sample < 0 ? 32768 : 32767), true);
      position += 2;
    }
  }
  return new Blob([wav], { type: "audio/wav" });
}

function timeLabel(seconds) {
  if (seconds < 60) return `${Number(seconds.toFixed(seconds < 10 ? 1 : 0))}s`;
  const whole = Math.round(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

function paint(view) {
  const { canvas, history, preview, data } = view;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  const left = 5;
  const top = 4;
  const plotWidth = width - 2 * left;
  const plotHeight = height - top - 21;
  const center = top + plotHeight / 2;
  const span = data.capture ? history.seconds : data.duration;
  context.font = "10px system-ui, sans-serif";
  context.strokeStyle = "#b6c2ed25";
  context.fillStyle = "#b9c5e2";
  for (let tick = 0; tick <= 4; tick++) {
    const x = left + plotWidth * tick / 4;
    context.beginPath();
    context.moveTo(x, top);
    context.lineTo(x, top + plotHeight);
    context.stroke();
    context.textAlign = tick === 0 ? "left" : tick === 4 ? "right" : "center";
    context.fillText(timeLabel(span * tick / 4), x, top + plotHeight + 15);
  }
  context.strokeStyle = "#8c84ba78";
  context.beginPath();
  context.moveTo(left, center);
  context.lineTo(left + plotWidth, center);
  context.stroke();

  const peaks = data.capture ? history : preview;
  const visible = data.capture ? history.lastColumn + 1 : Math.ceil(data.columns * (preview?.progress ?? 0));
  if (!visible) return;
  const step = plotWidth / (data.capture ? historyColumns : data.columns);
  const amplitude = plotHeight * 0.47;
  const gradient = context.createLinearGradient(left, center, left + plotWidth, center);
  gradient.addColorStop(0, "#b8a4ff");
  gradient.addColorStop(0.48, "#929ef4");
  gradient.addColorStop(1, "#76e7d2");

  context.beginPath();
  context.moveTo(left, center);
  for (let index = 0; index < visible; index++) {
    context.lineTo(left + (index + 0.5) * step, center - peaks.high[index] * amplitude);
  }
  context.lineTo(left + visible * step, center);
  for (let index = visible - 1; index >= 0; index--) {
    context.lineTo(left + (index + 0.5) * step, center - peaks.low[index] * amplitude);
  }
  context.closePath();
  context.fillStyle = gradient;
  context.strokeStyle = gradient;
  context.lineWidth = 1;
  context.lineJoin = "round";
  context.fill();
  context.stroke();
}

function setup(parentElement) {
  const canvas = parentElement.querySelector("canvas");
  const canvasWindow = canvas.ownerDocument.defaultView;
  const view = {
    canvas,
    controls: parentElement.querySelector(".capture-controls"),
    button: parentElement.querySelector(".capture-button"),
    status: parentElement.querySelector(".capture-status"),
    timer: parentElement.querySelector(".capture-time"),
    panel: parentElement.querySelector(".waveform-panel"),
    title: parentElement.querySelector(".waveform-title"),
    error: parentElement.querySelector(".capture-error"),
    history: { lastColumn: -1, seconds: startingSeconds },
    phase: "idle",
  };
  const resize = new ResizeObserver(() => paint(view));
  resize.observe(canvas);
  view.cleanUp = () => {
    view.disposed = true;
    releaseMicrophone(view);
    cancelAnimationFrame(view.animation);
    clearTimeout(view.finishTimeout);
    resize.disconnect();
    canvasWindow.removeEventListener("pagehide", view.closeMicrophone);
    instances.delete(parentElement);
  };
  view.closeMicrophone = () => releaseMicrophone(view);
  canvasWindow.addEventListener("pagehide", view.closeMicrophone);
  return view;
}

function releaseMicrophone(view) {
  cancelAnimationFrame(view.animation);
  if (view.recorder) view.recorder.port.close();
  view.recorder = null;
  view.stream?.getTracks().forEach(track => {
    track.onended = null;
    track.stop();
  });
  view.stream = null;
  if (view.audioContext && view.audioContext.state !== "closed") {
    view.audioContext.close().catch(() => {});
  }
  view.audioContext = null;
}

function updateControls(view) {
  const recording = view.phase === "recording";
  const busy = view.phase === "requesting" || view.phase === "finishing";
  view.controls.dataset.recording = String(recording);
  view.button.disabled = busy;
  view.button.textContent = recording ? "Stop recording" : view.hasRecording ? "Record again" : "Record";
  view.status.textContent = {
    requesting: "Opening microphone…",
    recording: "Recording",
    finishing: "Preparing recording…",
    idle: view.hasRecording ? "Recording ready" : "Ready",
  }[view.phase];
  view.panel.hidden = view.hasRecording && view.phase === "idle";
}

function expandTimeAxis(history, elapsed) {
  while (elapsed >= history.seconds) {
    const low = new Float32Array(historyColumns);
    const high = new Float32Array(historyColumns);
    for (let index = 0; index < historyColumns / 2; index++) {
      low[index] = Math.min(history.low[2 * index], history.low[2 * index + 1]);
      high[index] = Math.max(history.high[2 * index], history.high[2 * index + 1]);
    }
    history.low = low;
    history.high = high;
    history.lastColumn = Math.floor(history.lastColumn / 2);
    history.seconds *= 2;
  }
}

function trackWaveform(view) {
  if (view.phase !== "recording") return;
  const seconds = view.audioContext.currentTime - view.recordingStart;
  const tick = Math.floor(seconds * updatesPerSecond);
  if (tick > view.history.lastTick) {
    expandTimeAxis(view.history, seconds);
    const column = Math.floor(seconds * historyColumns / view.history.seconds);
    view.analyser.getFloatTimeDomainData(view.samples);
    let low = 0;
    let high = 0;
    for (const sample of view.samples) {
      low = Math.min(low, sample);
      high = Math.max(high, sample);
    }
    view.history.low[column] = Math.min(view.history.low[column], Math.max(-1, low));
    view.history.high[column] = Math.max(view.history.high[column], Math.min(1, high));
    view.history.lastColumn = column;
    view.history.lastTick = tick;
    view.timer.textContent = `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
    paint(view);
  }
  view.animation = requestAnimationFrame(() => trackWaveform(view));
}

function showError(view, message) {
  clearTimeout(view.finishTimeout);
  releaseMicrophone(view);
  view.chunks = [];
  view.phase = "idle";
  view.error.textContent = message;
  view.error.hidden = false;
  updateControls(view);
}

function sendRecording(view) {
  clearTimeout(view.finishTimeout);
  const rate = view.audioContext.sampleRate;
  releaseMicrophone(view);
  if (!view.chunks.length) {
    showError(view, "No audio was recorded. Check your microphone and try again.");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    if (view.disposed) return;
    view.hasRecording = true;
    view.phase = "idle";
    updateControls(view);
    view.setStateValue("wav", reader.result.split(",", 2)[1]);
  };
  reader.onerror = () => showError(view, "The recording could not be read. Try recording again.");
  reader.readAsDataURL(toWav(view.chunks, rate));
  view.chunks = [];
}

function stopRecording(view) {
  if (view.phase !== "recording") return;
  view.phase = "finishing";
  updateControls(view);
  view.recorder.port.postMessage("finish");
  view.finishTimeout = setTimeout(() => {
    showError(view, "The microphone stopped responding. Try recording again.");
  }, 3000);
}

async function startRecording(view) {
  if (view.phase !== "idle") return;
  view.error.hidden = true;
  const AudioContextType = window.AudioContext || window.webkitAudioContext;
  if (!navigator.mediaDevices?.getUserMedia || !AudioContextType || !window.AudioWorkletNode) {
    showError(view, "Live recording needs microphone support on localhost or HTTPS. You can also upload a clip.");
    return;
  }
  view.phase = "requesting";
  updateControls(view);
  try {
    try {
      view.audioContext = new AudioContextType({ sampleRate: view.data.sample_rate });
    } catch (error) {
      if (error.name !== "NotSupportedError") throw error;
      view.audioContext = new AudioContextType();
    }
    const context = view.audioContext;
    const resume = context.resume();
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    if (view.disposed) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    view.stream = stream;
    await resume;
    const moduleUrl = URL.createObjectURL(new Blob([workletCode], { type: "text/javascript" }));
    try {
      await context.audioWorklet.addModule(moduleUrl);
    } finally {
      URL.revokeObjectURL(moduleUrl);
    }
    if (view.disposed) return;
    view.chunks = [];
    view.recorder = new AudioWorkletNode(context, "speech-studio-recorder", { channelCount: 1 });
    view.recorder.port.onmessage = ({ data }) => {
      if (data === null && view.phase === "finishing") sendRecording(view);
      else if (data) view.chunks.push(data);
    };
    view.analyser = context.createAnalyser();
    view.analyser.fftSize = context.sampleRate > 32000 ? 4096 : 2048;
    view.samples = new Float32Array(view.analyser.fftSize);
    const source = context.createMediaStreamSource(stream);
    const mute = context.createGain();
    mute.gain.value = 0;
    source.connect(view.analyser).connect(view.recorder).connect(mute).connect(context.destination);
    stream.getAudioTracks()[0].onended = () => stopRecording(view);
    view.history = {
      lastColumn: -1, lastTick: -1, seconds: startingSeconds,
      low: new Float32Array(historyColumns), high: new Float32Array(historyColumns),
    };
    view.recordingStart = context.currentTime;
    const previous = view.hasRecording;
    view.hasRecording = false;
    view.phase = "recording";
    updateControls(view);
    if (previous) view.setStateValue("wav", null);
    trackWaveform(view);
  } catch (error) {
    if (view.disposed) return;
    const message = error.name === "NotAllowedError"
      ? "Microphone permission was denied. Allow access in your browser or upload a clip."
      : "Could not start the microphone. Check your input device or upload a clip.";
    showError(view, message);
  }
}

function showPreview(view) {
  const { data } = view;
  if (view.preview?.id === data.clip_id) return;
  cancelAnimationFrame(view.animation);
  const levels = Int8Array.from(atob(data.levels), value => value.charCodeAt(0));
  const low = new Float32Array(data.columns);
  const high = new Float32Array(data.columns);
  for (let x = 0; x < data.columns; x++) {
    low[x] = Math.min(0, levels[2 * x] / 127);
    high[x] = Math.max(0, levels[2 * x + 1] / 127);
  }
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  view.preview = { id: data.clip_id, low, high, progress: reduceMotion ? 1 : 0 };
  const start = performance.now();
  const reveal = time => {
    view.preview.progress = reduceMotion ? 1 : Math.min(1, (time - start) / 620);
    paint(view);
    if (view.preview.progress < 1) view.animation = requestAnimationFrame(reveal);
  };
  view.animation = requestAnimationFrame(reveal);
}

export default function ({ data, parentElement, setStateValue }) {
  let view = instances.get(parentElement);
  if (!view) {
    view = setup(parentElement);
    instances.set(parentElement, view);
  }
  view.data = data;
  view.setStateValue = setStateValue;
  view.controls.hidden = !data.capture;
  if (data.capture) {
    view.title.textContent = "Live waveform";
    if (view.phase === "idle") view.hasRecording = data.has_recording;
    view.button.onclick = () => view.phase === "recording" ? stopRecording(view) : startRecording(view);
    updateControls(view);
    paint(view);
  } else {
    showPreview(view);
  }
  return view.cleanUp;
}
