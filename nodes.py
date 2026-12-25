"""LoRA Score: face and voice similarity as a ComfyUI node."""
from pathlib import Path
from urllib.request import urlretrieve
import sys
import textwrap
import time

import cv2
import numpy as np
import torch
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

try:
    import folder_paths  # provided by ComfyUI
    CACHE = Path(folder_paths.models_dir) / "lora_score"
except ImportError:
    CACHE = Path(__file__).resolve().parent / "models"

ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
RATE = 16000

# name: (detector threshold, min face px)
FACE_METHODS = {
    "SFace (standard)": (0.7, 24),
    "SFace (relaxed)": (0.45, 12),
}

# Default face line: OpenCV's published SFace cosine threshold
SAME_PERSON = 0.363
# Voice equivalent, measured for this model on a small set of clean recordings
SAME_VOICE = 0.45
VOICE_MODEL = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
MAX_VOICE_WINDOWS = 200
# Graph text size in points (matplotlib's usual size is 10)
FONT_SIZE = 20


def log(message):
    print(f"[LoRA Score] {message}", flush=True)


def model(base, name):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name.rsplit("/", 1)[-1]
    if not path.exists():
        temp = path.with_suffix(".part")
        log(f"Downloading {path.name} (first run only)")
        urlretrieve(base + name, temp)
        if temp.stat().st_size < 10000:
            temp.unlink()
            raise RuntimeError("Incomplete model download. Run the node again to retry.")
        temp.replace(path)
    return str(path)


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32).ravel()
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


# ---------------------------------------------------------------------------
# Progress (ComfyUI node bar + console)
# ---------------------------------------------------------------------------

class Progress:
    def __init__(self, total):
        self.total, self.done = total, 0
        try:
            from comfy.utils import ProgressBar
            self.node_bar = ProgressBar(total)
        except ImportError:
            self.node_bar = None
        try:
            from tqdm import tqdm
            self.console = tqdm(total=total, desc="LoRA Score", unit="step")
        except ImportError:
            self.console = None

    def to(self, value, label=None):
        try:  # lets ComfyUI's Cancel button stop the node
            from comfy import model_management
            model_management.throw_exception_if_processing_interrupted()
        except ImportError:
            pass
        value = min(self.total, max(self.done, int(value)))
        if self.console is not None:
            if label:
                self.console.set_postfix_str(label, refresh=False)
            self.console.update(value - self.done)
        if self.node_bar is not None:
            self.node_bar.update_absolute(value, self.total)
        self.done = value

    def step(self, label=None):
        self.to(self.done + 1, label)

    def close(self):
        if self.console is not None:
            self.console.close()


# ---------------------------------------------------------------------------
# Face models on the GPU, through ONNX Runtime
# ---------------------------------------------------------------------------

_SESSIONS = {}  # (model path, device) -> session, reused between runs


def _session(path, device):
    key = (path, device)
    if key in _SESSIONS:
        return _SESSIONS[key]
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError(
            "onnxruntime is not installed. NVIDIA: pip install onnxruntime-gpu. "
            "AMD/Intel on Windows: pip install onnxruntime-directml.") from error
    providers = []
    if device == "auto":
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # use the CUDA libraries that ship with torch
        index = getattr(getattr(torch, "cuda", None), "current_device", lambda: 0)
        available = ort.get_available_providers()
        for name in ("CUDAExecutionProvider", "ROCMExecutionProvider",
                     "MIGraphXExecutionProvider", "DmlExecutionProvider"):
            if name in available:
                options = {}
                if name == "CUDAExecutionProvider":
                    # The default "EXHAUSTIVE" search re-tunes for every new
                    # input length, which is very slow for audio
                    options = {"cudnn_conv_algo_search": "HEURISTIC"}
                    if torch.cuda.is_available():
                        options["device_id"] = index()
                providers.append((name, options))
    providers.append("CPUExecutionProvider")
    settings = ort.SessionOptions()
    settings.log_severity_level = 3
    if any(isinstance(p, tuple) and p[0] == "DmlExecutionProvider" for p in providers):
        settings.enable_mem_pattern = False
    _SESSIONS[key] = ort.InferenceSession(path, settings, providers=providers)
    return _SESSIONS[key]


class Detector:
    """YuNet with the same detect() result as cv2.FaceDetectorYN."""
    SIZE = 640  # the ONNX model has a fixed 640 x 640 input

    def __init__(self, session, threshold):
        self.session, self.threshold = session, threshold
        self.names = [o.name for o in session.get_outputs()]

    def detect(self, image):
        h, w = image.shape[:2]
        scale = min(1.0, self.SIZE / max(h, w))
        if scale < 1:
            image = cv2.resize(image, (round(w * scale), round(h * scale)))
        canvas = np.zeros((self.SIZE, self.SIZE, 3), np.float32)
        canvas[:image.shape[0], :image.shape[1]] = image
        blob = canvas.transpose(2, 0, 1)[None]
        out = dict(zip(self.names, self.session.run(None, {"input": blob})))

        rows = []
        for stride in (8, 16, 32):
            cells = self.SIZE // stride
            score = np.sqrt(np.clip(out[f"cls_{stride}"][0, :, 0], 0, 1) *
                            np.clip(out[f"obj_{stride}"][0, :, 0], 0, 1))
            keep = np.flatnonzero(score >= self.threshold)
            if not keep.size:
                continue
            cell = np.stack([keep % cells, keep // cells], axis=1)
            box = out[f"bbox_{stride}"][0, keep]
            size = np.exp(box[:, 2:4]) * stride
            corner = (cell + box[:, :2]) * stride - size / 2
            points = (out[f"kps_{stride}"][0, keep].reshape(-1, 5, 2)
                      + cell[:, None]) * stride
            rows.append(np.column_stack(
                [corner, size, points.reshape(-1, 10), score[keep]]))
        if not rows:
            return 0, None
        faces = np.concatenate(rows).astype(np.float32)
        chosen = cv2.dnn.NMSBoxes(faces[:, :4].tolist(), faces[:, 14].tolist(),
                                  self.threshold, 0.3)
        faces = faces[np.asarray(chosen).ravel()]
        faces[:, :14] /= scale
        return 1, faces


def _detect_faces(detector, image, min_side):
    """Return the largest YuNet face row in original image coords, or None."""
    h, w = image.shape[:2]
    for long_side, padding in ((640, 0), (320, 0), (640, 0.5), (160, 0)):
        scale = min(1.0, long_side / max(h, w))
        tw, th = max(1, round(w * scale)), max(1, round(h * scale))
        work = cv2.resize(image, (tw, th)) if scale < 1 else image
        pad = int(max(tw, th) * padding)
        if pad:
            work = cv2.copyMakeBorder(work, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        _, faces = detector.detect(work)
        if faces is None or len(faces) == 0:
            continue
        face = max(faces, key=lambda f: f[2] * f[3]).copy()
        face[[0, 4, 6, 8, 10, 12]] -= pad   # x positions
        face[[1, 5, 7, 9, 11, 13]] -= pad   # y positions
        face[0:14:2] *= w / tw              # leave the score (index 14) alone
        face[1:14:2] *= h / th
        if min(face[2], face[3]) >= min_side:
            return face
    return None


def _face_models(threshold, device):
    """Return (detector, aligner, recogniser session, device name)."""
    yunet = model(ZOO, "face_detection_yunet/face_detection_yunet_2023mar.onnx")
    sface = model(ZOO, "face_recognition_sface/face_recognition_sface_2021dec.onnx")
    detector = Detector(_session(yunet, device), threshold)
    recogniser = _session(sface, device)
    used = recogniser.get_providers()[0].replace("ExecutionProvider", "")
    # OpenCV is only used to straighten the face; inference is in ONNX Runtime
    aligner = cv2.FaceRecognizerSF.create(sface, "")
    return detector, aligner, recogniser, used


def _to_images(batches):
    """Flatten a list of IMAGE batches (any sizes) into [H, W, C] tensors."""
    return [image for batch in batches for image in batch]


def _to_bgr(image):
    rgb = (image[..., :3].cpu().float().numpy().clip(0, 1) * 255).round().astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def face_score(tests, indices, refs, method, fps, device, line, progress, timings):
    """Return (report_text, graph_data)."""
    threshold, min_side = FACE_METHODS[method]
    started = time.perf_counter()
    detector, aligner, recogniser, used = _face_models(threshold, device)
    timings["load face models"] = time.perf_counter() - started
    log(f"Face models running on {used}")
    if device == "auto" and used == "CPU":
        log("No GPU provider available. NVIDIA needs onnxruntime-gpu, "
            "and the plain onnxruntime package removed.")

    def embed(image):
        """(unit embedding, aligned RGB face) or None."""
        face = _detect_faces(detector, image, min_side)
        if face is None:
            return None
        aligned = aligner.alignCrop(image, face)
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
        blob = rgb.transpose(2, 0, 1)[None].astype(np.float32)
        return unit(recogniser.run(None, {"data": blob})[0]), rgb

    references, ref_faces, numbers, skipped = [], [], [], []
    started = time.perf_counter()
    for number, image in enumerate(refs, 1):
        result = embed(_to_bgr(image))
        progress.step("reference images")
        if result is None:
            skipped.append(number)
        else:
            references.append(result[0])
            ref_faces.append(result[1])
            numbers.append(number)
    if not references:
        raise ValueError(f"No face found in any of the {len(refs)} reference images. "
                         "Try SFace (relaxed) or a clearer photo.")
    target = unit(np.mean(references, axis=0))
    timings["reference images"] = time.perf_counter() - started

    odd = []
    if len(references) > 2:
        for i, number in enumerate(numbers):
            others = unit(np.mean(references[:i] + references[i + 1:], axis=0))
            similarity = float(references[i] @ others)
            if similarity < line:
                odd.append(f"#{number} ({similarity:+.3f})")

    count = len(tests)
    started = time.perf_counter()

    found = []  # (image index, score, aligned face)
    for index in indices:
        result = embed(_to_bgr(tests[index]))
        progress.step("test images")
        if result is not None:
            found.append((int(index), float(result[0] @ target), result[1]))
    if not found:
        raise ValueError(f"No face found in any of the {len(indices)} test images. "
                         "Try SFace (relaxed).")

    timings["test images"] = time.perf_counter() - started
    scores = [s for _, s, _ in found]
    single = count == 1
    if single:
        verdict = "at or above" if scores[0] >= line else "below"
        lines = [f"Face likeness   {scores[0]:+.3f}  ({verdict} the same-person line {line:.3f})"]
    else:
        lines = [
            f"Face likeness   {np.median(scores):+.3f}  "
            f"(mean {np.mean(scores):+.3f}, min {np.min(scores):+.3f}, max {np.max(scores):+.3f})",
            f"Images at or above the same-person line ({line:.3f}): "
            f"{sum(s >= line for s in scores)}/{len(scores)}",
        ]
    lines += [
        f"Method: {method} on {used}",
        f"Faces found in {len(found)}/{len(indices)} test images and "
        f"{len(references)}/{len(refs)} reference images.",
    ]
    if skipped:
        lines.append("No face in reference image(s): " + ", ".join(f"#{n}" for n in skipped))
    if odd:
        lines.append("Check these references, they differ from the rest: " + ", ".join(odd))
    if not single:
        lines.append("Per-image scores:")
        for index, score, _ in found:
            when = f"t={index / fps:6.2f}s" if fps > 0 else f"#{index + 1:4d}"
            lines.append(f"  {when}   score={score:+.3f}")

    # Per-reference comparison, used by the single-image graph
    per_ref = []
    if single:
        probe = embed(_to_bgr(tests[0]))[0]
        per_ref = [(n, float(probe @ r), f) for n, r, f in zip(numbers, references, ref_faces)]

    return "\n".join(lines), {"single": single, "found": found, "per_ref": per_ref,
                              "fps": fps, "line": line}


# ---------------------------------------------------------------------------
# Voice
# ---------------------------------------------------------------------------

def _to_mono16k(audios, label):
    """Join ComfyUI AUDIO dicts into one mono 16 kHz float32 array (max 10 min)."""
    parts = []
    for audio in audios:
        rate = int(audio["sample_rate"])
        for item in audio["waveform"]:                 # [C, T]
            mono = item.float().cpu().mean(dim=0)
            if rate != RATE and mono.numel():
                import torchaudio
                mono = torchaudio.functional.resample(mono, rate, RATE)
            parts.append(mono.numpy().astype(np.float32))
    pcm = np.concatenate(parts)[:600 * RATE] if parts else np.empty(0, np.float32)
    if not len(pcm):
        raise ValueError(f"The {label} audio is empty.")
    return np.ascontiguousarray(pcm)


def _mel_filters():
    """80 Kaldi-style triangular filters, 20 Hz to 7600 Hz, for a 512-point FFT."""
    def mel(hz):
        return 1127.0 * np.log(1.0 + np.asarray(hz) / 700.0)

    edges = np.linspace(mel(20.0), mel(7600.0), 82)
    bins = mel(np.arange(256) * RATE / 512)[None]
    left, centre, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    weights = np.minimum((bins - left) / (centre - left), (right - bins) / (right - centre))
    return np.pad(np.maximum(weights, 0), ((0, 0), (0, 1))).astype(np.float32)


MEL = _mel_filters()
POVEY = ((0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85).astype(np.float32)


def _features(samples):
    """[frames, 80] log-mel features, matching what sherpa-onnx feeds CAM++."""
    n = len(samples)
    frames = (n + 80) // 160
    index = (np.arange(frames)[:, None] * 160 - 120 + np.arange(400)) % (2 * n)
    index = np.where(index < n, index, 2 * n - 1 - index)  # mirror at both ends
    x = samples[index]
    x = x - x.mean(axis=1, keepdims=True)
    x = x - 0.97 * np.concatenate([x[:, :1], x[:, :-1]], axis=1)  # pre-emphasis
    power = np.abs(np.fft.rfft(x * POVEY, 512)).astype(np.float32) ** 2
    mels = np.log(np.maximum(power @ MEL.T, np.finfo(np.float32).eps))
    return (mels - mels.mean(axis=0)).astype(np.float32)


def _embed_many(session, clips, advance, batch=32):
    """Unit speaker embeddings, in order. Equal-length clips run as one batch."""
    groups = {}
    for i, clip in enumerate(clips):
        groups.setdefault(len(clip), []).append(i)
    result, done = [None] * len(clips), 0
    for members in groups.values():
        for first in range(0, len(members), batch):
            chosen = members[first:first + batch]
            features = np.stack([_features(clips[i]) for i in chosen])
            vectors = session.run(None, {"x": features})[0]
            for i, vector in zip(chosen, vectors):
                result[i] = unit(vector)
            done += len(chosen)
            advance(done / len(clips))
    return result


def voice_score(test_audios, ref_audios, line, device, report_progress, timings):
    """Return (report_text, graph_data)."""
    import sherpa_onnx as sh  # speech detection only

    started = time.perf_counter()
    vad_path = model(SHERPA, "asr-models/silero_vad.onnx")
    speaker = _session(model(SHERPA, "speaker-recongition-models/" + VOICE_MODEL), device)
    used = speaker.get_providers()[0].replace("ExecutionProvider", "")
    log(f"Voice model running on {used}")
    timings["load voice model"] = time.perf_counter() - started

    def speech_of(pcm, label):
        """Return (speech samples joined together, per-sample speech mask)."""
        config = sh.VadModelConfig()
        config.sample_rate = RATE
        config.silero_vad.model = vad_path
        config.silero_vad.min_speech_duration = 0.2
        vad = sh.VoiceActivityDetector(config, buffer_size_in_seconds=60)
        size = config.silero_vad.window_size
        mask = np.zeros(len(pcm), dtype=bool)
        segments = []

        def drain():
            while not vad.empty():
                segment = vad.front
                start, samples = segment.start, np.array(segment.samples, np.float32)
                segments.append(samples)
                mask[start:start + len(samples)] = True
                vad.pop()

        for offset in range(0, len(pcm), size):
            chunk = pcm[offset:offset + size]
            vad.accept_waveform(np.pad(chunk, (0, size - len(chunk))))
            drain()
        vad.flush()
        drain()
        speech = np.concatenate(segments) if segments else np.empty(0, np.float32)
        if len(speech) < RATE:
            raise ValueError(f"Less than one second of speech detected in the {label} audio.")
        return speech, mask

    def clips_of(speech):
        width = min(len(speech), 4 * RATE)
        count = min(24, (len(speech) + 4 * RATE - 1) // (4 * RATE))
        return [speech[s:s + width]
                for s in np.linspace(0, len(speech) - width, count, dtype=int)]

    report_progress(0.05)
    started = time.perf_counter()
    ref_speech, _ = speech_of(_to_mono16k(ref_audios, "reference"), "reference")
    pcm = _to_mono16k(test_audios, "test")
    report_progress(0.15)
    speech, mask = speech_of(pcm, "test")
    report_progress(0.25)
    timings["speech detection"] = time.perf_counter() - started
    # Similarity over time: 2 s windows every 0.5 s (wider apart for long audio). NaN leaves a gap where
    # there is under 1 s of speech to judge.
    width = min(2 * RATE, len(pcm))
    hop = max(RATE // 2, (len(pcm) - width) // (MAX_VOICE_WINDOWS - 2))
    starts = list(range(0, len(pcm) - width + 1, hop))
    if starts[-1] != len(pcm) - width:
        starts.append(len(pcm) - width)
    times, windows, rows = [], [], []
    for row, start in enumerate(starts):
        window = pcm[start:start + width][mask[start:start + width]]
        times.append((start + width / 2) / RATE)
        if len(window) >= RATE:
            windows.append(window)
            rows.append(row)

    # Everything the model has to do, in one call so it can be batched
    started = time.perf_counter()
    ref_clips, test_clips = clips_of(ref_speech), clips_of(speech)
    vectors = _embed_many(speaker, ref_clips + test_clips + windows,
                          lambda part: report_progress(0.25 + 0.75 * part))
    split = len(ref_clips) + len(test_clips)
    target = unit(np.mean(vectors[:len(ref_clips)], axis=0))
    score = float(np.median([v @ target for v in vectors[len(ref_clips):split]]))
    values = [np.nan] * len(starts)
    for row, vector in zip(rows, vectors[split:]):
        values[row] = float(vector @ target)
    timings["voice model"] = time.perf_counter() - started

    seconds, ref_seconds = len(speech) / RATE, len(ref_speech) / RATE
    note = " Short sample." if min(seconds, ref_seconds) < 3 else ""
    judged = [v for v in values if np.isfinite(v)]
    verdict = "at or above" if score >= line else "below"
    text = (f"Voice similarity   {score:+.3f}  ({verdict} the same-person line {line:.2f})\n"
            f"Time windows at or above the line: {sum(v >= line for v in judged)}/{len(judged)}\n"
            f"Speech detected: {seconds:.1f}s test, {ref_seconds:.1f}s reference.{note}\n"
            f"Voice model ran on {used}.")
    return text, {"pcm": pcm, "mask": mask, "times": times, "values": values,
                  "score": score, "line": line}


# ---------------------------------------------------------------------------
# Graphs (rendered off-screen and returned as ComfyUI IMAGEs)
# ---------------------------------------------------------------------------

def _figure_to_image(fig):
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    rgb = np.asarray(canvas.buffer_rgba())[..., :3].astype(np.float32) / 255.0
    return torch.from_numpy(rgb.copy())[None]


def _style(font_size):
    """Scale all graph text from one base size."""
    return matplotlib.rc_context({
        "font.size": font_size,
        "axes.titlesize": "large",
        "figure.titlesize": "large",
        "legend.fontsize": 0.8 * font_size,
        "xtick.labelsize": 0.85 * font_size,
        "ytick.labelsize": 0.85 * font_size,
    })


def _figure(height):
    # Width stays fixed so a bigger font really does look bigger
    return Figure(figsize=(10, height), dpi=100, layout="constrained")


def _legend(fig, font_size):
    """Below the plot, where large text can't cover any data."""
    fig.legend(loc="outside lower center", ncols=1 if font_size > 22 else 2,
               frameon=False)


def _message_image(message, font_size):
    with _style(font_size):
        width = max(20, int(1200 / font_size))
        lines = [w for part in message.splitlines()
                 for w in textwrap.wrap(part, width)]
        fig = _figure(max(4, len(lines) * font_size * 0.025 + 1))
        fig.text(0.5, 0.5, "\n".join(lines), ha="center", va="center", color="#444444")
        return _figure_to_image(fig)


def face_graph(data, font_size):
    with _style(font_size):
        if data["single"]:
            return _single_face_graph(data, font_size)
        return _batch_face_graph(data, font_size)


def _single_face_graph(data, font_size):
    """One image: how close is it to each reference?"""
    line, score = data["line"], data["found"][0][1]
    ranked = sorted(data["per_ref"], key=lambda r: r[1], reverse=True)[:8]
    rows = len(ranked)
    fig = _figure(max(5, 2 + rows * max(0.7, font_size * 0.04)))
    grid = fig.add_gridspec(rows, 3, width_ratios=(3, 0.9, 3.5))
    ax = fig.add_subplot(grid[:, 0])
    ax.imshow(data["found"][0][2])
    ax.set_title(f"Test face\n{score:+.3f}")
    ax.axis("off")
    low = min(-0.2, line - 0.1, min(r[1] for r in ranked) - 0.1)
    for row, (number, value, face) in enumerate(ranked):
        thumb = fig.add_subplot(grid[row, 1])
        thumb.imshow(face)
        thumb.axis("off")
        bar = fig.add_subplot(grid[row, 2])
        bar.barh([0], [value], color="#2563eb" if value >= line else "#f59e0b")
        bar.axvline(line, color="#dc2626", linestyle=":", linewidth=2,
                    label=f"same-person line {line:.3f}" if row == 0 else None)
        bar.set_xlim(low, 1.05)
        bar.set_ylim(-0.5, 0.5)
        bar.yaxis.tick_right()
        bar.set_yticks([0], [f"#{number}\n{value:+.3f}"])
        bar.set_xticks([0, 0.5, 1.0] if row == rows - 1 else [])
    fig.suptitle("Similarity per reference")
    _legend(fig, font_size)
    return _figure_to_image(fig)


def _batch_face_graph(data, font_size):
    found, fps, line = data["found"], data["fps"], data["line"]
    xs = [i / fps if fps > 0 else i + 1 for i, _, _ in found]
    scores = [s for _, s, _ in found]
    columns = int(np.clip(1000 / (font_size * 7), 3, 8))  # fewer for big text
    shown = [found[i] for i in
             np.unique(np.linspace(0, len(found) - 1, columns, dtype=int))]
    fig = _figure(max(6.5, 4.5 + font_size * 0.11))
    grid = fig.add_gridspec(2, len(shown), height_ratios=(3, 1))
    ax = fig.add_subplot(grid[0, :])
    ax.plot(xs, scores, "o-", color="#2563eb", markersize=5, linewidth=2)
    ax.axhline(np.median(scores), color="#16a34a", linestyle="--", linewidth=2,
               label=f"median {np.median(scores):+.3f}")
    ax.axhline(line, color="#dc2626", linestyle=":", linewidth=2,
               label=f"same-person line {line:.3f}")
    ax.set_xlabel("Time (s)" if fps > 0 else "Image number")
    ax.set_ylabel("Similarity")
    ax.set_ylim(min(-0.2, line - 0.05, min(scores) - 0.05), 1.05)
    ax.set_title("Face similarity")
    ax.grid(True, alpha=0.3)
    for column, (index, score, face) in enumerate(shown):
        thumb = fig.add_subplot(grid[1, column])
        thumb.imshow(face)
        thumb.axis("off")
        when = f"{index / fps:.2f}s" if fps > 0 else f"#{index + 1}"
        thumb.set_title(f"{when}\n{score:+.2f}", fontsize=0.8 * font_size)
    _legend(fig, font_size)
    return _figure_to_image(fig)


def voice_graph(data, font_size):
    with _style(font_size):
        pcm, mask = data["pcm"], data["mask"]
        fig = _figure(max(6.5, 4.5 + font_size * 0.11))
        top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(1, 2.2))

        # Waveform as min/max columns, with detected speech highlighted
        size = max(1, len(pcm) // 1500)
        n = len(pcm) // size
        blocks = pcm[:n * size].reshape(n, size)
        t = np.arange(n) * size / RATE
        speech = mask[:n * size].reshape(n, size).mean(axis=1) >= 0.5
        for chosen, color in ((~speech, "#bbbbbb"), (speech, "#7c3aed")):
            top.vlines(t[chosen], blocks.min(axis=1)[chosen],
                       blocks.max(axis=1)[chosen], color=color, linewidth=0.8)
        top.set_title("Test audio (purple: speech)")
        top.set_yticks([])

        bottom.plot(data["times"], data["values"], "o-", color="#7c3aed",
                    markersize=5, linewidth=2)
        bottom.axhline(data["score"], color="#16a34a", linestyle="--", linewidth=2,
                       label=f"overall {data['score']:+.3f}")
        bottom.axhline(data["line"], color="#dc2626", linestyle=":", linewidth=2,
                       label=f"same-person line {data['line']:.2f}")
        finite = [v for v in data["values"] if np.isfinite(v)]
        bottom.set_ylim(min([-0.2] + [v - 0.05 for v in finite]), 1.05)
        bottom.set_xlim(0, len(pcm) / RATE)
        bottom.set_xlabel("Time (s)")
        bottom.set_ylabel("Similarity")
        bottom.grid(True, alpha=0.3)
        _legend(fig, font_size)
        return _figure_to_image(fig)


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class LoRAScore:
    CATEGORY = "LoRA Score"
    FUNCTION = "score"
    RETURN_TYPES = ("STRING", "IMAGE", "IMAGE")
    RETURN_NAMES = ("report", "face_graph", "voice_graph")
    INPUT_IS_LIST = True  # accept image lists with mixed resolutions

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "test_images": ("IMAGE",),
                "reference_images": ("IMAGE",),
                "face_method": (list(FACE_METHODS),),
                "frames_to_sample": ("INT", {"default": 24, "min": 0, "max": 10000,
                                             "tooltip": "0 scores every image."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 0.0, "max": 240.0,
                                  "tooltip": "For the time axis. 0 shows image numbers."}),
                "device": (["auto", "cpu"], {"tooltip": "Where the face and voice models run."}),
                "voice_same_person_line": ("FLOAT", {"default": SAME_VOICE, "min": 0.0,
                                                     "max": 1.0, "step": 0.01}),
                "face_same_person_line": ("FLOAT", {"default": SAME_PERSON, "min": 0.0,
                                                    "max": 1.0, "step": 0.001,
                                                    "round": 0.001}),
                "graph_font_size": ("INT", {"default": FONT_SIZE, "min": 6, "max": 32}),
            },
            "optional": {
                "reference_audio": ("AUDIO",),
                "test_audio": ("AUDIO", {"tooltip": "Audio of the generated video."}),
            },
        }

    def score(self, test_images, reference_images, face_method, frames_to_sample, fps,
              device, voice_same_person_line, face_same_person_line, graph_font_size,
              reference_audio=None, test_audio=None):
        # INPUT_IS_LIST wraps the widget values in lists too
        method, n_samples, fps = face_method[0], frames_to_sample[0], fps[0]
        device, line = device[0], voice_same_person_line[0]
        face_line, font_size = face_same_person_line[0], graph_font_size[0]
        tests, refs = _to_images(test_images), _to_images(reference_images)
        count = len(tests)
        if 0 < n_samples < count:
            indices = np.linspace(0, count - 1, n_samples, dtype=int)
        else:
            indices = np.arange(count)
        ref_audio = [a for a in (reference_audio or []) if a is not None]
        gen_audio = [a for a in (test_audio or []) if a is not None]

        face_steps = len(refs) + len(indices)
        voice_steps = 20 if ref_audio and gen_audio else 0
        progress = Progress(face_steps + voice_steps + 2)  # 2 graphs
        timings, report = {}, []
        began = time.perf_counter()
        try:
            try:
                text, data = face_score(tests, indices, refs, method, fps, device,
                                        face_line, progress, timings)
            except ValueError as error:
                data, text = None, f"Face score unavailable\n{error}"
            progress.to(face_steps, "face graph")
            started = time.perf_counter()
            face_image = face_graph(data, font_size) if data else _message_image(text, font_size)
            timings["face graph"] = time.perf_counter() - started
            progress.step()
            report.append(text)

            base = progress.done
            started = time.perf_counter()
            data = None
            if voice_steps:
                try:
                    text, data = voice_score(
                        gen_audio, ref_audio, line, device,
                        lambda part: progress.to(base + part * voice_steps, "voice"),
                        timings)
                except (ValueError, RuntimeError, OSError) as error:
                    text = f"Voice score unavailable\n{error}"
            else:
                text = "Voice score skipped (connect both reference_audio and test_audio)."
            if voice_steps:
                timings["voice total"] = time.perf_counter() - started
            progress.to(base + voice_steps, "voice graph")
            started = time.perf_counter()
            voice_image = voice_graph(data, font_size) if data else _message_image(text, font_size)
            timings["voice graph"] = time.perf_counter() - started
            progress.step()
            report.append(text)
        finally:
            progress.close()

        summary = ", ".join(f"{name} {seconds:.1f}s" for name, seconds in timings.items())
        summary = f"Time: {time.perf_counter() - began:.1f}s ({summary})"
        log(summary)
        report.append(summary)
        return ("\n\n".join(report), face_image, voice_image)


NODE_CLASS_MAPPINGS = {"LoRAScore": LoRAScore}
NODE_DISPLAY_NAME_MAPPINGS = {"LoRAScore": "LoRA Score"}
