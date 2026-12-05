"""Video deepfake inference used by the Flask application.

The public entry point, :func:`detect_video`, returns the eight values expected
by ``app.py``.  It performs inference locally; no FastAPI server is required.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple
import uuid
import json
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

from model import Xception_BiLSTM_Attention


ROOT_DIR = Path(__file__).resolve().parent.parent
# Flask is created from ``src/app.py``, so its public static directory is
# ``src/static``.  Generated visualizations must live there to be accessible
# through the /static/... URLs returned to the browser.
STATIC_DIR = Path(__file__).resolve().parent / "static"
GENERATED_DIR = STATIC_DIR / "generated"
REPORT_DIR = STATIC_DIR / "reports"
MODEL_PATH = ROOT_DIR / "deepfake_model.pth"
SEQUENCE_LENGTH = 10  # This must match the model training configuration.
MAX_SAMPLED_FRAMES = 48

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


def _load_model() -> Xception_BiLSTM_Attention:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Video model was not found: {MODEL_PATH}")

    model = Xception_BiLSTM_Attention()
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    # Also supports checkpoints saved as {"state_dict": ...}.
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    model.load_state_dict(checkpoint)
    return model.to(DEVICE).eval()


VIDEO_MODEL = _load_model()


def _read_sampled_frames(video_path: str) -> List[Tuple[int, np.ndarray]]:
    """Read evenly distributed frames without writing temporary image files."""
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError("The uploaded file could not be opened as a video.")

    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        capture.release()
        raise ValueError("The uploaded video contains no readable frames.")

    indices = np.unique(np.linspace(0, total - 1, min(total, MAX_SAMPLED_FRAMES), dtype=int))
    frames: List[Tuple[int, np.ndarray]] = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok and frame is not None:
            frames.append((int(index), frame))
    capture.release()

    if len(frames) < SEQUENCE_LENGTH:
        raise ValueError(f"At least {SEQUENCE_LENGTH} readable frames are required for analysis.")
    return frames


def _to_tensor(frame: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return TRANSFORM(Image.fromarray(rgb))


def _sequence_probabilities(frames: Sequence[Tuple[int, np.ndarray]]) -> Tuple[np.ndarray, List[int]]:
    """Score overlapping sequences and return class-1 (FAKE) probabilities."""
    starts = list(range(0, len(frames) - SEQUENCE_LENGTH + 1))
    sequences = [torch.stack([_to_tensor(frame) for _, frame in frames[start:start + SEQUENCE_LENGTH]])
                 for start in starts]
    probabilities: List[float] = []
    # Batching keeps long videos manageable on both CPU and GPU.
    with torch.no_grad():
        for start in range(0, len(sequences), 8):
            batch = torch.stack(sequences[start:start + 8]).to(DEVICE)
            output = VIDEO_MODEL(batch)
            probabilities.extend(torch.softmax(output, dim=1)[:, 1].cpu().tolist())
    return np.asarray(probabilities, dtype=float), starts


def _risk_details(fake_probability: float) -> Tuple[str, List[str]]:
    if fake_probability >= 0.80:
        primary = "Strong temporal and facial-pattern manipulation signal"
    elif fake_probability >= 0.60:
        primary = "Inconsistent facial appearance across sampled frames"
    else:
        primary = "Low-confidence synthetic-content signal"
    return primary, [
        "Frame-to-frame facial features were evaluated by the Xception-BiLSTM-Attention model.",
        f"Highest sampled fake probability: {fake_probability * 100:.2f}%.",
        "This automated result should be reviewed alongside the source video.",
    ]


def _gradcam(sequence: torch.Tensor, original_frame: np.ndarray, output_path: Path) -> None:
    """Create a Grad-CAM overlay aligned with the original centre video frame."""
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def forward_hook(_, __, value):
        activations.append(value)

    def backward_hook(_, __, grad_output):
        gradients.append(grad_output[0])

    # ``conv4`` is the final convolution of timm's Xception backbone.  This
    # replaces the old ResNet-specific ``cnn.layer4`` Grad-CAM target.
    layer = VIDEO_MODEL.backbone.conv4
    forward_handle = layer.register_forward_hook(forward_hook)
    backward_handle = layer.register_full_backward_hook(backward_hook)
    try:
        VIDEO_MODEL.zero_grad(set_to_none=True)
        output = VIDEO_MODEL(sequence.unsqueeze(0).to(DEVICE))
        output[0, 1].backward()
        feature_maps = activations[-1].detach()
        grads = gradients[-1].detach()
        centre = SEQUENCE_LENGTH // 2
        weights = grads[centre].mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * feature_maps[centre]).sum(dim=0)).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        height, width = original_frame.shape[:2]
        cam = cv2.resize(cam, (width, height), interpolation=cv2.INTER_CUBIC)
        heat = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
        cv2.imwrite(str(output_path), cv2.addWeighted(original_frame, 0.55, heat, 0.45, 0))
    finally:
        forward_handle.remove()
        backward_handle.remove()


def _suspicious_frame(frame: np.ndarray, fake_probability: float, output_path: Path) -> None:
    result = frame.copy()
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = detector.detectMultiScale(cv2.cvtColor(result, cv2.COLOR_BGR2GRAY), 1.1, 5)
    for x, y, width, height in faces:
        cv2.rectangle(result, (x, y), (x + width, y + height), (0, 0, 255), 2)
    cv2.putText(result, f"Fake probability: {fake_probability * 100:.2f}%", (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(output_path), result)


def _frame_probabilities(
    sequence_probabilities: np.ndarray, starts: Sequence[int], frame_count: int
) -> np.ndarray:
    """Average every overlapping sequence score onto each sampled video frame."""
    totals = np.zeros(frame_count, dtype=float)
    counts = np.zeros(frame_count, dtype=np.int32)
    for probability, start in zip(sequence_probabilities, starts):
        totals[start:start + SEQUENCE_LENGTH] += probability
        counts[start:start + SEQUENCE_LENGTH] += 1
    return np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)


def _probability_graph(frame_probabilities: np.ndarray, output_path: Path) -> None:
    canvas = np.full((360, 900, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "Fake probability by sampled video frame", (30, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    left, right, top, bottom = 65, 860, 70, 315
    cv2.rectangle(canvas, (left, top), (right, bottom), (120, 120, 120), 1)
    for percent in range(0, 101, 25):
        y = bottom - int((bottom - top) * percent / 100)
        cv2.line(canvas, (left, y), (right, y), (225, 225, 225), 1)
        cv2.putText(canvas, f"{percent}%", (15, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)
    xs = np.linspace(left, right, len(frame_probabilities)).astype(int)
    ys = (bottom - frame_probabilities * (bottom - top)).astype(int)
    cv2.polylines(canvas, [np.column_stack((xs, ys))], False, (30, 80, 220), 2)
    cv2.imwrite(str(output_path), canvas)


def _write_video_report(path: Path, prediction: str, confidence: float, fake_probability: float,
                        frames: Sequence[Tuple[int, np.ndarray]], selected_frame_index: int,
                        sampled_path: Path, suspicious_path: Path, heatmap_path: Path,
                        graph_path: Path, primary: str, risks: Sequence[str], sampled_count: int = 0) -> None:
    """Build a report from the analysis artifacts already produced for the UI."""
    page = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default()
    draw.text((60, 45), "Video Deepfake Detection Report", fill="black", font=font)
    lines = [
        f"Prediction: {prediction}", f"Confidence: {confidence:.2f}%",
        f"Overall fake probability (mean of sequence scores): {fake_probability * 100:.2f}%",
        f"Primary risk factor: {primary}", "", "Analysis method:",
        f"- Sampled {sampled_count or len(frames)} frames at evenly spaced positions across the video.",
        f"- Resized frames to 224 x 224 and evaluated overlapping {SEQUENCE_LENGTH}-frame sequences.",
        "- Xception-BiLSTM-Attention scored each sequence; the mean score determined the verdict (FAKE at 50% or higher).",
        "- Grad-CAM and the highlighted suspicious frame use the midpoint of the highest-scoring sequence.",
        f"- Highlighted frame number in source video: {selected_frame_index + 1}.",
        "", "Evidence and frame probabilities:",
    ]
    y = 90
    for line in lines:
        draw.text((60, y), line, fill="black", font=font)
        y += 26
    for risk in risks:
        draw.text((60, y), f"- {risk}", fill="black", font=font)
        y += 23

    def paste_artifact(asset_path: Path, x: int, top: int, width: int, height: int, label: str) -> None:
        draw.text((x, top), label, fill="black", font=font)
        image = Image.open(asset_path).convert("RGB")
        image.thumbnail((width, height))
        page.paste(image, (x, top + 22))

    paste_artifact(sampled_path, 60, y + 5, 520, 420, "Sampled frame used for explanation")
    paste_artifact(suspicious_path, 640, y + 5, 520, 420, "Highlighted suspicious frame")
    paste_artifact(heatmap_path, 60, y + 470, 520, 340, "Grad-CAM heatmap")
    paste_artifact(graph_path, 640, y + 470, 520, 340, "Fake probability across sampled frames")
    page.save(path, "PDF", resolution=150.0)


def generate_video_report(path: Path) -> None:
    """Render the printable report when it is requested, outside analysis."""
    details = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    sampled_path = Path(details["sampled_path"])
    capture = cv2.VideoCapture(details["video_path"])
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(details["selected_frame_index"]))
        ok, sampled_frame = capture.read()
    finally:
        capture.release()
    if not ok or sampled_frame is None:
        raise OSError("The sampled source frame is no longer available for the report.")
    cv2.imwrite(str(sampled_path), sampled_frame)
    _write_video_report(
        path, details["prediction"], details["confidence"], details["fake_probability"],
        [], details["selected_frame_index"], sampled_path,
        Path(details["suspicious_path"]), Path(details["heatmap_path"]),
        Path(details["graph_path"]), details["primary"], details["risks"], details["sampled_count"],
    )


def detect_video(video: str):
    """Analyse ``video`` and return values in the order consumed by ``app.py``."""
    if not video or not Path(video).is_file():
        raise FileNotFoundError("The uploaded video file was not found.")

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frames = _read_sampled_frames(video)
    probabilities, starts = _sequence_probabilities(frames)
    best_index = int(np.argmax(probabilities))
    fake_probability = float(probabilities.mean())
    prediction = "FAKE" if fake_probability >= 0.5 else "REAL"
    confidence = (fake_probability if prediction == "FAKE" else 1 - fake_probability) * 100

    token = uuid.uuid4().hex
    heatmap_path = GENERATED_DIR / f"{token}_heatmap.png"
    suspicious_path = GENERATED_DIR / f"{token}_suspicious.png"
    sampled_path = GENERATED_DIR / f"{token}_sampled.png"
    graph_path = GENERATED_DIR / f"{token}_probabilities.png"
    report_path = REPORT_DIR / f"{token}_report.pdf"
    best_sequence = frames[starts[best_index]:starts[best_index] + SEQUENCE_LENGTH]
    tensor_sequence = torch.stack([_to_tensor(frame) for _, frame in best_sequence])
    centre_frame = best_sequence[SEQUENCE_LENGTH // 2][1]
    selected_frame_index = best_sequence[SEQUENCE_LENGTH // 2][0]
    frame_probabilities = _frame_probabilities(probabilities, starts, len(frames))

    _probability_graph(frame_probabilities, graph_path)
    _gradcam(tensor_sequence, centre_frame, heatmap_path)
    _suspicious_frame(centre_frame, float(probabilities[best_index]), suspicious_path)

    primary, risks = _risk_details(float(probabilities[best_index]))
    report_path.with_suffix(".json").write_text(json.dumps({
        "prediction": prediction, "confidence": confidence, "fake_probability": fake_probability,
        "selected_frame_index": selected_frame_index, "sampled_count": len(frames),
        "sampled_path": str(sampled_path), "video_path": str(video),
        "suspicious_path": str(suspicious_path),
        "heatmap_path": str(heatmap_path), "graph_path": str(graph_path),
        "primary": primary, "risks": risks,
    }), encoding="utf-8")
    asset_url = lambda path: "/static/" + path.relative_to(STATIC_DIR).as_posix()
    return (prediction, confidence, primary, risks, asset_url(heatmap_path), asset_url(suspicious_path),
            asset_url(graph_path), "/download/" + report_path.name)
