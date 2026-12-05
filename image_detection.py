"""Image deepfake inference and explainability artifacts for the Flask app."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import uuid

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
import torchvision.models as models
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms


ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
GENERATED_DIR = STATIC_DIR / "generated"
REPORT_DIR = STATIC_DIR / "reports"
MODEL_PATH = ROOT_DIR / "image_model.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
image_model = models.resnet18(weights=None)
image_model.fc = nn.Linear(image_model.fc.in_features, 2)
image_model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
image_model.to(device).eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


def _to_tensor(image: np.ndarray) -> torch.Tensor:
    return transform(Image.fromarray(image).convert("RGB")).unsqueeze(0).to(device)


def _prediction(image: np.ndarray) -> Tuple[torch.Tensor, float]:
    tensor = _to_tensor(image)
    with torch.no_grad():
        probabilities = torch.softmax(image_model(tensor), dim=1)
    return tensor, float(probabilities[0, 1].item())


def _gradcam(tensor: torch.Tensor, original: np.ndarray) -> np.ndarray:
    """Return a normalized Grad-CAM map aligned to the source image."""
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    forward_handle = image_model.layer4.register_forward_hook(
        lambda _, __, value: activations.append(value)
    )
    backward_handle = image_model.layer4.register_full_backward_hook(
        lambda _, __, grad_output: gradients.append(grad_output[0])
    )
    try:
        image_model.zero_grad(set_to_none=True)
        output = image_model(tensor)
        output[0, 1].backward()
        feature_maps = activations[-1][0].detach()
        grads = gradients[-1][0].detach()
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * feature_maps).sum(dim=0)).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        height, width = original.shape[:2]
        return cv2.resize(cam, (width, height), interpolation=cv2.INTER_CUBIC)
    finally:
        forward_handle.remove()
        backward_handle.remove()


def _occlusion_sensitivity(tensor: torch.Tensor, original: np.ndarray) -> np.ndarray:
    """Map regions that causally support the FAKE score.

    Grad-CAM is spatially coarse (7x7 for ResNet18), so its largest pixel can
    repeatedly land in a generic facial area.  This pass hides one local area
    at a time and measures the *drop* in the fake probability.  A region is
    marked only when hiding it reduces the model's fake signal.
    """
    with torch.no_grad():
        baseline = torch.softmax(image_model(tensor), dim=1)[0, 1].item()

    height, width = tensor.shape[-2:]
    window = max(32, min(height, width) // 4)
    stride = max(16, window // 2)
    x_positions = list(range(0, max(1, width - window + 1), stride))
    y_positions = list(range(0, max(1, height - window + 1), stride))
    if x_positions[-1] != width - window:
        x_positions.append(width - window)
    if y_positions[-1] != height - window:
        y_positions.append(height - window)

    blurred = functional.avg_pool2d(tensor, kernel_size=31, stride=1, padding=15)
    candidates: List[torch.Tensor] = []
    positions: List[Tuple[int, int]] = []
    for top in y_positions:
        for left in x_positions:
            occluded = tensor.clone()
            occluded[:, :, top:top + window, left:left + window] = blurred[:, :, top:top + window, left:left + window]
            candidates.append(occluded[0])
            positions.append((left, top))

    probabilities: List[float] = []
    with torch.no_grad():
        for start in range(0, len(candidates), 16):
            batch = torch.stack(candidates[start:start + 16]).to(device)
            probabilities.extend(torch.softmax(image_model(batch), dim=1)[:, 1].cpu().tolist())

    scores = np.zeros((height, width), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.float32)
    for (left, top), probability in zip(positions, probabilities):
        # Negative changes are not evidence for a suspicious region.
        contribution = max(0.0, baseline - probability)
        scores[top:top + window, left:left + window] += contribution
        coverage[top:top + window, left:left + window] += 1.0
    scores = np.divide(scores, coverage, out=np.zeros_like(scores), where=coverage > 0)
    if scores.max() > 1e-7:
        scores /= scores.max()
    return cv2.resize(scores, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_CUBIC)


def _localize_suspicious_evidence(tensor: torch.Tensor, original: np.ndarray) -> np.ndarray:
    """Fuse visual saliency with model-verified local evidence."""
    gradcam = _gradcam(tensor, original)
    occlusion = _occlusion_sensitivity(tensor, original)
    evidence = 0.35 * gradcam + 0.65 * occlusion
    evidence = cv2.GaussianBlur(evidence, (0, 0), 2.0)
    return (evidence - evidence.min()) / (evidence.max() - evidence.min() + 1e-8)


def _write_heatmap(original: np.ndarray, cam: np.ndarray, path: Path) -> None:
    heat = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET)
    cv2.imwrite(str(path), cv2.addWeighted(cv2.cvtColor(original, cv2.COLOR_RGB2BGR), 0.55, heat, 0.45, 0))


def _face_box(image: np.ndarray) -> Tuple[int, int, int, int] | None:
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = detector.detectMultiScale(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), 1.1, 5)
    if len(faces) == 0:
        return None
    return tuple(max(faces, key=lambda face: face[2] * face[3]))


def _write_suspicious_regions(
    original: np.ndarray, cam: np.ndarray, path: Path, face_box: Tuple[int, int, int, int] | None
) -> int:
    """Outline only high-confidence localized evidence; never invent a fallback box."""
    result = cv2.cvtColor(original, cv2.COLOR_RGB2BGR)
    smoothed = cv2.GaussianBlur(cam, (0, 0), 1.5)
    threshold_value = max(0.62, float(np.percentile(smoothed[smoothed > 0], 92)) if np.any(smoothed > 0) else 1.0)
    threshold = np.uint8((smoothed >= threshold_value) * 255)
    if face_box:
        x, y, width, height = face_box
        face_mask = np.zeros_like(threshold)
        face_mask[y:y + height, x:x + width] = 255
        threshold = cv2.bitwise_and(threshold, face_mask)
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    review_area = face_box[2] * face_box[3] if face_box else original.shape[0] * original.shape[1]
    min_area = max(100, review_area // 500)
    regions = 0
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < min_area or regions == 3:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        cv2.rectangle(result, (x, y), (x + width, y + height), (0, 0, 255), 3)
        cv2.putText(result, "High attention", (x, max(24, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 255), 2, cv2.LINE_AA)
        regions += 1
    if regions == 0:
        cv2.putText(result, "No confident localized evidence", (16, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 190, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), result)
    return regions


def _feature_importance(
    cam: np.ndarray, path: Path, face_box: Tuple[int, int, int, int] | None
) -> List[Tuple[str, float]]:
    if face_box:
        x, y, width, height = face_box
        cam = cam[y:y + height, x:x + width]
    height, width = cam.shape
    areas = {
        "Forehead": cam[: height // 3, width // 4: 3 * width // 4],
        "Eye area": cam[height // 4: height // 2, width // 5: 4 * width // 5],
        "Nose and cheeks": cam[height // 3: 2 * height // 3, width // 5: 4 * width // 5],
        "Mouth and jaw": cam[height // 2:, width // 5: 4 * width // 5],
    }
    values = [(name, float(region.mean() * 100)) for name, region in areas.items()]
    canvas = np.full((390, 860, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "Grad-CAM feature importance", (30, 42), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (35, 35, 35), 2)
    for index, (name, value) in enumerate(values):
        y = 95 + index * 70
        width_px = int(value * 6)
        cv2.putText(canvas, name, (30, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (45, 45, 45), 1)
        cv2.rectangle(canvas, (250, y), (790, y + 35), (230, 230, 230), -1)
        cv2.rectangle(canvas, (250, y), (250 + width_px, y + 35), (35, 120, 220), -1)
        cv2.putText(canvas, f"{value:.1f}%", (800, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (45, 45, 45), 1)
    cv2.imwrite(str(path), canvas)
    return values


def _risk_details(fake_probability: float, regions: int, importance: List[Tuple[str, float]]) -> Tuple[str, List[str]]:
    risk_level = "High" if fake_probability >= 0.8 else "Medium" if fake_probability >= 0.5 else "Low"
    strongest_area, score = max(importance, key=lambda item: item[1])
    reasons = [
        f"The model assigned a {fake_probability * 100:.1f}% likelihood that the image is synthetic.",
        f"The strongest localized evidence was in the {strongest_area.lower()} ({score:.1f}% relative importance).",
        f"{regions} model-verified suspicious region{'s were' if regions != 1 else ' was'} highlighted for review.",
    ]
    return risk_level, reasons


def _write_pdf_report(original: np.ndarray, prediction: str, confidence: float, risk_level: str,
                      reasons: List[str], path: Path) -> None:
    page = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(page)
    title_font = ImageFont.load_default()
    body_font = ImageFont.load_default()
    draw.text((70, 60), "Image Deepfake Detection Report", fill="black", font=title_font)
    draw.text((70, 115), f"Prediction: {prediction}", fill="black", font=body_font)
    draw.text((70, 145), f"Confidence: {confidence:.2f}%", fill="black", font=body_font)
    draw.text((70, 175), f"Risk level: {risk_level}", fill="black", font=body_font)
    y = 235
    for reason in reasons:
        draw.text((70, y), f"- {reason}", fill="black", font=body_font)
        y += 32
    preview = Image.fromarray(original).convert("RGB")
    preview.thumbnail((1000, 1150))
    x = (page.width - preview.width) // 2
    page.paste(preview, (x, y + 30))
    page.save(path, "PDF", resolution=150.0)


def detect_image(image: np.ndarray) -> Tuple[str, float]:
    """Backward-compatible basic image prediction API."""
    _, fake_probability = _prediction(image)
    return ("FAKE", fake_probability * 100) if fake_probability > 0.5 else ("REAL", (1 - fake_probability) * 100)


def analyse_image(image: np.ndarray) -> Dict[str, object]:
    """Run inference and write the explainability assets consumed by the web UI."""
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tensor, fake_probability = _prediction(image)
    prediction, confidence = ("FAKE", fake_probability * 100) if fake_probability > 0.5 else ("REAL", (1 - fake_probability) * 100)
    token = uuid.uuid4().hex
    original_path = GENERATED_DIR / f"{token}_original.png"
    heatmap_path = GENERATED_DIR / f"{token}_heatmap.png"
    regions_path = GENERATED_DIR / f"{token}_regions.png"
    features_path = GENERATED_DIR / f"{token}_features.png"
    report_path = REPORT_DIR / f"{token}_image_report.pdf"
    Image.fromarray(image).convert("RGB").save(original_path)
    # Localized regions are derived from both Grad-CAM and an occlusion test.
    # Real predictions deliberately receive no fake-evidence box: displaying a
    # weak fake-class peak there would be misleading.
    cam = (_localize_suspicious_evidence(tensor, image)
           if prediction == "FAKE" else np.zeros(image.shape[:2], dtype=np.float32))
    _write_heatmap(image, cam, heatmap_path)
    face_box = _face_box(image)
    region_count = _write_suspicious_regions(image, cam, regions_path, face_box)
    importance = _feature_importance(cam, features_path, face_box)
    risk_level, reasons = _risk_details(fake_probability, region_count, importance)
    _write_pdf_report(image, prediction, confidence, risk_level, reasons, report_path)
    asset_url = lambda artifact: "/static/" + artifact.relative_to(STATIC_DIR).as_posix()
    return {
        "prediction": prediction,
        "confidence": confidence,
        "fakeness_score": fake_probability * 100,
        "risk_level": risk_level,
        "reasons": reasons,
        "original": asset_url(original_path),
        "heatmap": asset_url(heatmap_path),
        "suspicious_regions": asset_url(regions_path),
        "feature_chart": asset_url(features_path),
        "report": "/download/" + report_path.name,
    }



