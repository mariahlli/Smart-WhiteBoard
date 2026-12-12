"""OpenCV color segmentation, morphology, blobs, and pointer stabilization."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


def bgr_to_hsv(frame: np.ndarray) -> np.ndarray:
    """Convert a uint8 BGR frame to OpenCV-range HSV."""
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected an HxWx3 uint8 BGR image")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


def threshold_mask(channels: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Multi-channel inclusive threshold; supports circular HSV hue ranges."""
    lower = np.asarray(lower, dtype=int).tolist()
    upper = np.asarray(upper, dtype=int).tolist()
    if channels.ndim == 3 and channels.shape[2] == 3 and lower[0] > upper[0]:
        low_hue = cv2.inRange(channels, (lower[0], lower[1], lower[2]),(179, upper[1], upper[2]))
        high_hue = cv2.inRange(channels, (0, lower[1], lower[2]),(upper[0], upper[1], upper[2]))
        return cv2.bitwise_or(low_hue, high_hue)
    return cv2.inRange(channels, tuple(lower), tuple(upper))


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Remove isolated speckles, then fill small holes."""
    binary = (mask > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel,borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel,borderType=cv2.BORDER_CONSTANT, borderValue=0)


@dataclass
class Detection:
    """Connected-component pointer result in camera pixel coordinates."""

    centroid: tuple[float, float]
    bbox: tuple[int, int, int, int]
    area: int
    mask: np.ndarray


def find_blobs(mask: np.ndarray, min_area: int = 1, limit: int = 8) -> list[Detection]:
    """Return up to ``limit`` connected components, largest first."""
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    components = sorted(
        (label for label in range(1, count) if stats[label, cv2.CC_STAT_AREA] >= min_area),
        key=lambda label: stats[label, cv2.CC_STAT_AREA],
        reverse=True,
    )
    detections = []
    for label in components[:limit]:
        x, y, width, height, area = stats[label]
        detections.append(Detection(
            (float(centroids[label, 0]), float(centroids[label, 1])),
            (int(x), int(y), int(x + width - 1), int(y + height - 1)),
            int(area),
            (labels == label).astype(np.uint8),
        ))
    return detections



def segment_pointer(
    frame: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    min_area: int = 45,
    preferred_point: tuple[float, float] | None = None,
) -> tuple[Detection | None, np.ndarray, np.ndarray]:
    """Detect a pointer with temporal candidate selection and sparse-mask fallback."""
    hsv = bgr_to_hsv(frame)
    raw = threshold_mask(hsv, lower, upper)
    cleaned = clean_mask(raw)
    # Opening alone preserves thin tips that open-close can remove. Raw mask is
    # a final fallback for a distant/small marker; min_area still rejects dust.
    candidates = find_blobs(cleaned, min_area)
    if not candidates:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel,borderType=cv2.BORDER_CONSTANT, borderValue=0)
        candidates = find_blobs(opened, min_area)
    if not candidates:
        candidates = find_blobs(raw, min_area)
    if not candidates:
        return None, cleaned, hsv
    if preferred_point is not None:
        preferred = np.asarray(preferred_point)
        def score(detection):
            distance = np.linalg.norm(np.asarray(detection.centroid) - preferred)
            return np.log1p(detection.area) - distance / 55.0
        detection = max(candidates, key=score)
    else:
        detection = candidates[0]
    return detection, cleaned, hsv


def _bounds_from_pixels(pixels: np.ndarray) -> tuple[list[int], list[int]]:
    """Robust circular-hue interval with generous lighting tolerance."""
    if not len(pixels):
        raise ValueError("No pixels available for color sampling")
    saturation_cutoff = np.percentile(pixels[:, 1], 45)
    selected = pixels[pixels[:, 1] >= saturation_cutoff]
    if not len(selected):
        selected = pixels
    angles = selected[:, 0].astype(float) * (2 * np.pi / 180.0)
    hue = (np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()) * 180 / (2 * np.pi)) % 180
    center = int(round(hue)) % 180
    lower_h, upper_h = (center - 14) % 180, (center + 14) % 180
    s_low = int(min(150, max(30, np.percentile(selected[:, 1], 5) - 35)))
    v_low = int(min(140, max(25, np.percentile(selected[:, 2], 5) - 45)))
    return [lower_h, s_low, v_low], [upper_h, 255, 255]


def sample_hsv_bounds(frame: np.ndarray, x: int, y: int, radius: int = 6) -> tuple[list[int], list[int]]:
    """Build  safe HSV bounds from a patch selected in the GUI."""
    hsv = bgr_to_hsv(frame)
    height, width = hsv.shape[:2]
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    return _bounds_from_pixels(hsv[y0:y1, x0:x1].reshape(-1, 3))


def auto_sample_marker(frame: np.ndarray):
    """Find a compact saturated marker and return bounds plus its detection.

    Large colorful background regions are excluded. This provides a one-click
    starting point which the user can refine with the live HSV/area sliders.
    """
    hsv = bgr_to_hsv(frame)
    raw = ((hsv[..., 1] >= 75) & (hsv[..., 2] >= 65)).astype(np.uint8)
    cleaned = clean_mask(raw)
    candidates = find_blobs(cleaned, max(12, min(45, frame.shape[0] * frame.shape[1] // 5000)))
    frame_area = frame.shape[0] * frame.shape[1]
    best, best_score = None, -np.inf
    for detection in candidates:
        x0, y0, x1, y1 = detection.bbox
        box_area = max(1, (x1 - x0 + 1) * (y1 - y0 + 1))
        if detection.area > frame_area * 0.025 or min(x1 - x0 + 1, y1 - y0 + 1) < 3:
            continue
        pixels = hsv[detection.mask > 0]
        compactness = detection.area / box_area
        score = float(pixels[:, 1].mean()) * compactness
        if score > best_score:
            best, best_score = detection, score
    if best is None:
        return None
    return (*_bounds_from_pixels(hsv[best.mask > 0]), best)


class PointerStabilizer:
    """Responsive adaptive EMA with jitter deadzone and jump rejection."""

    def __init__(self, base_alpha: float = 0.55, deadzone: float = 1.35, max_jump: float = 230.0):
        # A candidate point for a valid jump must remain in place before switching.
        self.base_alpha = base_alpha
        self.deadzone = deadzone
        self.max_jump = max_jump
        self.position: np.ndarray | None = None
        self.missing = 0
        self._jump_candidate: np.ndarray | None = None

    def reset(self) -> None:
        """Clear the last position and treat the next sample as a fresh start."""
        self.position = None
        self.missing = 0
        self._jump_candidate = None

    def update(self, point: tuple[float, float] | None) -> tuple[float, float] | None:
        """Smooth one camera point while rejecting dust and accidental teleports."""
        if point is None:
            self.missing += 1
            return None if self.missing > 10 else (tuple(self.position) if self.position is not None else None)
        self.missing = 0
        measured = np.asarray(point, dtype=np.float64)
        if self.position is None:
            self.position = measured
            return tuple(measured)
        distance = float(np.linalg.norm(measured - self.position))
        if distance > self.max_jump:
            if self._jump_candidate is not None and np.linalg.norm(measured - self._jump_candidate) < 35:
                self.position = measured
                self._jump_candidate = None
            else:
                self._jump_candidate = measured
            return tuple(self.position)
        self._jump_candidate = None
        if distance < self.deadzone:
            return tuple(self.position)
        alpha = self.base_alpha + (1.0 - self.base_alpha) * min(distance / 65.0, 1.0)
        self.position = alpha * measured + (1.0 - alpha) * self.position
        return tuple(self.position)
