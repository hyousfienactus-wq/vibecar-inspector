"""VibeCarInspector: DINOv2 latent-anomaly pipeline for car-body inspection.

Pipeline stages (ML best practices applied throughout):

  1. Spatial Alignment Engine  -- SIFT (nfeatures=5000) + MAGSAC++ homography,
     with affine / identity fallback so the pipeline never crashes on
     feature-poor frames.
  2. Visual Backbone           -- self-supervised ``facebook/dinov2-base``,
     dynamic resolution (448 px -> 32x32 patch grid), run under
     ``torch.inference_mode()``, ``eval()`` and FP16 on CUDA to cut VRAM usage
     and latency; patch embeddings come from the last hidden state.
  3. Latent Anomaly Map        -- absolute patch-level cosine distance with an
     absolute noise floor, Gaussian smoothing and zero-anchored display scaling
     (no min-max stretching), exposed as a JET heatmap.
  4. Thresholding & Contours   -- robust median + k*MAD segmentation on the
     absolute distance map, residual-based box refinement, and structural
     before/after attribution of new / repaired / existing damage.

All heavy tensors are released back to the GPU pool after use
(``torch.cuda.empty_cache``); numpy/cv2 stages stay vectorized.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
try:
    from transformers import AutoImageProcessor, AutoModel
except Exception:
    try:
        from transformers import AutoProcessor as AutoImageProcessor
        from transformers import AutoModel
    except Exception:
        try:
            from transformers import AutoFeatureExtractor as AutoImageProcessor
            from transformers import AutoModel
        except Exception:
            from transformers.models.auto.processing_auto import (
                AutoProcessor as AutoImageProcessor,
            )
            from transformers import AutoModel

# ---------------------------------------------------------------------------
# Component 4: region model
# ---------------------------------------------------------------------------

@dataclass
class AnomalyRegion:
    """Anomalous area expressed by a bounding box and a relative confidence."""

    x: int
    y: int
    w: int
    h: int
    score: float
    area: int

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


# ---------------------------------------------------------------------------
# Component 1: alignment artifacts
# ---------------------------------------------------------------------------

@dataclass
class AlignmentResult:
    """Outcome of the geometric alignment stage."""

    warped: np.ndarray
    matrix: Optional[np.ndarray]
    method: str  # "homography" | "affine" | "identity"
    keypoints_source: int
    keypoints_target: int
    matches: int
    inliers: int


# ---------------------------------------------------------------------------
# Final result container
# ---------------------------------------------------------------------------

@dataclass
class InspectionResult:
    """Everything produced for one (source, target) inspection pair."""

    warped: np.ndarray
    heatmap: np.ndarray
    mask: np.ndarray
    overlay: np.ndarray
    regions: List[AnomalyRegion]
    alignment: AlignmentResult
    car_detected: bool = False
    car_bbox: Optional[Tuple[int, int, int, int]] = None
    car_contour: Optional[np.ndarray] = None
    states: List[str] = field(default_factory=list)       # one tag per region
    new_damages: List[AnomalyRegion] = field(default_factory=list)
    existing_damages: List[AnomalyRegion] = field(default_factory=list)
    repaired_damages: List[AnomalyRegion] = field(default_factory=list)
    damage_detected: bool = False
    damage_delta: int = 0                                 # new - repaired
    times: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

DINOV2_MODEL: str = "facebook/dinov2-base"
DEFAULT_PATCH_SIZE: int = 14  # DINOv2 images are embeded on a 14px grid
SIFT_NFEATURES: int = 5000
LOWE_RATIO: float = 0.70
RANSAC_REPROJ_THRESH: float = 3.0
MIN_MATCHES_HOMOGRAPHY: int = 10
MIN_MATCHES_AFFINE: int = 4
EMBED_SIZE: int = 448  # 32x32 DINOv2 patch grid (4x finer than 224)
MIN_ABS_DISTANCE: float = 0.05  # cosine distance below this is alignment noise
EPS: float = 1e-9
_YOLO_CAR_CLASS: int = 2  # COCO class "car"
STATE_NEW = "new"
STATE_EXISTING = "existing"
STATE_REPAIRED = "repaired"
STATE_NOISE = "noise"


class VibeCarInspector:
    """End-to-end reference-vs-defect car body anomaly detection engine.

    Parameters
    ----------
    device:
        Explicit ``torch.device``. Defaults to CUDA > MPS > CPU.
    dtype:
        Explicit tensor dtype. Defaults to FP16 on CUDA, FP32 elsewhere.
    cache_dir:
        HuggingFace cache directory for model & processor weights.
    model:
        Pre-loaded DINOv2 ``AutoModel`` (used to avoid reloading weights
        inside Streamlit's ``@st.cache_resource``).
    processor:
        Pre-loaded image processor paired with ``model``.
    max_side:
        Longest edge (pixels) used for alignment / heatmap resolution.
    gaussian_sigma:
        Gaussian kernel sigma applied to the anomaly map (pixels).
    threshold_k:
        Multiplier of the MAD (median absolute deviation) for robust
        segmentation of the absolute cosine-distance map.
    embed_size:
        Square input side fed to DINOv2 (448 -> 32x32 patches, 616 -> 44x44).
    min_area_ratio:
        Minimum connected-component area, as a fraction of image area.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        cache_dir: Optional[str] = None,
        model: Optional[torch.nn.Module] = None,
        processor: Optional[object] = None,
        max_side: int = 1024,
        embed_size: int = EMBED_SIZE,
        gaussian_sigma: float = 1.5,
        threshold_k: float = 2.0,
        min_area_ratio: float = 5e-4,
        classify_ratio: float = 1.35,
        classify_floor: float = 0.5,
    ) -> None:
        self.max_side = max_side
        self.embed_size = embed_size
        self._letterbox: Optional[Tuple[int, int, int, int]] = None
        self.gaussian_sigma = gaussian_sigma
        self.threshold_k = threshold_k
        self.min_area_ratio = min_area_ratio
        self.classify_ratio = classify_ratio
        self.classify_floor = classify_floor

        self.device = device or self._resolve_device()
        self.dtype = dtype or self._resolve_dtype(self.device)
        print(f"[VibeCarInspector] device={self.device} dtype={self.dtype}")

        # -- Component 1: geometric primitives --------------------------------
        self._sift = cv2.SIFT_create(nfeatures=SIFT_NFEATURES)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)

        # -- Component 2: visual backbone -------------------------------------
        if model is None or processor is None:
            self.processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL, cache_dir=cache_dir)
            self.model = AutoModel.from_pretrained(
                DINOV2_MODEL, cache_dir=cache_dir, attn_implementation="sdpa"
            )
        else:
            self.processor = processor
            self.model = model
        self.model.to(self.device, dtype=self.dtype).eval()
        self._infer = torch.inference_mode()

        crop = getattr(self.processor, "crop_size", {"height": 224, "width": 224})
        self._base = int(crop.get("width", crop.get("height", 224)))
        self._patch = int(getattr(self.model.config, "patch_size", DEFAULT_PATCH_SIZE))
        self._grid = self.embed_size // self._patch
        self._warmup()

    # ------------------------------------------------------------------ utils

    @staticmethod
    def _resolve_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @staticmethod
    def _resolve_dtype(device: torch.device) -> torch.dtype:
        if device.type == "cuda":
            return torch.float16
        return torch.float32

    def _warmup(self) -> None:
        """Run one dummy forward pass so cuBLAS/cuDNN are latency-baked once."""
        with self._infer:
            dummy = torch.zeros(1, 3, self.embed_size, self.embed_size,
                                device=self.device, dtype=self.dtype)
            _ = self.model(dummy.pixel_values if hasattr(dummy, "pixel_values") else dummy)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _to_work(self, img_bgr: np.ndarray) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        if scale < 1.0:
            img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(img_bgr)

    def _release(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ comp 1

    def align(self, source: np.ndarray, target: np.ndarray) -> AlignmentResult:
        """Warp ``target`` into the geometry of ``source`` (SIFT+RANSAC).

        Falls back gracefully: homography -> affine -> identity. Never raises.
        """
        src, tgt = self._to_work(source), self._to_work(target)
        t = time.perf_counter()

        def fit_to_source(img: np.ndarray) -> np.ndarray:
            """Force every fallback image into the source geometry."""
            if img.shape[:2] == src.shape[:2]:
                return np.ascontiguousarray(img)
            return np.ascontiguousarray(
                cv2.resize(img, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LINEAR)
            )

        gray_s, gray_t = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY), cv2.cvtColor(tgt, cv2.COLOR_BGR2GRAY)
        kp_s, des_s = self._sift.detectAndCompute(gray_s, None)
        kp_t, des_t = self._sift.detectAndCompute(gray_t, None)

        result = AlignmentResult(
            warped=fit_to_source(tgt),
            matrix=None,
            method="identity",
            keypoints_source=0 if des_s is None else len(kp_s),
            keypoints_target=0 if des_t is None else len(kp_t),
            matches=0,
            inliers=0,
        )

        if des_s is None or des_t is None or len(des_s) < MIN_MATCHES_AFFINE or len(des_t) < MIN_MATCHES_AFFINE:
            result.warped = fit_to_source(tgt)
            print(f"[align] insufficient keypoints (src={result.keypoints_source}, "
                  f"tgt={result.keypoints_target}) -> identity fallback")
            return result

        raw = self._matcher.knnMatch(des_s, des_t, k=2)
        good = [m for m, n in raw if m.distance < LOWE_RATIO * n.distance]
        result.matches = len(good)

        if len(good) < MIN_MATCHES_HOMOGRAPHY:
            # Fallback 1: affine transform on the surviving correspondences.
            if len(good) >= MIN_MATCHES_AFFINE:
                pts_s = np.float32([kp_s[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                pts_t = np.float32([kp_t[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                M, inl = cv2.estimateAffinePartial2D(pts_t, pts_s, method=cv2.RANSAC)
                if M is not None and inl is not None and int(inl.sum()) >= MIN_MATCHES_AFFINE:
                    result.method, result.matrix, result.inliers = "affine", M, int(inl.sum())
                    result.warped = cv2.warpAffine(
                        tgt, M, (src.shape[1], src.shape[0]), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                else:
                    print(f"[align] affine fallback failed -> identity ({len(good)} matches)")
            else:
                print(f"[align] few matches ({len(good)}) -> identity fallback")
            return result

        # Nominal path: homography via MAGSAC++ (more robust to outlier matches).
        pts_s = np.float32([kp_s[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts_t = np.float32([kp_t[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        H, inl = cv2.findHomography(pts_t, pts_s, method, RANSAC_REPROJ_THRESH)

        if H is None or inl is None or int(inl.sum()) < MIN_MATCHES_AFFINE:
            print(f"[align] homography rejected -> identity fallback ({len(good)} matches)")
            return result

        result.method, result.matrix, result.inliers = "homography", H, int(inl.sum())
        result.warped = cv2.warpPerspective(
            tgt, H, (src.shape[1], src.shape[0]), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        print(f"[align] {result.method}: {len(good)} good / {result.inliers} inliers "
              f"({time.perf_counter() - t:.2f}s)")
        return result

    # ------------------------------------------------------------------ comp 2

    def embed(self, image_bgr: np.ndarray) -> torch.Tensor:
        """Return high-resolution DINOv2 patch embeddings from the last layer.

        The image is letterboxed to ``embed_size`` x ``embed_size`` (default
        448 -> 32x32 patches, 4x finer than 224) so small damages can be
        localized precisely without aspect-ratio distortion.
        """
        h, w = image_bgr.shape[:2]
        scale = self.embed_size / max(h, w)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        pad_y, pad_x = self.embed_size - nh, self.embed_size - nw
        if pad_y or pad_x:
            fill = tuple(int(v) for v in np.median(resized.reshape(-1, 3), axis=0))
            square = cv2.copyMakeBorder(
                resized, pad_y // 2, pad_y - pad_y // 2,
                pad_x // 2, pad_x - pad_x // 2,
                cv2.BORDER_CONSTANT, value=fill,
            )
        else:
            square = resized
        # Remember letterbox geometry so the patch grid can be mapped back
        # onto the original content without stretching the padding borders.
        self._letterbox = (pad_x // 2, pad_y // 2, nw, nh)
        rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, do_resize=False, do_center_crop=False,
                                return_tensors="pt")
        px = inputs.pixel_values.to(self.device, dtype=self.dtype)
        with self._infer:
            out = self.model(px)
            tokens = out.last_hidden_state  # (1, 1+N_patch, D); token 0 == [CLS]
            patches = tokens[:, 1:, :]
        emb = patches.reshape(self._grid, self._grid, -1).detach()
        return emb

    # ------------------------------------------------------------------ comp 3

    def anomaly_distance_map(
        self,
        emb_ref: torch.Tensor,
        emb_tgt: torch.Tensor,
        size: Optional[Tuple[int, int]] = None,
        distance_floor: float = 0.0,
    ) -> np.ndarray:
        """Absolute, smoothed patch-level cosine distance map (0..1 scale)."""
        a = F.normalize(emb_ref.float().reshape(-1, emb_ref.shape[-1]), dim=-1)
        b = F.normalize(emb_tgt.float().reshape(-1, emb_tgt.shape[-1]), dim=-1)
        cosine = (a * b).sum(dim=-1)
        distance = torch.clamp(1.0 - cosine, min=0.0, max=1.0)
        if distance_floor > 0.0:
            distance = distance.masked_fill(distance < distance_floor, 0.0)
        map_small = distance.reshape(self._grid, self._grid).cpu().numpy().astype(np.float32)
        # Remove letterbox padding in patch-grid coordinates before upscaling.
        lb = getattr(self, "_letterbox", None)
        if lb is not None:
            px0, py0, nw, nh = lb
            patch = self.embed_size / self._grid
            gx0 = int(round(px0 / patch))
            gy0 = int(round(py0 / patch))
            gw = max(1, min(self._grid - gx0, int(round(nw / patch))))
            gh = max(1, min(self._grid - gy0, int(round(nh / patch))))
            map_small = map_small[gy0 : gy0 + gh, gx0 : gx0 + gw]
        if size is None:
            size = (map_small.shape[0], map_small.shape[1])
        dist = cv2.resize(map_small, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(dist, (0, 0), self.gaussian_sigma).astype(np.float32)

    @staticmethod
    def heatmap_from_distance(dist: np.ndarray) -> np.ndarray:
        """Display heatmap in 0..1, scaled by the strongest *real* anomaly.

        Contrary to min-max stretching, the zero point stays at zero: two
        identical images produce a black heatmap instead of false red regions.
        """
        pos = dist[dist > 0]
        if pos.size < 8:
            return np.zeros_like(dist)
        hi = float(np.percentile(pos, 99))
        if hi < 1e-4:
            return np.zeros_like(dist)
        return np.clip(dist / hi, 0.0, 1.0).astype(np.float32)

    def anomaly_heatmap(
        self,
        emb_ref: torch.Tensor,
        emb_tgt: torch.Tensor,
        size: Optional[Tuple[int, int]] = None,
        distance_floor: float = 0.0,
    ) -> np.ndarray:
        """Patch-level cosine distance converted to a display heatmap."""
        dist = self.anomaly_distance_map(emb_ref, emb_tgt, size=size,
                                         distance_floor=distance_floor)
        return self.heatmap_from_distance(dist)

    def overlay(self, image_bgr: np.ndarray, heat: np.ndarray) -> np.ndarray:
        """Fuse the latent heatmap onto the image as a JET thermal overlay."""
        jet = cv2.applyColorMap(np.uint8(np.clip(heat, 0.0, 1.0) * 255.0), cv2.COLORMAP_JET)
        return cv2.addWeighted(image_bgr, 0.6, jet, 0.4, 0.0)

    # ------------------------------------------------------------------ comp 4

    def detect_regions(
        self,
        heat: np.ndarray,
        min_area_px: Optional[int] = None,
        raw_distance: Optional[np.ndarray] = None,
        abs_threshold: Optional[float] = None,
    ) -> Tuple[np.ndarray, List[AnomalyRegion]]:
        """Robust thresholding + connected components -> tight ranked bboxes.

        When ``raw_distance`` is given, the segmentation is driven by the
        absolute cosine distance (median + k*MAD), not by a stretched display
        heatmap: this removes false positives caused by alignment noise.
        """
        if raw_distance is not None:
            pos = raw_distance[raw_distance > 0]
            floor = max(abs_threshold or 0.0, MIN_ABS_DISTANCE * 0.5)
            if pos.size < 8:
                return np.zeros_like(raw_distance, dtype=np.uint8), []
            med = float(np.median(pos))
            mad = float(np.median(np.abs(pos - med))) * 1.4826
            thr = max(floor, med + self.threshold_k * mad)
            score_map = raw_distance
            scale = max(float(np.percentile(pos, 99)), floor * 2, EPS)
            binary = np.uint8(raw_distance > thr) * 255
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        else:
            thr = float(heat.mean()) + self.threshold_k * float(heat.std())
            score_map = heat
            scale = float(heat.max()) + EPS
            binary = np.uint8(heat > thr) * 255

        if min_area_px is not None:
            min_area = max(16, int(min_area_px))
        else:
            min_area = max(16, int(self.min_area_ratio * heat.shape[0] * heat.shape[1]))

        n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        regions: List[AnomalyRegion] = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < min_area:
                continue
            comp = binary[y : y + h, x : x + w] == 255
            if not comp.any():
                continue
            intensity = float(score_map[y : y + h, x : x + w][comp].mean())
            if raw_distance is not None and intensity < floor:
                continue
            score = min(1.0, intensity / scale)
            regions.append(AnomalyRegion(x=int(x), y=int(y), w=int(w), h=int(h),
                                         score=score, area=int(area)))

        regions.sort(key=lambda r: r.score, reverse=True)
        return binary, regions

    # ---------------------------------------------------- damage attribution

    @staticmethod
    def _refine_regions(
        img_before: np.ndarray,
        img_after: np.ndarray,
        regions: List[AnomalyRegion],
    ) -> List[AnomalyRegion]:
        """Tighten DINOv2 patch boxes using the aligned before/after pixel residual.

        DINOv2 embeddings localize damage at patch granularity (14 px in the
        embedding grid), which dilates boxes by ~20-40 px. Inside each candidate
        region only, we look at the actual structural change between the two
        aligned images and keep the connected component that overlaps the
        candidate the most. Global lighting or alignment drift cannot create
        new boxes here: refinement only shrinks/moves existing candidates.
        """
        if not regions:
            return regions
        h, w = img_before.shape[:2]
        gb = cv2.cvtColor(img_before, cv2.COLOR_BGR2GRAY)
        ga = cv2.cvtColor(img_after, cv2.COLOR_BGR2GRAY)
        diff = cv2.GaussianBlur(cv2.absdiff(gb, ga), (3, 3), 0)
        refined: List[AnomalyRegion] = []
        for r in regions:
            pad = 12
            x0, y0 = max(0, r.x - pad), max(0, r.y - pad)
            x1, y1 = min(w, r.x + r.w + pad), min(h, r.y + r.h + pad)
            roi = diff[y0:y1, x0:x1]
            if roi.size < 16:
                refined.append(r)
                continue
            otsu, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if otsu < 18:
                refined.append(r)  # weak pixel residual: trust the embedding box
                continue
            bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
            if n <= 1:
                refined.append(r)
                continue
            rx0, ry0 = max(0, r.x - x0), max(0, r.y - y0)
            rx1, ry1 = min(roi.shape[1], r.x + r.w - x0), min(roi.shape[0], r.y + r.h - y0)
            best, best_overlap = -1, 0
            for i in range(1, n):
                cx, cy, cw_, ch_, area = stats[i]
                ox0, oy0 = max(rx0, cx), max(ry0, cy)
                ox1, oy1 = min(rx1, cx + cw_), min(ry1, cy + ch_)
                overlap = max(0, ox1 - ox0) * max(0, oy1 - oy0)
                if overlap > best_overlap:
                    best, best_overlap = i, overlap
            if best < 0 or best_overlap < 16:
                refined.append(r)
                continue
            cx, cy, cw_, ch_, area = stats[best]
            cx0, cy0 = max(0, x0 + cx - 3), max(0, y0 + cy - 3)
            cx1, cy1 = min(w, x0 + cx + cw_ + 3), min(h, y0 + cy + ch_ + 3)
            nw_, nh_ = cx1 - cx0, cy1 - cy0
            if nw_ < 3 or nh_ < 3 or nw_ * nh_ < max(16, int(0.15 * r.area)):
                refined.append(r)
                continue
            refined.append(AnomalyRegion(x=int(cx0), y=int(cy0), w=int(nw_), h=int(nh_),
                                         score=r.score, area=int(nw_ * nh_)))
        return refined

    @staticmethod
    def _defectness(gray: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> float:
        """Structural disruption of the ROI relative to its surrounding body.

        A dent/scratch breaks the local appearance of the panel: its mean
        luminance differs from the surrounding ring and its edge energy rises.
        Comparing this score on both aligned images tells which side carries
        the defect (new, repaired) or whether both do (existing).
        """
        roi = gray[y0:y1, x0:x1]
        if roi.size == 0:
            return 0.0
        mask = np.zeros(gray.shape, np.uint8)
        mask[y0:y1, x0:x1] = 255
        ring = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) - mask
        ctx = float(gray[ring > 0].mean()) if np.any(ring > 0) else float(roi.mean())
        contrast = abs(float(roi.mean()) - ctx)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = float(cv2.magnitude(gx, gy)[y0:y1, x0:x1].mean())
        return contrast + 0.15 * grad + 0.25 * float(roi.std())

    @staticmethod
    def classify_damages(
        img_before: np.ndarray,
        img_after: np.ndarray,
        regions: List[AnomalyRegion],
        ratio_margin: float = 1.35,
        floor: float = 0.5,
    ) -> Tuple[List[str], List[AnomalyRegion], List[AnomalyRegion],
               List[AnomalyRegion], List[AnomalyRegion]]:
        """Attribute every differed region to before / after / both / noise.

        A differed region admits three explanations: a defect that appeared in
        the AFTER shot (new damage), a defect that was present in the BEFORE
        shot and is gone in the AFTER one (repaired), or a benign change
        (lighting / alignment residual). Looking at the two aligned images, a
        local disruption (damage) shows strong high-frequency energy on one
        side only. Per region, the damage-likeness ``d_before`` vs ``d_after``:

        * ``new``      -- ``d_after  >= ratio_margin * d_before``
        * ``repaired`` -- ``d_before >= ratio_margin * d_after``
        * ``existing`` -- similar energy, both sides above ``floor``
        * ``noise``    -- similar energy, both sides below ``floor`` (dropped)

        The verdict "damage detected" therefore only fires for regions whose
        defect appears in the AFTER image and not in the BEFORE one.
        """
        height, width = img_before.shape[:2]
        gray_b = cv2.cvtColor(img_before, cv2.COLOR_BGR2GRAY)
        gray_a = cv2.cvtColor(img_after, cv2.COLOR_BGR2GRAY)
        states: List[str] = []
        new_, existing, repaired = [], [], []
        legend = {STATE_NEW: new_, STATE_EXISTING: existing, STATE_REPAIRED: repaired}
        for r in regions:
            x0, y0 = max(0, r.x), max(0, r.y)
            x1, y1 = min(width, r.x + r.w), min(height, r.y + r.h)
            if x1 - x0 < 3 or y1 - y0 < 3:
                states.append(STATE_NOISE)
                continue
            d_before = VibeCarInspector._defectness(gray_b, x0, y0, x1, y1)
            d_after = VibeCarInspector._defectness(gray_a, x0, y0, x1, y1)
            if d_after >= ratio_margin * max(d_before, 1e-6):
                state = STATE_NEW
            elif d_before >= ratio_margin * max(d_after, 1e-6):
                state = STATE_REPAIRED
            elif max(d_before, d_after) >= floor:
                state = STATE_EXISTING
            else:
                state = STATE_NOISE
            states.append(state)
            if state != STATE_NOISE:
                legend[state].append(r)
        return states, new_, existing, repaired

    # ------------------------------------------------------------- entry point

    def segment_car(
        self, yolo: object, img_bgr: np.ndarray, conf: float = 0.25
    ) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray]]:
        """Detect the car and isolate the exact car body (frame).

        Returns ``(car_mask, frame_bbox, contour)``:

        * ``car_mask`` -- binary image of the car body. Holes are filled so the
          interior visible through the windows / windshield is neutralized, and
          the background outside the silhouette is fully removed.
        * ``frame_bbox`` -- tight bounding box of the car body (the exact frame,
          ``(x, y, w, h)`` in pixel coordinates).
        * ``contour`` -- ``(N, 1, 2)`` polygon outlining the carosserie.

        Returns ``None`` when no vehicle is detected.
        """
        h, w = img_bgr.shape[:2]
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        results = yolo.predict(rgb, verbose=False, classes=[_YOLO_CAR_CLASS], conf=conf)
        r = results[0]
        if r.masks is None or len(r) == 0 or r.boxes is None:
            return None
        idx = int(np.argmax([float(b.conf) for b in r.boxes]))
        mask = r.masks.data[idx].cpu().numpy().astype(np.float32)
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        car_mask = np.uint8(mask >= 0.5) * 255

        # Fill the holes (windows, windshield): what is seen through the glass
        # becomes car body, i.e. it is neutralized when the background is
        # blacked-out. A tight silhouette also fixes mask specks.
        car_mask = self._fill_holes(car_mask)
        car_mask = cv2.morphologyEx(car_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        car_mask = self._largest_component(car_mask)

        contours, _ = cv2.findContours(car_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 8 or bh < 8:
            return None
        pad = max(2, int(0.01 * max(bw, bh)))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        return car_mask, (int(x0), int(y0), int(x1), int(y1)), contour

    @staticmethod
    def _fill_holes(binary: np.ndarray) -> np.ndarray:
        """Enlarge ``binary`` with enclosed background areas (windows, specks).

        Enclosed = inverted components that do not touch the image border.
        """
        inv = np.uint8(binary == 0) * 255
        n, labels = cv2.connectedComponents(inv, connectivity=8)
        if n <= 1:
            return binary
        border_rows, border_cols = labels.shape[0] - 1, labels.shape[1] - 1
        fill = np.zeros_like(binary)
        for lab in range(1, n):
            ys, xs = np.where(labels == lab)
            if ys.size == 0:
                continue
            if (ys.min() == 0 or ys.max() == border_rows
                    or xs.min() == 0 or xs.max() == border_cols):
                continue
            fill[labels == lab] = 255
        return cv2.bitwise_or(binary, fill)

    @staticmethod
    def _largest_component(binary: np.ndarray) -> np.ndarray:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if n <= 1:
            return binary
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return np.uint8(labels == best) * 255

    @staticmethod
    def _apply_isolation(
        img_bgr: np.ndarray, car_mask: np.ndarray, box: Tuple[int, int, int, int]
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """Black-out the background outside the car mask, crop to the frame."""
        isolated = img_bgr.copy()
        isolated[car_mask == 0] = 0
        x0, y0, x1, y1 = box
        return isolated[y0:y1, x0:x1], (y0, x0)

    def inspect(
        self,
        source: np.ndarray,
        target: np.ndarray,
        similarity_threshold: float = 0.0,
        min_area_px: Optional[int] = None,
        yolo: Optional[object] = None,
        isolate_car: bool = True,
    ) -> InspectionResult:
        """Run the full pipeline on (reference, shot) image pair.

        Stage 0 (new) : when a YOLOv8-seg model is provided and ``isolate_car``
        is enabled, the vehicle is first detected, the background is removed
        and both images are cropped to the car frame. Anomalies are then only
        searched on the car body. Falls back to the full frame when the car is
        not detected.
        """
        times: Dict[str, float] = {}

        # Work on one canonical geometry: the reference image resized by max_side.
        # This prevents boolean-mask dimension mismatches when before/after images
        # have different resolutions (the cause of the 500 "558 vs 768" error).
        src = self._to_work(source)

        t0 = time.perf_counter()
        alignment = self.align(src, target)
        times["alignment"] = time.perf_counter() - t0

        car_mask: Optional[np.ndarray] = None
        box: Optional[Tuple[int, int, int, int]] = None
        contour: Optional[np.ndarray] = None
        if yolo is not None and isolate_car:
            seg = self.segment_car(yolo, src)
            if seg is None:
                print("[inspect] aucun véhicule détecté -> analyse plein cadre")
            else:
                car_mask, box, contour = seg
                print(f"[inspect] carrosserie isolée : cadre={box}")

        t0 = time.perf_counter()
        try:
            if car_mask is not None:
                if car_mask.shape[:2] != src.shape[:2]:
                    car_mask = cv2.resize(
                        car_mask, (src.shape[1], src.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                src_iso, offset = self._apply_isolation(src, car_mask, box)
                warped_iso, _ = self._apply_isolation(alignment.warped, car_mask, box)
                if src_iso.shape != warped_iso.shape:
                    h_c = min(src_iso.shape[0], warped_iso.shape[0])
                    w_c = min(src_iso.shape[1], warped_iso.shape[1])
                    src_iso = src_iso[:h_c, :w_c]
                    warped_iso = warped_iso[:h_c, :w_c]
                work = warped_iso
                emb_ref, emb_src = self.embed(src_iso), self.embed(warped_iso)
            else:
                work = alignment.warped
                offset = (0, 0)
                emb_ref, emb_src = self.embed(src), self.embed(alignment.warped)
            times["embedding"] = time.perf_counter() - t0

            t0 = time.perf_counter()
            dist_crop = self.anomaly_distance_map(
                emb_ref, emb_src,
                size=work.shape[:2],
                distance_floor=similarity_threshold,
            )
            heat_crop = self.heatmap_from_distance(dist_crop)
            mask_bin, regions = self.detect_regions(
                heat_crop, min_area_px=min_area_px,
                raw_distance=dist_crop, abs_threshold=similarity_threshold,
            )

            y_off, x_off = offset
            if offset != (0, 0) and heat_crop.shape[0] > 0 and heat_crop.shape[1] > 0:
                regions = [AnomalyRegion(x=r.x + x_off, y=r.y + y_off,
                                         w=r.w, h=r.h, score=r.score, area=r.area)
                           for r in regions]
                h_f, w_f = alignment.warped.shape[:2]
                heat = np.zeros((h_f, w_f), dtype=np.float32)
                y1 = min(y_off + heat_crop.shape[0], h_f)
                x1 = min(x_off + heat_crop.shape[1], w_f)
                if y1 > y_off and x1 > x_off:
                    heat[y_off:y1, x_off:x1] = heat_crop[:y1-y_off, :x1-x_off]
                mask = np.zeros((h_f, w_f), dtype=np.uint8)
                if y1 > y_off and x1 > x_off:
                    mask[y_off:y1, x_off:x1] = mask_bin[:y1 - y_off, :x1 - x_off]
            else:
                heat, mask = heat_crop, mask_bin
        except Exception as exc:
            # Defensive fallback: analyze the full aligned frame.
            print(f"[inspect] isolation failed ({exc}) -> full-frame fallback")
            work = alignment.warped
            offset = (0, 0)
            emb_ref, emb_src = self.embed(src), self.embed(alignment.warped)
            times["embedding"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            dist_crop = self.anomaly_distance_map(
                emb_ref, emb_src,
                size=work.shape[:2],
                distance_floor=similarity_threshold,
            )
            heat_crop = self.heatmap_from_distance(dist_crop)
            mask_bin, regions = self.detect_regions(
                heat_crop, min_area_px=min_area_px,
                raw_distance=dist_crop, abs_threshold=similarity_threshold,
            )
            heat, mask = heat_crop, mask_bin

        # Tighten DINOv2 patch boxes to the real structural change.
        regions = self._refine_regions(src, alignment.warped, regions)

        # Damage attribution: which image actually carries the defect?
        states: List[str] = []
        new_damages: List[AnomalyRegion] = []
        existing_damages: List[AnomalyRegion] = []
        repaired_damages: List[AnomalyRegion] = []
        if regions:
            states, new_damages, existing_damages, repaired_damages = self.classify_damages(
                src, alignment.warped, regions,
                ratio_margin=self.classify_ratio,
                floor=self.classify_floor,
            )

        damage_detected = len(new_damages) > 0
        damage_delta = len(new_damages) - len(repaired_damages)

        overlay = self.overlay(alignment.warped, heat)
        times["anomaly"] = time.perf_counter() - t0

        del emb_ref, emb_src
        self._release()

        car_bbox = None
        if box is not None:
            x0, y0, x1, y1 = box
            car_bbox = (x0, y0, x1 - x0, y1 - y0)

        return InspectionResult(
            warped=alignment.warped,
            heatmap=heat,
            mask=mask,
            overlay=overlay,
            regions=regions,
            alignment=alignment,
            car_detected=car_mask is not None,
            car_bbox=car_bbox,
            car_contour=contour,
            states=states,
            new_damages=new_damages,
            existing_damages=existing_damages,
            repaired_damages=repaired_damages,
            damage_detected=damage_detected,
            damage_delta=damage_delta,
            times=times,
        )

    # ------------------------------------------------------------------ files

    def inspect_files(self, source_path: str, target_path: str) -> InspectionResult:
        source = cv2.imread(source_path, cv2.IMREAD_COLOR)
        target = cv2.imread(target_path, cv2.IMREAD_COLOR)
        if source is None or target is None:
            raise FileNotFoundError(
                f"could not read images: {source_path=} / {target_path=} (is the file valid BGR?)"
            )
        return self.inspect(source, target)


def _demo() -> None:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="VibeCarInspector CLI demo")
    parser.add_argument("--source", required=True, help="reference (good) car photo")
    parser.add_argument("--target", required=True, help="car photo to inspect")
    parser.add_argument("--out", default="overlay.png", help="output overlay path")
    args = parser.parse_args()

    inspector = VibeCarInspector()
    result = inspector.inspect_files(args.source, args.target)

    print(f"alignment     : {result.alignment.method} "
          f"({result.alignment.inliers}/{result.alignment.matches} inliers)")
    print(f"anomaly score : top region = "
          f"{result.regions[0].score:.3f} @ {result.regions[0].bbox}" if result.regions else "none")
    print(f"regions       : {len(result.regions)}")
    cv2.imwrite(args.out, result.overlay)
    print(f"overlay saved : {os.path.abspath(args.out)}")


if __name__ == "__main__":
    _demo()