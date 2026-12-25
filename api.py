"""VibeCarInspector REST API.

Designed to be used directly from Postman with ``form-data`` requests.

Endpoints
---------
GET  /                    API information
GET  /health              Health check (does not load models)
POST /inspect/compare     Compare one "before" image with one "after" image
POST /inspect/multi       Compare several faces; each face key may be repeated
POST /inspect/multi-arrays Compare repeated before_images/after_images keys
"""

from __future__ import annotations

import os
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from pipeline import VibeCarInspector

app = FastAPI(
    title="VibeCarInspector API",
    description=(
        "API REST pour détecter si un véhicule a été endommagé entre un état "
        "AVANT et un état APRÈS. Tous les endpoints POST utilisent du "
        "form-data, directement compatible Postman."
    ),
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Lazy model loading: /health stays fast and Postman gets clear errors if a
# model/weight file is missing instead of the whole server failing to start.
# ---------------------------------------------------------------------------

_inspector: Optional[VibeCarInspector] = None
_yolo: Optional[object] = None
_yolo_weights = Path(
    os.environ.get(
        "VIBECAR_YOLO_WEIGHTS",
        str(Path.home() / ".cache" / "vibecar" / "yolov8n-seg.pt"),
    )
)


def get_inspector() -> VibeCarInspector:
    global _inspector
    if _inspector is None:
        print("[API] Chargement de DINOv2...")
        from pipeline import AutoImageProcessor, AutoModel

        processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        model = AutoModel.from_pretrained(
            "facebook/dinov2-base", attn_implementation="sdpa"
        )
        _inspector = VibeCarInspector(model=model, processor=processor)
        print("[API] DINOv2 prêt")
    return _inspector


def get_yolo() -> object:
    global _yolo
    if _yolo is None:
        if not _yolo_weights.exists():
            raise RuntimeError(
                f"Poids YOLO introuvables : {_yolo_weights}. "
                "Téléchargez yolov8n-seg.pt ou utilisez isolate_car=false."
            )
        print(f"[API] Chargement de YOLO ({_yolo_weights})...")
        from ultralytics import YOLO

        _yolo = YOLO(str(_yolo_weights))
        print("[API] YOLO prêt")
    return _yolo


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def read_image(file: UploadFile) -> np.ndarray:
    """Decode an uploaded file into a BGR OpenCV image."""
    data = file.file.read()
    file.file.seek(0)
    if not data:
        raise HTTPException(
            status_code=400,
            detail={"message": "Fichier vide", "filename": file.filename},
        )
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Impossible de décoder l'image (format non supporté)",
                "filename": file.filename,
            },
        )
    if min(img.shape[:2]) < 32:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Image trop petite (32x32 minimum)",
                "filename": file.filename,
                "size": list(img.shape[:2]),
            },
        )
    return img


def valid_files(files: Optional[List[UploadFile]]) -> List[UploadFile]:
    """Ignore empty form-data keys left by Postman."""
    return [
        f for f in (files or [])
        if getattr(f, "filename", None) and f.filename.strip()
    ]


def serialize_region(region: Any, status: str) -> Dict[str, Any]:
    return {
        "bbox": {"x": region.x, "y": region.y, "w": region.w, "h": region.h},
        "area_px": region.area,
        "score": round(float(region.score), 4),
        "status": status or "unknown",
    }


def serialize_result(result: Any) -> Dict[str, Any]:
    return {
        "damage_detected": bool(result.damage_detected),
        "summary": {
            "new_damages": len(result.new_damages),
            "existing_damages": len(result.existing_damages),
            "repaired_damages": len(result.repaired_damages),
            "total_regions": len(result.regions),
            "damage_delta": result.damage_delta,
        },
        "alignment": {
            "method": result.alignment.method,
            "matches": result.alignment.matches,
            "inliers": result.alignment.inliers,
        },
        "car_detected": bool(result.car_detected),
        "car_bbox": result.car_bbox,
        "regions": [
            serialize_region(region, status)
            for region, status in zip(result.regions, result.states)
        ],
        "timings_ms": {
            key: round(float(value) * 1000, 1)
            for key, value in result.times.items()
        },
    }


def run_inspection(
    before: UploadFile,
    after: UploadFile,
    similarity_threshold: float,
    min_anomaly_area: int,
    isolate_car: bool,
) -> Dict[str, Any]:
    """Run one before/after pair and return a JSON-serializable payload."""
    img_before = read_image(before)
    img_after = read_image(after)

    inspector = get_inspector()
    yolo = get_yolo() if isolate_car else None

    try:
        result = inspector.inspect(
            img_before,
            img_after,
            similarity_threshold=similarity_threshold,
            min_area_px=min_anomaly_area,
            yolo=yolo,
            isolate_car=isolate_car,
        )
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail={
                "message": str(exc),
                "type": type(exc).__name__,
                "hint": "Réessayez avec isolate_car=false ou des images de même résolution.",
            },
        ) from exc

    return serialize_result(result)


def aggregate(details: List[Dict[str, Any]], vehicle_id: Optional[str] = None) -> Dict[str, Any]:
    """Aggregate several face-level inspection results."""
    payload: Dict[str, Any] = {
        "damage_detected": any(d["damage_detected"] for d in details),
        "pairs_checked": len(details),
        "summary": {
            "new_damages": sum(d["summary"]["new_damages"] for d in details),
            "existing_damages": sum(d["summary"]["existing_damages"] for d in details),
            "repaired_damages": sum(d["summary"]["repaired_damages"] for d in details),
            "total_regions": sum(d["summary"]["total_regions"] for d in details),
        },
        "details": details,
    }
    if vehicle_id is not None:
        payload["vehicle_id"] = vehicle_id
        payload["faces_checked"] = len({d["face"] for d in details})
    return payload


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/", tags=["diagnostic"])
def root() -> Dict[str, Any]:
    return {
        "message": "VibeCarInspector API",
        "status": "ok",
        "docs": "/docs",
        "endpoints": ["/health", "/inspect/compare", "/inspect/multi", "/inspect/multi-arrays"],
    }


@app.get("/health", tags=["diagnostic"])
def health() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "models_loaded": _inspector is not None,
        "yolo_loaded": _yolo is not None,
    }


@app.post("/inspect/compare", tags=["inspection"])
async def inspect_compare(
    before: UploadFile = File(..., description="Photo AVANT (référence)"),
    after: UploadFile = File(..., description="Photo APRÈS (à inspecter)"),
    similarity_threshold: float = Form(0.08, ge=0.0, le=1.0),
    min_anomaly_area: int = Form(120, ge=16),
    isolate_car: bool = Form(True),
) -> Dict[str, Any]:
    """Comparer une image AVANT et une image APRÈS."""
    return run_inspection(
        before, after, similarity_threshold, min_anomaly_area, isolate_car
    )


@app.post("/inspect/multi", tags=["inspection"])
async def inspect_multi(
    vehicle_id: str = Form("vehicle-test"),
    before_front: List[UploadFile] = File(default=[], description="AVANT face avant (répétable)"),
    before_back: List[UploadFile] = File(default=[], description="AVANT face arrière (répétable)"),
    before_left: List[UploadFile] = File(default=[], description="AVANT côté gauche (répétable)"),
    before_right: List[UploadFile] = File(default=[], description="AVANT côté droit (répétable)"),
    after_front: List[UploadFile] = File(default=[], description="APRÈS face avant (répétable)"),
    after_back: List[UploadFile] = File(default=[], description="APRÈS face arrière (répétable)"),
    after_left: List[UploadFile] = File(default=[], description="APRÈS côté gauche (répétable)"),
    after_right: List[UploadFile] = File(default=[], description="APRÈS côté droit (répétable)"),
    similarity_threshold: float = Form(0.08, ge=0.0, le=1.0),
    min_anomaly_area: int = Form(120, ge=16),
    isolate_car: bool = Form(True),
) -> Dict[str, Any]:
    """Comparer plusieurs faces. Chaque clé peut être répétée dans Postman."""
    face_files: Dict[str, Tuple[List[UploadFile], List[UploadFile]]] = {
        "front": (valid_files(before_front), valid_files(after_front)),
        "back": (valid_files(before_back), valid_files(after_back)),
        "left": (valid_files(before_left), valid_files(after_left)),
        "right": (valid_files(before_right), valid_files(after_right)),
    }

    details: List[Dict[str, Any]] = []
    for face, (before_files, after_files) in face_files.items():
        for index, (before, after) in enumerate(
            zip(before_files, after_files), start=1
        ):
            payload = run_inspection(
                before, after, similarity_threshold, min_anomaly_area, isolate_car
            )
            payload["face"] = face
            payload["pair_index"] = index
            payload["before_filename"] = before.filename
            payload["after_filename"] = after.filename
            details.append(payload)

    if not details:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Aucune paire d'images valide reçue.",
                "hint": "Ajoutez au moins before_front et after_front dans le form-data.",
            },
        )

    return aggregate(details, vehicle_id=vehicle_id)


@app.post("/inspect/multi-arrays", tags=["inspection"])
async def inspect_multi_arrays(
    before_images: List[UploadFile] = File(default=[], description="Toutes les images AVANT (répétable)"),
    after_images: List[UploadFile] = File(default=[], description="Toutes les images APRÈS (répétable)"),
    faces: str = Form("front,back,left,right", description="Labels cyclés: front,back,left,right"),
    similarity_threshold: float = Form(0.08, ge=0.0, le=1.0),
    min_anomaly_area: int = Form(120, ge=16),
    isolate_car: bool = Form(True),
) -> Dict[str, Any]:
    """Comparer des listes d'images avec les mêmes clés répétées dans Postman."""
    before_files = valid_files(before_images)
    after_files = valid_files(after_images)
    if not before_files or not after_files:
        raise HTTPException(
            status_code=400,
            detail={"message": "before_images et after_images sont obligatoires."},
        )

    labels = [label.strip() for label in faces.split(",") if label.strip()]
    if not labels:
        labels = ["front"]

    details: List[Dict[str, Any]] = []
    for index, (before, after) in enumerate(zip(before_files, after_files), start=1):
        payload = run_inspection(
            before, after, similarity_threshold, min_anomaly_area, isolate_car
        )
        payload["face"] = labels[(index - 1) % len(labels)]
        payload["pair_index"] = index
        payload["before_filename"] = before.filename
        payload["after_filename"] = after.filename
        details.append(payload)

    return aggregate(details)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8080)
