"""VibeCarInspector --- Streamlit orchestration & visual dashboard.

Responsibilities
----------------
1. Model lifecycle : DINOv2 backbone + YOLOv8-seg cached once via
   ``@st.cache_resource``; runtime AI metrics in the sidebar (device, VRAM,
   per-inference latency).
2. Car isolation (stage 0) : YOLO instance segmentation detects the vehicle,
   removes the background and restricts the analysis to the car frame.
3. Interactive hyperparameters (sidebar) : cosine similarity threshold,
   Gaussian kernel size, minimum anomaly area.
4. Visual dashboard (dark) : 3 views (original source / aligned target /
   semantic anomaly heatmap), global severity from the heatmap distribution,
   anomaly summary table (bbox, area, severity score).
5. Export : downloadable synthetic PDF report (+ CSV table).
"""

from __future__ import annotations

import io
import os
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import numpy as np
import streamlit as st
import torch
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

from pipeline import AnomalyRegion, VibeCarInspector  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CACHE_WEIGHTS = os.path.join(os.path.expanduser("~"), ".cache", "vibecar")
_YOLO_WEIGHTS = os.path.join(_CACHE_WEIGHTS, "yolov8n-seg.pt")
_ACCENT = "#00d8ff"

st.set_page_config(
    page_title="VibeCarInspector",
    page_icon=":desktop_computer:",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    f"<style>h1,h2,h3,div[data-testid='stMetricValue']{{"
    f"color:{_ACCENT};}}</style>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Model lifecycle (loaded exactly once, then reused)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Chargement du backbone DINOv2...")
def load_backbone() -> Tuple[object, object]:
    """DINOv2 (processor + AutoModel). Network fetch happens only here."""
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained(
        "facebook/dinov2-base", attn_implementation="sdpa"
    )
    return processor, model


@st.cache_resource(show_spinner="Chargement de YOLOv8-seg...")
def load_yolo() -> object:
    """YOLOv8 tiny instance-segmentation (weights fetched once)."""
    from ultralytics import YOLO

    return YOLO(_YOLO_WEIGHTS)


# ---------------------------------------------------------------------------
# Helpers : runtime metrics
# ---------------------------------------------------------------------------


def runtime_metrics() -> Tuple[str, str]:
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        name = torch.cuda.get_device_name(0).split("Max-Q")[0].strip()
        return f"CUDA - {name}", f"{total_b / 1e9:.1f} GB  (libre {free_b / 1e9:.1f})"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "MPS (Apple Silicon)", "n/a"
    return "CPU", "n/a"


def ksize_to_sigma(k: int) -> float:
    """OpenCV convention: sigma inferred from a (0,0) kernel size."""
    return 0.3 * ((k - 1) * 0.5 - 1) + 0.8


# ---------------------------------------------------------------------------
# Helpers : images
# ---------------------------------------------------------------------------


def decode_upload(up: Any) -> np.ndarray:
    data = np.frombuffer(up.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Impossible de décoder {up.name}")
    return img


def png_bytes(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("encodage PNG impossible")
    return buf.tobytes()


def draw_regions(img: np.ndarray, regions: List[AnomalyRegion]) -> np.ndarray:
    out = img.copy()
    for r in regions:
        x, y, w, h = r.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 216, 255), 2)
        label = f"{r.score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x, y - th - 6), (x + tw + 6, y), (0, 216, 255), -1)
        cv2.putText(out, label, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 14, 20), 1)
    return out


def draw_car_frame(
    img: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]] = None,
    contour: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Draw the exact carosserie outline + the tight car frame."""
    if bbox is None and contour is None:
        return img
    out = img.copy()
    if contour is not None and len(contour) >= 2:
        cv2.polylines(out, [contour.reshape(-1, 1, 2).astype(int)], True, (0, 255, 128), 2)
    if bbox is not None:
        x, y, w, h = bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 1)
        cv2.putText(out, "CADRE CARROSSERIE", (x + 6, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 128), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Helpers : severity + exports
# ---------------------------------------------------------------------------


def severity_stats(
    heat: np.ndarray, floor: float
) -> Tuple[float, float, float, float]:
    sel = heat[heat >= floor]
    if sel.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    mass = float(sel.mean())
    coverage = float((heat >= floor).mean())
    p95 = float(np.percentile(heat, 95)) if heat.size else 0.0
    severity = 100.0 * min(1.0, 0.65 * mass + 0.35 * coverage)
    return severity, mass, coverage, p95


def build_pdf_report(meta: Dict[str, str], rows: List[List[Any]],
                     severity: float, heat_png: bytes, overlay_png: bytes) -> bytes:
    """Pure reportlab synthesis, kept executable outside Streamlit."""
    from io import BytesIO

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        HRFlowable, Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
    )

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            rightMargin=1.5 * cm, leftMargin=1.5 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    styles = getSampleStyleSheet()
    title = ParagraphStyle("Title", parent=styles["Title"], textColor=colors.HexColor("#0e1117"))
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=colors.HexColor("#0e1117"))

    story = [
        Paragraph("VibeCarInspector - Rapport d'inspection", title),
        Spacer(1, 0.3 * cm),
        Paragraph(f"Severite globale : <b>{severity:.1f} / 100</b>", h2),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#00d8ff")),
        Spacer(1, 0.3 * cm),
    ]
    for k, v in meta.items():
        story.append(Paragraph(f"<b>{k} :</b> {v}", styles["BodyText"]))
    story.append(Spacer(1, 0.4 * cm))

    data = [["#", "Bbox (x, y, w, h)", "Surface (px)", "Score", "Nature"]]
    data += rows
    tbl = Table(data, colWidths=[1.2 * cm, 4.4 * cm, 2.6 * cm, 2.4 * cm, 3.4 * cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0e1117")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9aa4b2")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f7")]),
    ]))
    story += [tbl, Spacer(1, 0.5 * cm)]

    story.append(Image(BytesIO(heat_png), width=14 * cm, height=14 * cm * 3 / 4))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Image(BytesIO(overlay_png), width=14 * cm, height=14 * cm * 3 / 4))

    doc.build(story)
    return buf.getvalue()


def build_csv(rows: List[List[Any]]) -> str:
    lines = ["#;bbox_x;bbox_y;bbox_w;bbox_h;surface_px;score;nature"]
    for i, r in enumerate(rows, 1):
        x, y, w, h = map(int, r[1][1:-1].split(","))
        lines.append(f"{i};{x};{y};{w};{h};{int(r[2])};{float(r[3]):.3f};{r[4]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header(":rocket: Runtime AI")
    device_label, vram = runtime_metrics()
    last_ms = st.session_state.get("vibecar_last_ms")
    c1, c2, c3 = st.columns(3)
    c1.metric("Device", device_label.split(" - ")[0])
    c2.metric("VRAM", vram, help="VRAM loadée (utilisée totale)")
    c3.metric("Inférence", f"{last_ms:.0f} ms" if last_ms else "--")

    st.divider()
    st.header(":gear: Hyperparamètres")
    similarity_threshold = st.slider(
        "Similarity Threshold",
        min_value=0.0, max_value=1.0, value=0.08, step=0.01,
        help="Seuil de coupure de la distance cosinus : les patchs dont la "
             "distance est sous ce seuil sont considérés comme conformes.",
    )
    gaussian_ksize = st.selectbox(
        "Gaussian Kernel Size", options=[3, 5, 7, 9, 11], index=1,
        help="Taille du noyau de lissage appliqué sur la Heatmap.",
    )
    min_anomaly_area = st.number_input(
        "Minimum Anomaly Area (px)", min_value=16, value=120, step=8,
        help="Surface minimale pour conserver une anomalie (ignore le bruit).",
    )
    filter_car = st.checkbox(
        "Détecter le véhicule & supprimer le background (YOLO)", value=True,
        help="Etape 0 : segmente la carrosserie, masque le decor et analyse "
             "uniquement le cadre de la voiture.",
    )

    st.divider()
    st.header(":camera: Acquisition")
    up_src = st.file_uploader("Photo départ (référence)", type=["jpg", "jpeg", "png", "webp"])
    up_tgt = st.file_uploader("Photo retour (à inspecter)", type=["jpg", "jpeg", "png", "webp"])
    run_clicked = st.button(":mag: Lancer l'analyse", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------------

st.title("VibeCarInspector - Contrôle carrosserie par embeddings sémantiques")

if not run_clicked and "vibecar_result" not in st.session_state:
    st.info("Chargez une paire d'images (départ / retour) puis lancez l'analyse.",
            icon=":material/photo_library:")
    st.stop()

if run_clicked:
    if up_src is None or up_tgt is None:
        st.error("Les deux photos (départ et retour) sont requises.")
        st.stop()
    with st.spinner("Campagne d'inspection en cours..."):
        t0 = time.perf_counter()
        inspector = VibeCarInspector(
            model=load_backbone()[1],
            processor=load_backbone()[0],
            gaussian_sigma=ksize_to_sigma(gaussian_ksize),
            min_area_ratio=min_anomaly_area / (1024 * 1024),
        )
        source_img = decode_upload(up_src)
        target_img = decode_upload(up_tgt)
        yolo = load_yolo() if filter_car else None
        result = inspector.inspect(
            source_img, target_img,
            similarity_threshold=similarity_threshold,
            min_area_px=min_anomaly_area,
            yolo=yolo,
            isolate_car=filter_car,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1e3

        if filter_car and not result.car_detected:
            st.warning("YOLO n'a pas détecté de véhicule : analyse plein cadre.")

        severity, mass, coverage, p95 = severity_stats(result.heatmap, similarity_threshold)

        st.session_state.update({
            "vibecar_result": result,
            "vibecar_source": source_img,
            "vibecar_stats": {"severity": severity, "mass": mass,
                              "coverage": coverage, "p95": p95},
            "vibecar_params": {
                "similarity_threshold": similarity_threshold,
                "gaussian_ksize": gaussian_ksize,
                "min_anomaly_area": min_anomaly_area,
                "filter_car": filter_car,
            },
            "vibecar_last_ms": elapsed_ms,
        })
        st.rerun()

result = st.session_state["vibecar_result"]
params = st.session_state["vibecar_params"]
stats = st.session_state["vibecar_stats"]
severity, mass, coverage, p95 = stats["severity"], stats["mass"], stats["coverage"], stats["p95"]
source_img = st.session_state["vibecar_source"]

# --- Vue 1/2/3 : départ, retour aligné, heatmap ---------------------------------

view_source = draw_regions(draw_car_frame(source_img, result.car_bbox, result.car_contour), result.regions)
view_overlay = draw_regions(result.overlay, result.regions)
heat_rgb = cv2.applyColorMap(np.uint8(result.heatmap * 255), cv2.COLORMAP_JET)

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.subheader("1. Photo départ originale")
    st.image(png_bytes(view_source), width="stretch")
with col_b:
    st.subheader("2. Photo retour alignée")
    st.image(png_bytes(result.warped), width="stretch")
with col_c:
    st.subheader("3. Heatmap anomalies sémantiques")
    st.image(png_bytes(heat_rgb), width="stretch")

st.divider()

# --- Verdict avant / après ---------------------------------------------------

if result.damage_detected:
    st.error(
        f":triangular_flag_on_post: **DOMMAGE DÉTECTÉ** — {len(result.new_damages)} "
        f"nouveau(x) dommage(s) présent(s) après, absent(s) avant.",
        icon=":material/report:",
    )
else:
    st.success(
        ":white_check_mark: **AUCUN NOUVEAU DOMMAGE** — états avant/après identiques.",
        icon=":material/verified:",
    )
if result.existing_damages or result.repaired_damages:
    st.caption(
        f":recycle: {len(result.existing_damages)} pré-existant(s) confirmé(s)  ·  "
        f":guard: {len(result.repaired_damages)} réparé(s) / absent(s) après"
    )

# --- Métriques ---------------------------------------------------------------

m1, m2, m3, m4 = st.columns(4)
m1.metric("Nouveaux dommages", len(result.new_damages))
m2.metric("Pré-existants", len(result.existing_damages))
m3.metric("Réparés", len(result.repaired_damages))
max_new = max((r.score for r in result.new_damages), default=0.0)
m4.metric("Sévérité max (nouveau)", f"{max_new:.3f}",
          help="Score d'anomalie le plus élevé parmi les nouveaux dommages.")

st.subheader(":fire: Diagnostique combiné")
col1, col2 = st.columns(2)
with col1:
    st.image(png_bytes(view_overlay), caption="Overlay thermique + délimitations", width="stretch")
with col2:
    st.image(png_bytes(view_source), caption="Photo départ + cadre véhicule + anomalies", width="stretch")

st.divider()

# --- Table récapitulative ------------------------------------------------------

ST_LABELS = {
    "new": "nouveau après",
    "existing": "pré-existant",
    "repaired": "réparé",
    "noise": "bruit / éclairage",
}
ST_COLORS = {
    "new": ("#d4342a", "#ffffff"),
    "existing": ("#f0b22d", "#1c2128"),
    "repaired": ("#2ea043", "#ffffff"),
    "noise": ("#6e7781", "#ffffff"),
}
st.subheader(f":clipboard: Régions de changement détectées ({len(result.regions)})")
table_rows = [[i, f"({r.x}, {r.y}, {r.w}, {r.h})", r.area, round(r.score, 3),
               ST_LABELS.get(s, s)]
              for i, (r, s) in enumerate(zip(result.regions, result.states), 1)]
if table_rows:
    st.dataframe(
        table_rows,
        column_config={
            0: st.column_config.NumberColumn("#"),
            1: st.column_config.TextColumn("Bounding Box (x, y, w, h)"),
            2: st.column_config.NumberColumn("Surface (px)"),
            3: st.column_config.ProgressColumn("Score de changement", min_value=0.0, max_value=1.0),
            4: st.column_config.TextColumn("Nature", width="medium"),
        },
        width="stretch", hide_index=True,
    )
else:
    st.success("Aucune différence au-dessus du seuil : les deux états correspondent.",
               icon=":material/check:")

# --- Export ---------------------------------------------------------------------

st.divider()
st.subheader(":inbox_tray: Export")

meta = {
    "Device": device_label,
    "VRAM": vram,
    "Temps d'inférence": f"{st.session_state['vibecar_last_ms']:.0f} ms",
    "Verdict": ("DOMMAGE DÉTECTE" if result.damage_detected else "AUCUN DOMMAGE NOUVEAU"),
    "Nouveaux dommages": f"{len(result.new_damages)}",
    "Pré-existants": f"{len(result.existing_damages)}",
    "Réparés": f"{len(result.repaired_damages)}",
    "Similarity threshold": f"{params['similarity_threshold']}",
    "Gaussian kernel": f"{params['gaussian_ksize']}",
    "Minimum anomaly area": f"{params['min_anomaly_area']} px",
    "Cadre véhicule": (f"détecté à {result.car_bbox}"
                       if result.car_bbox else ("non détecté - plein cadre"
                                                if params["filter_car"] else "non utilisé")),
    "Alignement": f"{result.alignment.method} ({result.alignment.inliers}/{result.alignment.matches} inliers)",
}
export_rows = [[idx, f"({r.x}, {r.y}, {r.w}, {r.h})", r.area, round(r.score, 3),
                ST_LABELS.get(s, s)]
               for idx, (r, s) in enumerate(zip(result.regions, result.states), 1)]

pdf = build_pdf_report(meta, export_rows, severity,
                       png_bytes(heat_rgb), png_bytes(view_overlay))
st.download_button(
    ":page_facing_up: Télécharger le rapport PDF",
    data=pdf, file_name="rapport_inspection_vibecar.pdf", mime="application/pdf",
    width="stretch",
)
st.download_button(
    ":chart_with_upwards_trend: Exporter la table (CSV)",
    data=build_csv(export_rows).encode("utf-8"),
    file_name="anomalies_vibecar.csv", mime="text/csv",
)