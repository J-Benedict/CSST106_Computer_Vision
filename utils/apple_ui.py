"""Original Apple Cupertino / VisionOS inspired design system for CSST106."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANUALS_DIR = PROJECT_ROOT / "assets" / "manuals"
FIGURES_DIR = PROJECT_ROOT / "assets" / "report_figures"
SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"
REPORT_DOCX_PATH = PROJECT_ROOT / "CSST106_Lab_Report.docx"
GITHUB_REPO_URL = "https://github.com/J-Benedict/CSST106_Computer_Vision"

LAB_CATALOG: List[Dict[str, object]] = [
    {
        "id": "lab_01",
        "num": "01",
        "badge": "Module 01",
        "week": "Weeks 1–2",
        "category": "Image Processing",
        "accent": "#0A84FF",
        "icon": "image",
        "short_title": "Image Manipulation",
        "title": "Digital Image Representation & Manipulation",
        "description": (
            "Inspect 2D/3D NumPy pixel tensors, compare BGR vs. RGB channel planes, "
            "paint live pixel patches, and execute interactive ROI cropping, true-scale resizing, and rotation."
        ),
        "pipeline": ["BGR / RGB Tensor", "Live Patch & ROI Slice", "True-Scale & Affine Rotate"],
        "highlights": [
            "Real-time ROI crop, true-scale resize viewport & 8× interpolation loupe",
            "Interactive (x, y) pixel crosshair & live RGB patch painter",
            "BGR vs. RGB channel plane splitter & 2D grayscale conversion",
        ],
        "preview_fig": "lab1_summary.png",
        "manual_file": "Lab_01_Manual.docx",
    },
    {
        "id": "lab_02",
        "num": "02",
        "badge": "Module 02",
        "week": "Weeks 3–4",
        "category": "Image Processing",
        "accent": "#5E5CE6",
        "icon": "wave",
        "short_title": "Sobel & Canny Edges",
        "title": "Edge Detection: Sobel Gradients vs. Canny",
        "description": (
            "Suppress high-frequency noise with Gaussian smoothing, compute 64-bit directional "
            "Sobel X/Y magnitudes, and tune Canny NMS hysteresis thresholds."
        ),
        "pipeline": ["Gaussian Smoothing", "Sobel X / Y Magnitude", "Canny NMS & Hysteresis"],
        "highlights": [
            "Configurable Gaussian blur & Sobel derivative kernels (CV_64F → uint8)",
            "Interactive Canny T1/T2 hysteresis thresholding with live density readout",
            "6-panel edge comparison & execution latency benchmark",
        ],
        "preview_fig": "lab2_summary.png",
        "manual_file": "Lab_02_Manual.docx",
    },
    {
        "id": "lab_03",
        "num": "03",
        "badge": "Module 03",
        "week": "Weeks 4–5",
        "category": "Image Processing",
        "accent": "#30D158",
        "icon": "bars",
        "short_title": "Histogram & CLAHE",
        "title": "Histogram Equalization & Contrast Studio",
        "description": (
            "Redistribute compressed intensities via global equalization (Grayscale & YUV luminance), "
            "percentile linear stretching, and tile-based adaptive CLAHE with live CDF plots."
        ),
        "pipeline": ["Gray / YUV Luminance", "Global Eq & Stretch", "Adaptive CLAHE + CDF"],
        "highlights": [
            "Color-preserving YUV luminance (Y) equalization vs. Grayscale mode",
            "Live percentile linear stretching (α gain, β bias) & CLAHE tile tuning",
            "4-panel intensity histograms, normalized CDF curves & Shannon entropy",
        ],
        "preview_fig": "lab3_gray_summary.png",
        "manual_file": "Lab_03_Manual.docx",
    },
    {
        "id": "lab_04",
        "num": "04",
        "badge": "Module 04",
        "week": "Week 6",
        "category": "Features & ML",
        "accent": "#FF9F0A",
        "icon": "nodes",
        "short_title": "SURF, SIFT & ORB",
        "title": "Local Feature Detection & Descriptor Matching",
        "description": (
            "Detect scale- and orientation-invariant keypoints with SURF (and upright U-SURF), "
            "filter correspondences via Lowe's ratio test, and benchmark against SIFT and ORB."
        ),
        "pipeline": ["Hessian / DoG Keypoints", "64-D / 128-D / Binary", "Lowe Ratio Matching"],
        "highlights": [
            "Crash-safe SURF & U-SURF engine with interactive Hessian threshold",
            "Rich keypoint scale/angle visualization & cross-image matching",
            "Head-to-head speed & match count benchmark: SURF vs. SIFT vs. ORB",
        ],
        "preview_fig": "lab4_summary.png",
        "manual_file": "Lab_04_Manual.docx",
    },
    {
        "id": "lab_05",
        "num": "05",
        "badge": "Module 05",
        "week": "Weeks 7–8",
        "category": "Features & ML",
        "accent": "#BF5AF2",
        "icon": "face",
        "short_title": "PCA Eigenfaces",
        "title": "Facial Recognition via PCA Eigenfaces & SVM",
        "description": (
            "Compress 1,850-D LFW portraits into orthogonal Eigenfaces using randomized whitened PCA, "
            "identify the 90% variance threshold (k=85), and classify identities with an RBF SVM."
        ),
        "pipeline": ["LFW 1,850-D Faces", "Whitened PCA Basis", "RBF SVM & Failure Audit"],
        "highlights": [
            "First 12 Eigenfaces gallery & First 3 vs. Last 3 structural comparison",
            "Cumulative Explained Variance curve with programmatic 90% threshold",
            "RBF SVM confusion matrix & automated misclassification gallery",
        ],
        "preview_fig": "lab5_eigenfaces.png",
        "manual_file": "Lab_05_Manual.docx",
    },
    {
        "id": "lab_06",
        "num": "06",
        "badge": "Module 06",
        "week": "Weeks 8–9",
        "category": "Deep Learning",
        "accent": "#FF375F",
        "icon": "focus",
        "short_title": "YOLOv11 Detection",
        "title": "Real-Time Object Detection with YOLOv11",
        "description": (
            "Run single-stage YOLOv11n inference across images, video streams, and webcam snapshots, "
            "verify normalized YOLO dataset annotations, and execute custom fine-tuning & validation."
        ),
        "pipeline": ["Image / Video / Camera", "YOLOv11n NMS", "Custom Train & mAP Val"],
        "highlights": [
            "Interactive Confidence & IoU NMS sliders for images, video & webcam",
            "Custom 3-class YOLO dataset explorer with ground-truth box verifier",
            "Live YOLOv11n transfer learning & Precision / Recall / mAP@50 runner",
        ],
        "preview_fig": "lab6_summary.png",
        "manual_file": "Lab_06_Manual.docx",
    },
    {
        "id": "lab_07",
        "num": "07",
        "badge": "Module 07",
        "week": "Week 13",
        "category": "Deep Learning",
        "accent": "#64D2FF",
        "icon": "layers",
        "short_title": "Image Segmentation",
        "title": "Classical & Deep Semantic Image Segmentation",
        "description": (
            "Compare Otsu & Adaptive thresholding, seed-based Region Growing, marker Watershed "
            "for touching objects, Canny contours, and DeepLabV3 pixel-level semantic parsing."
        ),
        "pipeline": ["Otsu / Adaptive / Canny", "Region Grow & Watershed", "DeepLabV3 + IoU Audit"],
        "highlights": [
            "Interactive seed (x, y) Region Growing & Distance-Transform Watershed",
            "Quantitative IoU (Jaccard), Dice & runtime benchmark against ground truth",
            "Pre-trained DeepLabV3-MobileNetV3 semantic scene mask & class legend",
        ],
        "preview_fig": "lab7_classical.png",
        "manual_file": "Lab_07_Manual.docx",
    },
]

LAB_BY_ID: Dict[str, Dict[str, object]] = {str(item["id"]): item for item in LAB_CATALOG}

_SVG_PATHS: Dict[str, str] = {
    "aperture": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="m14.31 8 5.74 9.94M9.69 8h11.48M7.38 12l5.74-9.94'
        'M9.69 16 3.95 6.06M14.31 16H2.83m13.79-4-5.74 9.94"/>'
    ),
    "image": (
        '<rect width="18" height="18" x="3" y="3" rx="3"/>'
        '<circle cx="9" cy="9" r="2"/>'
        '<path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>'
    ),
    "wave": '<polyline points="22 12 18 12 15 20 9 4 6 12 2 12"/>',
    "bars": (
        '<line x1="18" x2="18" y1="20" y2="10"/>'
        '<line x1="12" x2="12" y1="20" y2="4"/>'
        '<line x1="6" x2="6" y1="20" y2="14"/>'
    ),
    "nodes": (
        '<circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="6" r="2.5"/>'
        '<circle cx="12" cy="18" r="2.5"/><path d="M8.2 7.5 11 15.8"/>'
        '<path d="M15.8 7.5 13 15.8"/><path d="M8.5 6h7"/>'
    ),
    "face": (
        '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
        '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
        '<path d="M9 10h.01"/><path d="M15 10h.01"/>'
        '<path d="M9.5 15a3.5 3.5 0 0 0 5 0"/>'
    ),
    "focus": (
        '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
        '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
        '<rect x="7.5" y="7.5" width="9" height="9" rx="1.5"/>'
    ),
    "layers": '<circle cx="10" cy="10" r="6"/><circle cx="14.5" cy="14.5" r="6"/>',
}


def get_svg_icon(name: str, color: str, size: int = 20) -> str:
    """Return crisp inline SVG icon markup."""
    body = _SVG_PATHS.get(name, _SVG_PATHS["aperture"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    )


@st.cache_data(show_spinner=False)
def load_doc_bytes(path_str: str) -> Optional[bytes]:
    """Load and cache .docx bytes for instant download buttons."""
    p = Path(path_str)
    if p.exists():
        return p.read_bytes()
    return None


def _theme_tokens(theme: str) -> Dict[str, str]:
    """Return authentic Apple VisionOS / macOS Dark or Light design tokens."""
    if theme == "light":
        return {
            "bg_main": "#F5F5F7",
            "orb_1": "rgba(10, 132, 255, 0.08)",
            "orb_2": "rgba(191, 90, 242, 0.06)",
            "surface": "rgba(255, 255, 255, 0.78)",
            "surface_elevated": "rgba(255, 255, 255, 0.92)",
            "sidebar_bg": "#ECECEE",
            "border": "rgba(0, 0, 0, 0.08)",
            "border_strong": "rgba(0, 0, 0, 0.12)",
            "text_primary": "#1D1D1F",
            "text_secondary": "#424245",
            "text_muted": "#6E6E73",
            "pill_bg": "rgba(0, 0, 0, 0.045)",
            "pill_border": "rgba(0, 0, 0, 0.08)",
            "pill_text": "#3A3A3C",
            "btn_active_bg": "linear-gradient(135deg, rgba(10, 132, 255, 0.20) 0%, rgba(56, 189, 248, 0.12) 100%)",
            "btn_active_border": "rgba(10, 132, 255, 0.52)",
            "btn_active_text": "#0055B3",
            "btn_active_glow": "0 4px 16px rgba(10, 132, 255, 0.18), inset 0 1px 0 rgba(255, 255, 255, 0.75)",
            "btn_dim_bg": "rgba(0, 0, 0, 0.03)",
            "btn_dim_border": "rgba(0, 0, 0, 0.07)",
            "btn_dim_text": "rgba(29, 29, 31, 0.50)",
            "btn_hover_bg": "rgba(0, 0, 0, 0.065)",
            "btn_hover_text": "#1D1D1F",
            "tab_track": "rgba(118, 118, 128, 0.10)",
            "tab_active": "rgba(255, 255, 255, 0.94)",
            "shadow": "0 10px 30px rgba(0, 0, 0, 0.05)",
            "inset_hl": "inset 0 1px 0 rgba(255, 255, 255, 0.8)",
            "input_bg": "rgba(255, 255, 255, 0.88)",
        }
    return {
        "bg_main": "#05070B",
        "orb_1": "rgba(10, 132, 255, 0.11)",
        "orb_2": "rgba(94, 92, 230, 0.09)",
        "surface": "rgba(22, 25, 34, 0.72)",
        "surface_elevated": "rgba(32, 36, 48, 0.68)",
        "sidebar_bg": "#0B0E14",
        "border": "rgba(255, 255, 255, 0.08)",
        "border_strong": "rgba(255, 255, 255, 0.14)",
        "text_primary": "#F5F5F7",
        "text_secondary": "#C7C7CC",
        "text_muted": "#8E8E93",
        "pill_bg": "rgba(255, 255, 255, 0.055)",
        "pill_border": "rgba(255, 255, 255, 0.11)",
        "pill_text": "#E5E5EA",
        "btn_active_bg": "linear-gradient(135deg, rgba(56, 189, 248, 0.24) 0%, rgba(10, 132, 255, 0.14) 100%)",
        "btn_active_border": "rgba(96, 185, 255, 0.58)",
        "btn_active_text": "#FFFFFF",
        "btn_active_glow": "0 0 20px rgba(10, 132, 255, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.22)",
        "btn_dim_bg": "rgba(255, 255, 255, 0.035)",
        "btn_dim_border": "rgba(255, 255, 255, 0.075)",
        "btn_dim_text": "rgba(235, 235, 245, 0.46)",
        "btn_hover_bg": "rgba(255, 255, 255, 0.085)",
        "btn_hover_text": "#F5F5F7",
        "tab_track": "rgba(255, 255, 255, 0.04)",
        "tab_active": "rgba(255, 255, 255, 0.13)",
        "shadow": "0 18px 40px rgba(0, 0, 0, 0.45)",
        "inset_hl": "inset 0 1px 0 rgba(255, 255, 255, 0.07)",
        "input_bg": "rgba(255, 255, 255, 0.04)",
    }


def inject_apple_css(theme: str = "dark") -> None:
    """Inject authentic Apple Cupertino / VisionOS glassmorphism styling."""
    t = _theme_tokens(theme)

    st.markdown(
        f"""
        <style>
        html, body, [class*="css"], .stApp {{
            font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
                         "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
            color: {t['text_primary']} !important;
        }}

        .stApp {{
            background-color: {t['bg_main']} !important;
            background-image:
                radial-gradient(950px 480px at 15% -5%, {t['orb_1']}, transparent 62%),
                radial-gradient(850px 460px at 88% 4%, {t['orb_2']}, transparent 60%) !important;
        }}

        #MainMenu, footer {{ visibility: hidden; }}
        header[data-testid="stHeader"] {{ background: transparent !important; }}

        .block-container {{
            padding-top: 1.15rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1380px !important;
        }}

        section[data-testid="stSidebar"] {{
            background: {t['sidebar_bg']} !important;
            border-right: 1px solid {t['border']} !important;
        }}

        h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {{
            color: {t['text_primary']} !important;
            letter-spacing: -0.025em;
        }}
        p, li, label, .stCaption, [data-testid="stCaptionContainer"] {{
            color: {t['text_secondary']} !important;
        }}

        /* Apple Squircle Frosted Glass Panels */
        [class*="st-key-apple_"],
        [class*="st-key-panel_"],
        [class*="st-key-card_"] {{
            background: {t['surface']} !important;
            backdrop-filter: blur(24px) saturate(180%);
            -webkit-backdrop-filter: blur(24px) saturate(180%);
            border: 1px solid {t['border']} !important;
            border-radius: 20px !important;
            box-shadow: {t['shadow']}, {t['inset_hl']} !important;
        }}

        /* Selected / Active Glass Buttons — Lit up frosted glass */
        .stButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"],
        div[data-testid="stButtonGroup"] button[kind*="Active"],
        div[data-testid="stButtonGroup"] button[data-testid*="Active"],
        div[data-testid="stButtonGroup"] button[aria-pressed="true"] {{
            background: {t['btn_active_bg']} !important;
            color: {t['btn_active_text']} !important;
            backdrop-filter: blur(18px) saturate(170%) !important;
            -webkit-backdrop-filter: blur(18px) saturate(170%) !important;
            border: 1px solid {t['btn_active_border']} !important;
            border-radius: 12px !important;
            font-weight: 650 !important;
            font-size: 0.88rem !important;
            padding: 0.48rem 0.95rem !important;
            box-shadow: {t['btn_active_glow']} !important;
            transition: all 0.20s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }}
        .stButton > button[kind="primary"] p,
        button[data-testid="stBaseButton-primary"] p,
        div[data-testid="stButtonGroup"] button[kind*="Active"] p,
        div[data-testid="stButtonGroup"] button[data-testid*="Active"] p {{
            color: {t['btn_active_text']} !important;
            font-weight: 650 !important;
        }}
        .stButton > button[kind="primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover {{
            filter: brightness(1.12);
            transform: translateY(-1px);
        }}

        /* Unselected / Inactive Glass Buttons — Dim & subtly opaque smoked glass */
        .stButton > button[kind="secondary"],
        button[data-testid="stBaseButton-secondary"],
        .stDownloadButton > button,
        .stLinkButton > a,
        div[data-testid="stButtonGroup"] button:not([kind*="Active"]):not([data-testid*="Active"]):not([aria-pressed="true"]) {{
            background: {t['btn_dim_bg']} !important;
            color: {t['btn_dim_text']} !important;
            backdrop-filter: blur(14px) !important;
            -webkit-backdrop-filter: blur(14px) !important;
            border: 1px solid {t['btn_dim_border']} !important;
            border-radius: 12px !important;
            font-weight: 500 !important;
            font-size: 0.85rem !important;
            padding: 0.46rem 0.88rem !important;
            box-shadow: none !important;
            transition: all 0.18s ease !important;
        }}
        .stButton > button[kind="secondary"] p,
        button[data-testid="stBaseButton-secondary"] p,
        .stDownloadButton > button p,
        .stLinkButton > a p,
        div[data-testid="stButtonGroup"] button:not([kind*="Active"]):not([data-testid*="Active"]):not([aria-pressed="true"]) p {{
            color: {t['btn_dim_text']} !important;
        }}
        .stButton > button[kind="secondary"]:hover,
        button[data-testid="stBaseButton-secondary"]:hover,
        .stDownloadButton > button:hover,
        .stLinkButton > a:hover,
        div[data-testid="stButtonGroup"] button:not([kind*="Active"]):not([data-testid*="Active"]):not([aria-pressed="true"]):hover {{
            background: {t['btn_hover_bg']} !important;
            color: {t['btn_hover_text']} !important;
            border-color: {t['border_strong']} !important;
        }}
        .stButton > button[kind="secondary"]:hover p,
        button[data-testid="stBaseButton-secondary"]:hover p,
        .stDownloadButton > button:hover p,
        .stLinkButton > a:hover p,
        div[data-testid="stButtonGroup"] button:not([kind*="Active"]):not([data-testid*="Active"]):not([aria-pressed="true"]):hover p {{
            color: {t['btn_hover_text']} !important;
        }}
        div[data-testid="stButtonGroup"] {{
            gap: 6px !important;
            background: transparent !important;
        }}

        /* Left-aligned Tracklist Buttons on Landing Page */
        [class*="st-key-track_"] button {{
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.68rem 0.95rem !important;
            border-radius: 14px !important;
        }}

        /* Apple Segmented Control Tabs (No red underline!) */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 4px;
            background: {t['tab_track']} !important;
            padding: 4px !important;
            border-radius: 13px !important;
            border: 1px solid {t['border']} !important;
            width: fit-content;
            max-width: 100%;
        }}
        .stTabs [data-baseweb="tab"] {{
            background: transparent !important;
            border-radius: 9px !important;
            padding: 7px 16px !important;
            color: {t['text_muted']} !important;
            font-weight: 550 !important;
            font-size: 0.88rem !important;
            border: none !important;
        }}
        .stTabs [aria-selected="true"] {{
            background: {t['tab_active']} !important;
            color: {t['text_primary']} !important;
            font-weight: 650 !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.18) !important;
        }}
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {{
            display: none !important;
        }}

        /* Apple Blue Sliders (Replace default Streamlit red) */
        div[data-baseweb="slider"] div[role="slider"] {{
            background-color: #FFFFFF !important;
            border: 2.5px solid #0A84FF !important;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.30) !important;
        }}

        /* Inputs, Selectboxes, Expanders, Metrics */
        .stTextInput input, .stSelectbox > div > div, .stFileUploader section {{
            background: {t['input_bg']} !important;
            color: {t['text_primary']} !important;
            border: 1px solid {t['border_strong']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stExpander"] {{
            background: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 16px !important;
        }}
        [data-testid="stImage"] img {{
            border-radius: 14px !important;
            border: 1px solid {t['border']} !important;
        }}

        /* Exact vertical centering inside top bar & lab hero banner */
        [class*="st-key-apple_top_bar"] {{
            padding: 12px 18px !important;
        }}
        [class*="st-key-apple_top_bar"] [data-testid="stVerticalBlock"] {{
            gap: 0 !important;
        }}
        [class*="st-key-apple_top_bar"] [data-testid="stHorizontalBlock"],
        [class*="st-key-apple_hero_"] [data-testid="stHorizontalBlock"] {{
            align-items: center !important;
        }}
        [class*="st-key-apple_top_bar"] [data-testid="stColumn"],
        [class*="st-key-apple_top_bar"] [data-testid="stElementContainer"],
        [class*="st-key-apple_top_bar"] [data-testid="stMarkdownContainer"],
        [class*="st-key-apple_top_bar"] .stButton,
        [class*="st-key-apple_top_bar"] .stDownloadButton,
        [class*="st-key-apple_top_bar"] .stLinkButton {{
            margin-top: 0 !important;
            margin-bottom: 0 !important;
            padding-top: 0 !important;
            padding-bottom: 0 !important;
        }}
        .cv-topbar-brand {{
            display: flex;
            align-items: center;
            gap: 13px;
            min-height: 40px;
            margin: 0;
            padding: 0;
        }}
        .cv-topbar-icon {{
            width: 40px;
            height: 40px;
            min-width: 40px;
            border-radius: 11px;
            background: rgba(10, 132, 255, 0.16);
            border: 1px solid rgba(10, 132, 255, 0.38);
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .cv-topbar-text {{
            display: flex;
            flex-direction: column;
            justify-content: center;
            gap: 2px;
            margin: 0;
            padding: 0;
        }}
        .cv-topbar-title {{
            font-size: 1.02rem;
            font-weight: 750;
            letter-spacing: -0.02em;
            line-height: 1.15;
            margin: 0;
        }}
        .cv-topbar-sub {{
            font-size: 0.77rem;
            opacity: 0.72;
            line-height: 1.15;
            margin: 0;
        }}

        /* Reusable Apple HTML classes */
        .cv-pill {{
            display: inline-flex; align-items: center; gap: 5px;
            padding: 4px 11px; border-radius: 999px;
            font-size: 0.75rem; font-weight: 600;
            background: {t['pill_bg']}; color: {t['pill_text']};
            border: 1px solid {t['pill_border']};
            white-space: nowrap;
        }}
        .cv-hero-row {{
            display: flex; align-items: center; gap: 16px;
        }}
        .cv-icon-box {{
            width: 50px; height: 50px; min-width: 50px;
            border-radius: 14px; display: flex; align-items: center; justify-content: center;
        }}
        .cv-telemetry {{
            display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 12px 0;
        }}
        .cv-tele-chip {{
            display: inline-flex; align-items: center; gap: 7px;
            padding: 6px 13px; border-radius: 999px;
            background: {t['surface']}; border: 1px solid {t['border']};
            font-size: 0.81rem; color: {t['text_secondary']};
        }}
        .cv-tele-chip strong {{
            color: {t['text_primary']}; font-weight: 650;
        }}
        .cv-kpi-grid {{
            display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 12px; margin: 12px 0 14px 0;
        }}
        .cv-kpi-card {{
            background: {t['surface']}; border: 1px solid {t['border']};
            border-radius: 16px; padding: 14px 16px;
        }}
        .cv-kpi-label {{
            font-size: 0.74rem; color: {t['text_muted']}; font-weight: 600;
            text-transform: uppercase; letter-spacing: 0.05em;
        }}
        .cv-kpi-val {{
            font-size: 1.35rem; font-weight: 700; color: {t['text_primary']};
            margin-top: 4px; letter-spacing: -0.02em;
        }}
        .cv-kpi-sub {{
            font-size: 0.76rem; color: {t['text_muted']}; margin-top: 2px;
        }}
        .cv-section-label {{
            font-size: 0.75rem; font-weight: 700; text-transform: uppercase;
            letter-spacing: 0.08em; color: {t['text_muted']};
            margin: 8px 0 8px 0;
        }}
        .cv-qa-card {{
            background: {t['surface']}; border: 1px solid {t['border']};
            border-radius: 16px; padding: 16px 18px; margin-bottom: 10px;
        }}
        .cv-qa-q {{
            font-size: 0.94rem; font-weight: 700; color: {t['text_primary']};
            margin-bottom: 6px;
        }}
        .cv-qa-a {{
            font-size: 0.88rem; color: {t['text_secondary']}; line-height: 1.56;
        }}
        .cv-pipe-strip {{
            display: flex; align-items: center; flex-wrap: wrap; gap: 8px;
            margin: 12px 0 14px 0;
        }}
        .cv-pipe-step {{
            padding: 6px 13px; border-radius: 10px; font-size: 0.80rem; font-weight: 600;
            background: {t['surface_elevated']}; border: 1px solid {t['border']};
            color: {t['text_primary']};
        }}
        .cv-pipe-arrow {{
            color: {t['text_muted']}; font-weight: 700; font-size: 0.85rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_theme_toggle_button(key: str) -> None:
    """Render compact Apple appearance toggle button."""
    cur_theme = st.session_state.get("ui_theme", "dark")
    label = "☀️ Light" if cur_theme == "dark" else "🌙 Dark"
    if st.button(label, key=key, width="stretch", help="Toggle Light / Dark appearance"):
        st.session_state["ui_theme"] = "light" if cur_theme == "dark" else "dark"
        st.rerun()


def render_lab_workspace_header(
    lab_id: str,
    objective_md: str,
) -> None:
    """Render sleek Apple Studio breadcrumb bar, module switcher, and hero header."""
    lab = LAB_BY_ID[lab_id]
    accent = str(lab["accent"])
    icon_svg = get_svg_icon(str(lab["icon"]), accent, size=24)

    nav_cols = st.columns([1.35, 4.4, 0.95], gap="small", vertical_alignment="center")
    with nav_cols[0]:
        if st.button("← Studio Home", key=f"back_{lab_id}", width="stretch"):
            st.session_state["active_view"] = "overview"
            st.rerun()
    with nav_cols[1]:
        pill_cols = st.columns(len(LAB_CATALOG), gap="small")
        for idx, item in enumerate(LAB_CATALOG):
            with pill_cols[idx]:
                item_id = str(item["id"])
                is_active = item_id == lab_id
                if st.button(
                    str(item["num"]),
                    key=f"quick_{lab_id}_{item_id}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                    help=f"{item['badge']}: {item['short_title']}",
                ):
                    if not is_active:
                        st.session_state["active_view"] = item_id
                        st.rerun()
    with nav_cols[2]:
        render_theme_toggle_button(key=f"theme_btn_{lab_id}")

    with st.container(border=True, key=f"apple_hero_{lab_id}"):
        rep_bytes = load_doc_bytes(str(REPORT_DOCX_PATH))
        man_bytes = load_doc_bytes(str(MANUALS_DIR / str(lab["manual_file"])))
        h_left, b1, b2 = st.columns([3.1, 0.95, 0.95], gap="small", vertical_alignment="center")
        with h_left:
            st.markdown(
                f"""
                <div class="cv-hero-row">
                    <div class="cv-icon-box" style="background:{accent}1F;border:1px solid {accent}4D;">
                        {icon_svg}
                    </div>
                    <div>
                        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:5px;">
                            <span class="cv-pill" style="background:{accent}24;color:{accent};border-color:{accent}50;">
                                {html.escape(str(lab['badge']))}
                            </span>
                            <span class="cv-pill">{html.escape(str(lab['week']))}</span>
                            <span class="cv-pill">{html.escape(str(lab['category']))}</span>
                        </div>
                        <div style="font-size:1.50rem;font-weight:750;letter-spacing:-0.025em;line-height:1.2;">
                            {html.escape(str(lab['title']))}
                        </div>
                        <div style="font-size:0.86rem;opacity:0.82;margin-top:4px;">
                            {html.escape(str(lab['description']))}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with b1:
            st.download_button(
                "📄 Lab Report",
                data=rep_bytes or b"",
                file_name="CSST106_Lab_Report.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                disabled=rep_bytes is None,
                key=f"dl_rep_hdr_{lab_id}",
                width="stretch",
            )
        with b2:
            st.download_button(
                "📘 Lab Manual",
                data=man_bytes or b"",
                file_name=str(lab["manual_file"]),
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                disabled=man_bytes is None,
                key=f"dl_man_hdr_{lab_id}",
                width="stretch",
            )

    with st.expander("Objective & Procedure Overview", expanded=False):
        st.markdown(objective_md)


def render_telemetry_strip(items: Sequence[Tuple[str, str]], accent: str = "#0A84FF") -> None:
    """Render sleek horizontal frosted telemetry chips."""
    chips = "".join(
        f'<div class="cv-tele-chip">'
        f'<span style="width:7px;height:7px;border-radius:50%;background:{accent};display:inline-block;"></span>'
        f'<span>{html.escape(label)}:</span> <strong>{html.escape(value)}</strong>'
        f"</div>"
        for label, value in items
    )
    st.markdown(f'<div class="cv-telemetry">{chips}</div>', unsafe_allow_html=True)


def render_metric_tiles(items: Sequence[Tuple[str, str, str]], accent: str = "#0A84FF") -> None:
    """Render Apple squircle KPI metric cards."""
    cards = "".join(
        f'<div class="cv-kpi-card">'
        f'<div class="cv-kpi-label" style="color:{accent};">{html.escape(label)}</div>'
        f'<div class="cv-kpi-val">{html.escape(value)}</div>'
        f'<div class="cv-kpi-sub">{html.escape(sub)}</div>'
        f"</div>"
        for label, value, sub in items
    )
    st.markdown(f'<div class="cv-kpi-grid">{cards}</div>', unsafe_allow_html=True)


def render_section_label(text: str) -> None:
    """Render crisp Apple uppercase section label."""
    st.markdown(f'<div class="cv-section-label">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_qa_cards(section_title: str, qa_list: Sequence[Tuple[str, str]], accent: str = "#0A84FF") -> None:
    """Render Post-Lab Questions & Answers inside clean frosted Knowledge Cards."""
    render_section_label(section_title)
    for idx, (question, answer_html) in enumerate(qa_list, start=1):
        st.markdown(
            f"""
            <div class="cv-qa-card">
                <div class="cv-qa-q">
                    <span class="cv-pill" style="background:{accent}20;color:{accent};border-color:{accent}45;margin-right:6px;">
                        Q{idx}
                    </span>
                    {html.escape(question)}
                </div>
                <div class="cv-qa-a">{answer_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
