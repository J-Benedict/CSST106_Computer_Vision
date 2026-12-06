"""Lab Activity 1: Introduction to Computer Vision & Image Manipulation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from utils.apple_ui import (
    LAB_BY_ID,
    render_lab_workspace_header,
    render_metric_tiles,
    render_qa_cards,
    render_section_label,
    render_telemetry_strip,
)
from utils.cv_helpers import bgr_to_rgb, load_bgr_image

INTERPOLATION_MAP = {
    "INTER_LINEAR (Bilinear)": cv2.INTER_LINEAR,
    "INTER_NEAREST (Nearest Neighbor)": cv2.INTER_NEAREST,
    "INTER_CUBIC (Bicubic)": cv2.INTER_CUBIC,
    "INTER_AREA (Area Resampling)": cv2.INTER_AREA,
}

ROTATION_MODES = (
    "90° Clockwise",
    "180°",
    "270° Counterclockwise (90° CCW)",
    "Custom Angle",
)


def run_lab1_pipeline(
    img_bgr: np.ndarray,
    pixel_x: int = 120,
    pixel_y: int = 120,
    patch_size: int = 24,
    new_rgb: Tuple[int, int, int] = (255, 220, 0),
    crop_box: Tuple[int, int, int, int] = (20, 60, 400, 440),
    scale_pct: int = 50,
    interp_name: str = "INTER_LINEAR (Bilinear)",
    rot_mode: str = "90° Clockwise",
    custom_angle: float = 45.0,
) -> Dict[str, Any]:
    """Execute Part 1 and Part 2 image representation and manipulation tasks."""
    h, w, c = img_bgr.shape
    px = int(np.clip(pixel_x, 0, w - 1))
    py = int(np.clip(pixel_y, 0, h - 1))

    # Part 1: Color Spaces & Channel Splitting
    rgb_display = bgr_to_rgb(img_bgr)
    bgr_misinterpreted = img_bgr.copy()  # Raw BGR array displayed directly as RGB
    b_ch, g_ch, r_ch = cv2.split(img_bgr)
    zeros = np.zeros_like(b_ch)

    # Tinted channel visualizations (in RGB order for Streamlit)
    blue_tint_rgb = cv2.merge([zeros, zeros, b_ch])
    green_tint_rgb = cv2.merge([zeros, g_ch, zeros])
    red_tint_rgb = cv2.merge([r_ch, zeros, zeros])

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Interactive Pixel Explorer & Patch Modification
    bgr_val = [int(v) for v in img_bgr[py, px]]
    rgb_val = [bgr_val[2], bgr_val[1], bgr_val[0]]
    gray_val = int(gray[py, px])

    modified_bgr = img_bgr.copy()
    half = max(1, patch_size // 2)
    y_min, y_max = max(0, py - half), min(h, py + half + 1)
    x_min, x_max = max(0, px - half), min(w, px + half + 1)
    new_bgr = (int(new_rgb[2]), int(new_rgb[1]), int(new_rgb[0]))
    modified_bgr[y_min:y_max, x_min:x_max] = new_bgr

    # Crosshair marker on inspected preview
    inspected_preview = modified_bgr.copy()
    cv2.drawMarker(
        inspected_preview,
        (px, py),
        (255, 255, 255),
        markerType=cv2.MARKER_CROSS,
        markerSize=18,
        thickness=2,
    )

    # Part 2: Cropping, Resizing, Rotation
    x1, y1, x2, y2 = crop_box
    x1, x2 = sorted((int(np.clip(x1, 0, w - 1)), int(np.clip(x2, 1, w))))
    y1, y2 = sorted((int(np.clip(y1, 0, h - 1)), int(np.clip(y2, 1, h))))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    cropped_bgr = img_bgr[y1:y2, x1:x2].copy()

    roi_overlay_bgr = img_bgr.copy()
    cv2.rectangle(roi_overlay_bgr, (x1, y1), (x2, y2), (0, 255, 255), 3)

    interp_flag = INTERPOLATION_MAP.get(interp_name, cv2.INTER_LINEAR)
    new_w = max(1, int(round(w * scale_pct / 100.0)))
    new_h = max(1, int(round(h * scale_pct / 100.0)))
    resized_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp_flag)

    if rot_mode == "90° Clockwise":
        rotated_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    elif rot_mode == "180°":
        rotated_bgr = cv2.rotate(img_bgr, cv2.ROTATE_180)
    elif rot_mode == "270° Counterclockwise (90° CCW)":
        rotated_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        center = (w / 2.0, h / 2.0)
        rot_matrix = cv2.getRotationMatrix2D(center, float(custom_angle), 1.0)
        rotated_bgr = cv2.warpAffine(
            img_bgr, rot_matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(24, 24, 24)
        )

    return {
        "shape": (h, w, c),
        "dtype": str(img_bgr.dtype),
        "rgb_display": rgb_display,
        "bgr_misinterpreted": bgr_misinterpreted,
        "blue_gray": b_ch,
        "green_gray": g_ch,
        "red_gray": r_ch,
        "blue_tint_rgb": blue_tint_rgb,
        "green_tint_rgb": green_tint_rgb,
        "red_tint_rgb": red_tint_rgb,
        "gray": gray,
        "pixel_coords": (px, py),
        "bgr_val": bgr_val,
        "rgb_val": rgb_val,
        "gray_val": gray_val,
        "modified_rgb": bgr_to_rgb(inspected_preview),
        "roi_overlay_rgb": bgr_to_rgb(roi_overlay_bgr),
        "cropped_rgb": bgr_to_rgb(cropped_bgr),
        "cropped_shape": cropped_bgr.shape,
        "resized_rgb": bgr_to_rgb(resized_bgr),
        "resized_shape": resized_bgr.shape,
        "rotated_rgb": bgr_to_rgb(rotated_bgr),
        "rotated_shape": rotated_bgr.shape,
        "crop_box": (x1, y1, x2, y2),
    }


def render(sample_paths: Dict[str, Path]) -> None:
    """Render Lab Activity 1 responsive Apple Studio UI with co-located controls & live canvases."""
    accent = str(LAB_BY_ID["lab_01"]["accent"])
    objective_md = """
    **Objective:** Familiarize with computer vision, understand how digital images are represented as
    2D/3D NumPy arrays (`uint8` intensity matrices), inspect OpenCV's BGR vs. RGB channel ordering,
    convert color spaces to grayscale, inspect/modify pixel values, and perform ROI cropping, resizing,
    and geometric rotation.

    **Procedure / Algorithms:**
    1. Load a color image (`cv2.imread`) and inspect `(Height, Width, Channels)` via `img.shape`.
    2. Split channels (`cv2.split`) to examine Blue, Green, and Red planes and contrast BGR vs. RGB.
    3. Convert BGR to Grayscale (`cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`).
    4. Inspect `(x, y)` coordinates (`img[y, x]`) and overwrite a pixel patch with a custom RGB color.
    5. Execute Region of Interest (ROI) array slicing (`img[y1:y2, x1:x2]`), `cv2.resize()`, and `cv2.rotate()` / `cv2.warpAffine()`.
    """
    render_lab_workspace_header("lab_01", objective_md)

    with st.expander("Input Image Source (Bundled Sample or Custom Upload)", expanded=False):
        uploaded = st.file_uploader(
            "Upload a custom color image (optional — bundled sample pre-loaded)",
            type=["png", "jpg", "jpeg", "bmp"],
            key="lab1_upload",
        )
    img_bgr, src_label = load_bgr_image(sample_paths["lab1_color"], uploaded_file=uploaded)
    h, w, c = img_bgr.shape

    render_telemetry_strip(
        [
            ("Active Input", src_label),
            ("Tensor Shape", f"({h}, {w}, {c})"),
            ("Total Pixels", f"{h * w:,}"),
            ("Buffer Size", f"{img_bgr.nbytes:,} B"),
        ],
        accent=accent,
    )

    # Co-located studio tabs so every slider sits directly beside the live image it modifies
    tab_geom, tab_px, tab_cs = st.tabs(
        [
            "1. Live Manipulation Studio (Crop • Resize • Rotate)",
            "2. Interactive Pixel Explorer & Patch Painter",
            "3. Color Spaces & BGR Channel Planes",
        ]
    )

    with tab_geom:
        g_ctrl_col, g_stage_col = st.columns([1.05, 2.15], gap="large")
        with g_ctrl_col:
            with st.container(border=True, key="panel_lab1_geom_ctrl"):
                render_section_label("ROI Crop Bounds")
                x1 = st.slider("ROI Left (x1)", 0, w - 2, min(40, w - 2), key="lab1_x1")
                x2 = st.slider("ROI Right (x2)", x1 + 1, w, min(390, w), key="lab1_x2")
                y1 = st.slider("ROI Top (y1)", 0, h - 2, min(65, h - 2), key="lab1_y1")
                y2 = st.slider("ROI Bottom (y2)", y1 + 1, h, min(420, h), key="lab1_y2")

                st.divider()
                render_section_label("Resize & Interpolation")
                scale_pct = st.slider("Resize Scale (%)", 15, 180, 65, step=5, key="lab1_scale")
                interp_name = st.selectbox(
                    "Interpolation Method",
                    list(INTERPOLATION_MAP.keys()),
                    key="lab1_interp",
                )

                st.divider()
                render_section_label("Geometric Rotation")
                rot_mode = st.selectbox(
                    "Rotation Mode",
                    ROTATION_MODES,
                    index=3,
                    key="lab1_rot_mode",
                )
                custom_angle = 25.0
                if rot_mode == "Custom Angle":
                    custom_angle = st.slider(
                        "Live Rotation Angle (° CCW)",
                        -180,
                        180,
                        25,
                        step=5,
                        key="lab1_angle",
                    )

    with tab_px:
        p_ctrl_col, p_stage_col = st.columns([1.05, 2.15], gap="large")
        with p_ctrl_col:
            with st.container(border=True, key="panel_lab1_px_ctrl"):
                render_section_label("Crosshair & Patch Brush")
                pixel_x = st.slider("Pixel X (Column)", 0, w - 1, min(210, w - 1), key="lab1_px")
                pixel_y = st.slider("Pixel Y (Row)", 0, h - 1, min(190, h - 1), key="lab1_py")
                patch_size = st.slider("Brush Patch Size (px)", 5, 120, 48, step=2, key="lab1_patch")
                hex_color = st.color_picker("Patch Paint Color (RGB)", "#00E5FF", key="lab1_color_pick")
                new_rgb = tuple(int(hex_color.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
                color_swatch_placeholder = st.empty()

    res = run_lab1_pipeline(
        img_bgr=img_bgr,
        pixel_x=pixel_x,
        pixel_y=pixel_y,
        patch_size=patch_size,
        new_rgb=new_rgb,
        crop_box=(x1, y1, x2, y2),
        scale_pct=scale_pct,
        interp_name=interp_name,
        rot_mode=rot_mode,
        custom_angle=custom_angle,
    )

    with g_stage_col:
        with st.container(border=True, key="panel_lab1_geom_stage"):
            render_section_label("Live Crop & Rotation Output")
            c_roi, c_crop, c_rot = st.columns(3, gap="medium")
            with c_roi:
                st.image(
                    res["roi_overlay_rgb"],
                    caption=f"Live ROI Frame {res['crop_box']}",
                    width="stretch",
                )
            with c_crop:
                st.image(
                    res["cropped_rgb"],
                    caption=f"Cropped Result ({res['cropped_shape'][1]}×{res['cropped_shape'][0]})",
                    width="stretch",
                )
            with c_rot:
                rot_label = f"{custom_angle:.0f}° CCW" if rot_mode == "Custom Angle" else rot_mode
                st.image(
                    res["rotated_rgb"],
                    caption=f"Rotated ({rot_label})",
                    width="stretch",
                )

        with st.container(border=True, key="panel_lab1_scale_stage"):
            render_section_label("True-Scale Resize Viewport & 8× Interpolation Loupe")
            s_true, s_loupe = st.columns([1.45, 1.0], gap="medium")
            with s_true:
                disp_w = int(np.clip(res["resized_shape"][1], 56, 560))
                st.image(
                    res["resized_rgb"],
                    caption=f"Actual Relative Scale: {res['resized_shape'][1]} × {res['resized_shape'][0]} px ({scale_pct}%)",
                    width=disp_w,
                )
            with s_loupe:
                rh, rw = res["resized_rgb"].shape[:2]
                cy, cx = rh // 2, rw // 2
                half_l = max(6, min(18, rh // 4, rw // 4))
                patch_zoom = res["resized_rgb"][
                    max(0, cy - half_l) : min(rh, cy + half_l),
                    max(0, cx - half_l) : min(rw, cx + half_l),
                ]
                loupe_vis = cv2.resize(patch_zoom, (220, 220), interpolation=cv2.INTER_NEAREST)
                st.image(
                    loupe_vis,
                    caption=f"8× Pixel Loupe ({interp_name.split()[0]})",
                    width="stretch",
                )

    orig_r, orig_g, orig_b = res["rgb_val"]
    color_swatch_placeholder.markdown(
        f"""
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:8px;">
            <div style="padding:10px;border-radius:12px;border:1px solid rgba(148,163,184,0.25);text-align:center;">
                <div style="width:100%;height:34px;border-radius:8px;background:rgb({orig_r},{orig_g},{orig_b});
                            border:1px solid rgba(255,255,255,0.2);margin-bottom:6px;"></div>
                <div style="font-size:0.74rem;font-weight:700;">Sampled Pixel</div>
                <div style="font-size:0.72rem;opacity:0.8;">RGB {res['rgb_val']}</div>
            </div>
            <div style="padding:10px;border-radius:12px;border:1px solid rgba(148,163,184,0.25);text-align:center;">
                <div style="width:100%;height:34px;border-radius:8px;background:rgb({new_rgb[0]},{new_rgb[1]},{new_rgb[2]});
                            border:1px solid rgba(255,255,255,0.2);margin-bottom:6px;"></div>
                <div style="font-size:0.74rem;font-weight:700;">Brush Color</div>
                <div style="font-size:0.72rem;opacity:0.8;">RGB {list(new_rgb)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with p_stage_col:
        with st.container(border=True, key="panel_lab1_px_stage"):
            render_section_label("Live Modified Canvas & Zoomed Crosshair")
            v_main, v_zoom = st.columns([1.55, 1.0], gap="medium")
            with v_main:
                st.image(
                    res["modified_rgb"],
                    caption=f"Live Painted Patch ({patch_size}×{patch_size} px) at {res['pixel_coords']}",
                    width="stretch",
                )
            with v_zoom:
                px_c, py_c = res["pixel_coords"]
                z_rad = max(45, patch_size)
                zy0, zy1 = max(0, py_c - z_rad), min(h, py_c + z_rad)
                zx0, zx1 = max(0, px_c - z_rad), min(w, px_c + z_rad)
                zoom_crop = cv2.resize(
                    res["modified_rgb"][zy0:zy1, zx0:zx1],
                    (240, 240),
                    interpolation=cv2.INTER_NEAREST,
                )
                st.image(zoom_crop, caption=f"Zoomed Region Around {res['pixel_coords']}", width="stretch")

            px_df = pd.DataFrame(
                {
                    "Property": [
                        "Coordinates (x, y)",
                        "NumPy Array Index",
                        "OpenCV [B, G, R] Value",
                        "Standard [R, G, B] Value",
                        "Grayscale Luminance",
                        "Painted Patch RGB",
                    ],
                    "Inspected Value": [
                        str(res["pixel_coords"]),
                        f"img[{res['pixel_coords'][1]}, {res['pixel_coords'][0]}]",
                        str(res["bgr_val"]),
                        str(res["rgb_val"]),
                        str(res["gray_val"]),
                        str(list(new_rgb)),
                    ],
                }
            )
            st.dataframe(px_df, width="stretch", hide_index=True)

    with tab_cs:
        with st.container(border=True, key="panel_lab1_cs"):
            render_section_label("RGB vs. Raw OpenCV BGR Ordering & 2D Grayscale")
            p1_c1, p1_c2, p1_c3 = st.columns(3, gap="medium")
            with p1_c1:
                st.image(res["rgb_display"], caption=f"Proper RGB Display {res['shape']}", width="stretch")
            with p1_c2:
                st.image(
                    res["bgr_misinterpreted"],
                    caption="Raw OpenCV BGR Array (Red & Blue Swapped)",
                    width="stretch",
                )
            with p1_c3:
                st.image(res["gray"], caption=f"2D Grayscale ({h}, {w})", width="stretch")

            render_section_label("Individual BGR Color Planes — cv2.split(img)")
            ch1, ch2, ch3 = st.columns(3, gap="medium")
            with ch1:
                st.image(res["blue_tint_rgb"], caption="Blue Channel (B)", width="stretch")
            with ch2:
                st.image(res["green_tint_rgb"], caption="Green Channel (G)", width="stretch")
            with ch3:
                st.image(res["red_tint_rgb"], caption="Red Channel (R)", width="stretch")

    render_metric_tiles(
        [
            ("Original Dimensions", f"{w} × {h} × {c}", "Height × Width × Channels"),
            ("Cropped ROI Size", f"{res['cropped_shape'][1]} × {res['cropped_shape'][0]}", f"Bounds {res['crop_box']}"),
            ("Resized Dimensions", f"{res['resized_shape'][1]} × {res['resized_shape'][0]}", f"{scale_pct}% Scale"),
            ("Rotated Dimensions", f"{res['rotated_shape'][1]} × {res['rotated_shape'][0]}", rot_mode),
        ],
        accent=accent,
    )

    render_qa_cards(
        "Lab Discussion & Report Questions Answered",
        [
            (
                "2D vs. 3D Array Representation",
                "A grayscale digital image is a <b>2D matrix</b> of shape <code>(Height, Width)</code> where each element "
                "stores a single luminance intensity in <code>[0, 255]</code> (<code>uint8</code>). A color image is a "
                "<b>3D tensor</b> of shape <code>(Height, Width, 3)</code> stacking three 2D intensity planes. "
                "NumPy indexes rows first (<code>y</code>, height) and columns second (<code>x</code>, width): <code>img[y, x]</code>.",
            ),
            (
                "Color Spaces & OpenCV BGR Ordering",
                "OpenCV stores color channels in <b>BGR</b> (Blue, Green, Red) order for historical compatibility with early "
                "camera hardware, whereas Matplotlib, Pillow, and web displays expect <b>RGB</b>. Displaying an un-converted "
                "BGR image directly swaps red and blue hues, making <code>cv2.cvtColor(img, cv2.COLOR_BGR2RGB)</code> mandatory. "
                "Grayscale (<code>cv2.COLOR_BGR2GRAY</code>) computes perceptual luminance <code>Y = 0.299R + 0.587G + 0.114B</code>, "
                "reducing memory footprint by <b>3×</b>.",
            ),
            (
                "Real-Life Computer Vision Applications",
                "Medical imaging (DICOM X-ray/MRI slice inspection), autonomous vehicles (lane ROI cropping and camera calibration), "
                "industrial quality assurance (pixel-level defect inspection), and document scanning / biometric verification "
                "(perspective rotation and image normalization).",
            ),
        ],
        accent=accent,
    )
