"""Original Apple Spotlight & Studio Launcher for CSST106: Computer Vision & Perception."""

from __future__ import annotations

import html
import os
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
_YOLO_CFG_DIR = PROJECT_ROOT / "assets" / ".ultralytics_cfg"
_YOLO_CFG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_YOLO_CFG_DIR))

from utils.sample_generator import ensure_all_samples  # noqa: E402
from utils.apple_ui import (  # noqa: E402
    FIGURES_DIR,
    GITHUB_REPO_URL,
    LAB_BY_ID,
    LAB_CATALOG,
    MANUALS_DIR,
    REPORT_DOCX_PATH,
    get_svg_icon,
    inject_apple_css,
    load_doc_bytes,
    render_section_label,
    render_theme_toggle_button,
)
from labs import (  # noqa: E402
    lab1_images,
    lab2_edges,
    lab3_histogram,
    lab4_surf,
    lab5_pca,
    lab6_yolo,
    lab7_segmentation,
)

st.set_page_config(
    page_title="CSST106 Vision Studio",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

LAB_RENDERERS = {
    "lab_01": lab1_images.render,
    "lab_02": lab2_edges.render,
    "lab_03": lab3_histogram.render,
    "lab_04": lab4_surf.render,
    "lab_05": lab5_pca.render,
    "lab_06": lab6_yolo.render,
    "lab_07": lab7_segmentation.render,
}

CATEGORIES = ["All Modules", "Image Processing", "Features & ML", "Deep Learning"]


@st.cache_resource(show_spinner="Preparing sample images & datasets...")
def get_samples() -> dict[str, Path]:
    """Ensure bundled default test assets exist and return their paths."""
    return ensure_all_samples()


def _render_spotlight_stage(lab: dict[str, object], report_bytes: bytes | None) -> None:
    """Render the dynamic right-pane Apple Spotlight showcase for the selected lab."""
    lab_id = str(lab["id"])
    accent = str(lab["accent"])
    icon_svg = get_svg_icon(str(lab["icon"]), accent, size=26)
    manual_bytes = load_doc_bytes(str(MANUALS_DIR / str(lab["manual_file"])))
    pipeline_steps = list(lab["pipeline"])  # type: ignore[arg-type]
    highlights = list(lab["highlights"])  # type: ignore[arg-type]

    pipe_html_parts = []
    for idx, step in enumerate(pipeline_steps):
        pipe_html_parts.append(f'<span class="cv-pipe-step">{html.escape(str(step))}</span>')
        if idx < len(pipeline_steps) - 1:
            pipe_html_parts.append('<span class="cv-pipe-arrow">→</span>')
    pipe_html = "".join(pipe_html_parts)

    hl_html = "".join(
        f'<div style="display:flex;align-items:flex-start;gap:8px;margin-bottom:6px;font-size:0.86rem;">'
        f'<span style="color:{accent};font-weight:700;">✦</span>'
        f'<span>{html.escape(str(h))}</span>'
        f"</div>"
        for h in highlights
    )

    with st.container(border=True, key="apple_spotlight"):
        st.markdown(
            f"""
            <div style="padding:4px 2px 6px 2px;">
                <div class="cv-hero-row" style="margin-bottom:10px;">
                    <div class="cv-icon-box" style="background:{accent}22;border:1px solid {accent}50;">
                        {icon_svg}
                    </div>
                    <div>
                        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:4px;">
                            <span class="cv-pill" style="background:{accent}22;color:{accent};border-color:{accent}4D;">
                                {html.escape(str(lab['badge']))}
                            </span>
                            <span class="cv-pill">{html.escape(str(lab['week']))}</span>
                            <span class="cv-pill">{html.escape(str(lab['category']))}</span>
                        </div>
                        <div style="font-size:1.48rem;font-weight:750;letter-spacing:-0.025em;line-height:1.2;">
                            {html.escape(str(lab['title']))}
                        </div>
                    </div>
                </div>
                <div style="font-size:0.90rem;opacity:0.86;line-height:1.52;margin-bottom:8px;">
                    {html.escape(str(lab['description']))}
                </div>
                <div class="cv-section-label">Algorithm Pipeline</div>
                <div class="cv-pipe-strip">{pipe_html}</div>
                <div class="cv-section-label">Interactive Studio Capabilities</div>
                <div style="margin-bottom:12px;">{hl_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Live Visual Preview from pre-rendered summary figure
        fig_path = FIGURES_DIR / str(lab["preview_fig"])
        if fig_path.exists():
            render_section_label("Live Output Preview")
            st.image(str(fig_path), width="stretch")

        act1, act2, act3 = st.columns([1.45, 1.05, 1.05], gap="small")
        with act1:
            if st.button(
                f"Open {lab['badge']} Studio →",
                key=f"spot_open_{lab_id}",
                type="primary",
                width="stretch",
            ):
                st.session_state["active_view"] = lab_id
                st.rerun()
        with act2:
            st.download_button(
                "📘 Download Manual",
                data=manual_bytes or b"",
                file_name=str(lab["manual_file"]),
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                disabled=manual_bytes is None,
                key=f"spot_man_{lab_id}",
                width="stretch",
            )
        with act3:
            st.download_button(
                "📄 Compiled Report",
                data=report_bytes or b"",
                file_name="CSST106_Lab_Report.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                disabled=report_bytes is None,
                key=f"spot_rep_{lab_id}",
                width="stretch",
            )


def render_overview() -> None:
    """Render original Apple Vision Studio interactive split-stage landing page."""
    report_bytes = load_doc_bytes(str(REPORT_DOCX_PATH))
    aperture_svg = get_svg_icon("aperture", "#0A84FF", size=24)

    # 1. Minimalist Floating macOS Top Navigation Bar (logo & text on left, vertically centered with buttons on right)
    with st.container(border=True, key="apple_top_bar"):
        t_brand, nb1, nb2, nb3 = st.columns(
            [2.75, 0.85, 1.15, 0.85],
            gap="small",
            vertical_alignment="center",
        )
        with t_brand:
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:13px;min-height:40px;margin:0;padding:0;">
                    <div style="width:40px;height:40px;min-width:40px;border-radius:11px;
                                background:rgba(10,132,255,0.16);border:1px solid rgba(10,132,255,0.38);
                                display:flex;align-items:center;justify-content:center;">
                        {aperture_svg}
                    </div>
                    <div style="display:flex;flex-direction:column;justify-content:center;
                                margin:0;padding:0;line-height:1.25;">
                        <div style="font-size:1.05rem;font-weight:750;letter-spacing:-0.02em;margin:0;">
                            CSST106 Vision Studio
                        </div>
                        <div style="font-size:0.78rem;opacity:0.74;margin:2px 0 0 0;">
                            Benedict Hornilla • BSCS • 1st Sem, AY 2026–2027
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with nb1:
            render_theme_toggle_button(key="overview_theme_btn")
        with nb2:
            st.download_button(
                "📄 Full Report",
                data=report_bytes or b"",
                file_name="CSST106_Lab_Report.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                disabled=report_bytes is None,
                key="top_dl_report",
                width="stretch",
            )
        with nb3:
            st.link_button("↗ GitHub", GITHUB_REPO_URL, width="stretch")

    # 2. Apple Editorial Hero Headline
    st.markdown(
        """
        <div style="padding:18px 4px 12px 4px;">
            <div style="font-size:2.35rem;font-weight:800;letter-spacing:-0.035em;line-height:1.12;">
                Explore Perception, <span style="color:#0A84FF;">Pixel to Neural Net.</span>
            </div>
            <div style="font-size:0.98rem;opacity:0.76;margin-top:6px;max-width:780px;line-height:1.48;">
                Select any laboratory module from the interactive tracklist below to preview its live visual
                pipeline on the Spotlight Stage, or launch directly into its real-time workspace.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3. Interactive Split-Stage Launcher (Left = Curriculum Tracklist, Right = Live Spotlight Stage)
    col_track, col_stage = st.columns([1.12, 1.88], gap="large")

    with col_track:
        with st.container(border=True, key="apple_tracklist"):
            render_section_label("Curriculum Navigator")
            sel_cat = st.session_state.get("studio_cat_filter", "All Modules")
            cat_r1 = st.columns(2, gap="small")
            cat_r2 = st.columns(2, gap="small")
            for idx, cat_name in enumerate(CATEGORIES):
                target_col = cat_r1[idx] if idx < 2 else cat_r2[idx - 2]
                with target_col:
                    if st.button(
                        cat_name,
                        key=f"cat_glass_{idx}",
                        type="primary" if sel_cat == cat_name else "secondary",
                        width="stretch",
                    ):
                        st.session_state["studio_cat_filter"] = cat_name
                        st.rerun()

            query = st.text_input(
                "Search modules",
                placeholder="🔍 Search by algorithm, topic, or week...",
                label_visibility="collapsed",
                key="studio_search",
            ).strip()

            filtered = []
            for item in LAB_CATALOG:
                if sel_cat != "All Modules" and str(item["category"]) != sel_cat:
                    continue
                if query:
                    blob = f"{item['badge']} {item['title']} {item['description']} {item['category']} {item['week']}".lower()
                    if query.lower() not in blob:
                        continue
                filtered.append(item)

            if not filtered:
                st.info("No modules match that search. Try clearing the search box.")
            else:
                # Keep spotlight_lab valid within current filtered list
                cur_spot = st.session_state.get("spotlight_lab", "lab_01")
                valid_ids = [str(x["id"]) for x in filtered]
                if cur_spot not in valid_ids:
                    cur_spot = valid_ids[0]
                    st.session_state["spotlight_lab"] = cur_spot

                render_section_label(f"Select Module ({len(filtered)} Available)")
                for item in filtered:
                    lid = str(item["id"])
                    is_selected = lid == cur_spot
                    r_sel, r_open = st.columns([3.3, 1.05], gap="small")
                    with r_sel:
                        with st.container(key=f"track_{lid}"):
                            label = f"{item['num']}  ·  {item['short_title']}   ({item['week']})"
                            if st.button(
                                label,
                                key=f"sel_{lid}",
                                type="primary" if is_selected else "secondary",
                                width="stretch",
                            ):
                                st.session_state["spotlight_lab"] = lid
                                st.rerun()
                    with r_open:
                        if st.button("Launch ↗", key=f"quick_launch_{lid}", width="stretch"):
                            st.session_state["active_view"] = lid
                            st.rerun()

    with col_stage:
        spot_id = st.session_state.get("spotlight_lab", "lab_01")
        spot_lab = LAB_BY_ID.get(spot_id, LAB_CATALOG[0])
        _render_spotlight_stage(spot_lab, report_bytes)


def _render_sidebar() -> None:
    """Render synchronized sidebar drawer for optional quick navigation."""
    with st.sidebar:
        st.markdown("### CSST106 Vision Studio")
        st.caption("Computer Vision & Perception")
        st.divider()
        cur_view = st.session_state.get("active_view", "overview")
        if st.button(
            "🏠 Studio Home",
            key="sb_overview",
            type="primary" if cur_view == "overview" else "secondary",
            width="stretch",
        ):
            st.session_state["active_view"] = "overview"
            st.rerun()

        for lab in LAB_CATALOG:
            lid = str(lab["id"])
            if st.button(
                f"{lab['num']} · {lab['short_title']}",
                key=f"sb_{lid}",
                type="primary" if cur_view == lid else "secondary",
                width="stretch",
            ):
                st.session_state["active_view"] = lid
                st.rerun()

        st.divider()
        render_theme_toggle_button(key="sb_theme_toggle")
        st.link_button("↗ GitHub Repository", GITHUB_REPO_URL, width="stretch")


def main() -> None:
    """Main Streamlit entry point."""
    if "active_view" not in st.session_state:
        st.session_state["active_view"] = "overview"
    if "spotlight_lab" not in st.session_state:
        st.session_state["spotlight_lab"] = "lab_01"
    if "ui_theme" not in st.session_state:
        st.session_state["ui_theme"] = "dark"

    inject_apple_css(st.session_state["ui_theme"])
    sample_paths = get_samples()
    _render_sidebar()

    active_view = st.session_state.get("active_view", "overview")
    renderer = LAB_RENDERERS.get(active_view)
    if renderer is None:
        render_overview()
    else:
        renderer(sample_paths)


if __name__ == "__main__":
    main()
