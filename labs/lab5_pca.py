"""Lab Activity 5: Facial Recognition using Principal Component Analysis (Eigenfaces) & SVM."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import streamlit as st

from utils.apple_ui import (
    LAB_BY_ID,
    render_lab_workspace_header,
    render_metric_tiles,
    render_qa_cards,
    render_section_label,
    render_telemetry_strip,
)


@st.cache_data(show_spinner="Loading LFW Facial Dataset...")
def load_lfw_dataset(cache_path_str: str) -> Dict[str, Any]:
    """Load cached LFW dataset (min_faces_per_person=70, resize=0.4) or fetch directly."""
    cache_path = Path(cache_path_str)
    if cache_path.exists():
        npz = np.load(cache_path, allow_pickle=False)
        images = npz["images"]
        data = npz["data"]
        target = npz["target"]
        target_names = npz["target_names"]
        is_synthetic = bool(npz["is_synthetic"][0]) if "is_synthetic" in npz else False
    else:
        from sklearn.datasets import fetch_lfw_people

        lfw = fetch_lfw_people(min_faces_per_person=70, resize=0.4)
        images = lfw.images.astype(np.float32)
        data = lfw.data.astype(np.float32)
        target = lfw.target.astype(np.int64)
        target_names = lfw.target_names
        is_synthetic = False

    n_samples, h, w = images.shape
    return {
        "images": images,
        "data": data,
        "target": target,
        "target_names": target_names,
        "n_samples": int(n_samples),
        "h": int(h),
        "w": int(w),
        "n_features": int(data.shape[1]),
        "n_classes": int(len(target_names)),
        "is_synthetic": is_synthetic,
    }


@st.cache_resource(show_spinner="Fitting PCA Eigenfaces & RBF SVM Classifier...")
def run_lab5_pipeline(
    cache_path_str: str,
    n_components: int = 150,
    whiten: bool = True,
    test_size: float = 0.2,
) -> Dict[str, Any]:
    """Run Tasks 1–4 and Post-Lab Q1–Q4 programmatic analytics for Eigenfaces + SVM."""
    ds = load_lfw_dataset(cache_path_str)
    X = ds["data"]
    y = ds["target"]
    target_names = ds["target_names"]
    h, w = ds["h"], ds["w"]

    # Task 1: 80/20 Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=42
    )

    eff_components = min(int(n_components), X_train.shape[0], X_train.shape[1])

    # Task 2: PCA strictly fitted on X_train
    t0 = time.perf_counter()
    pca = PCA(
        n_components=eff_components,
        svd_solver="randomized",
        whiten=bool(whiten),
        random_state=42,
    )
    pca.fit(X_train)
    X_train_pca = pca.transform(X_train)
    X_test_pca = pca.transform(X_test)
    pca_time = time.perf_counter() - t0

    # Task 3: Reshape Eigenfaces
    eigenfaces = pca.components_.reshape((eff_components, h, w))

    # Task 4: RBF SVM Classifier
    t1 = time.perf_counter()
    clf = SVC(kernel="rbf", class_weight="balanced", random_state=42)
    clf.fit(X_train_pca, y_train)
    svm_time = time.perf_counter() - t1

    y_pred = clf.predict(X_test_pca)
    acc = float(accuracy_score(y_test, y_pred))
    report_dict = classification_report(
        y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_test, y_pred, target_names=target_names, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    # Q1: Cumulative Explained Variance & 90% threshold
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    reached_90 = bool(np.any(cum_var >= 0.90))
    k_90 = int(np.argmax(cum_var >= 0.90) + 1) if reached_90 else None
    total_var_retained = float(cum_var[-1])

    # Q4: Programmatic Failure Analysis
    misclassified_idx = np.where(y_pred != y_test)[0]

    return {
        "dataset": ds,
        "X_train_shape": X_train.shape,
        "X_test_shape": X_test.shape,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "eff_components": eff_components,
        "whiten": whiten,
        "pca_time": pca_time,
        "svm_time": svm_time,
        "eigenfaces": eigenfaces,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cum_var": cum_var,
        "reached_90": reached_90,
        "k_90": k_90,
        "total_var_retained": total_var_retained,
        "accuracy": acc,
        "report_dict": report_dict,
        "report_text": report_text,
        "confusion_matrix": cm,
        "misclassified_idx": misclassified_idx,
    }


def make_eigenfaces_gallery_figure(eigenfaces: np.ndarray, h: int, w: int, n_row: int = 3, n_col: int = 4):
    """Plot gallery of the first 12 Eigenfaces."""
    count = min(n_row * n_col, eigenfaces.shape[0])
    fig, axes = plt.subplots(n_row, n_col, figsize=(2.1 * n_col, 2.5 * n_row))
    axes_flat = np.array(axes).ravel()
    for i, ax in enumerate(axes_flat):
        if i < count:
            ax.imshow(eigenfaces[i], cmap="gray")
            ax.set_title(f"Eigenface {i}", fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.suptitle("First 12 Principal Components (Eigenfaces)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    return fig


def make_first_vs_last_figure(eigenfaces: np.ndarray):
    """Plot First 3 vs. Last 3 Eigenfaces side-by-side."""
    n = eigenfaces.shape[0]
    indices = [0, 1, 2, max(0, n - 3), max(0, n - 2), max(0, n - 1)]
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.6))
    for plot_i, comp_idx in enumerate(indices):
        ax = axes[plot_i // 3, plot_i % 3]
        ax.imshow(eigenfaces[comp_idx], cmap="gray")
        group = "Global Structure" if plot_i < 3 else "High-Freq Noise"
        ax.set_title(f"Eigenface {comp_idx} ({group})", fontsize=9.5, fontweight="bold")
        ax.axis("off")
    plt.suptitle("Visual Interpretation: First 3 vs. Last 3 Eigenfaces", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    return fig


def make_variance_figure(res: Dict[str, Any]):
    """Plot Cumulative Explained Variance vs. Component Count with 90% threshold line."""
    cum_var = res["cum_var"]
    xs = np.arange(1, len(cum_var) + 1)
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    ax.plot(xs, cum_var, color="#1f77b4", linewidth=2.2, label="Cumulative Explained Variance")
    ax.axhline(0.90, color="#d62728", linestyle="--", linewidth=1.6, label="90% Variance Threshold")
    if res["reached_90"] and res["k_90"] is not None:
        k90 = res["k_90"]
        ax.axvline(k90, color="#2ca02c", linestyle=":", linewidth=1.6, label=f"90% Reached at k = {k90}")
        ax.scatter([k90], [cum_var[k90 - 1]], color="#2ca02c", zorder=5, s=55)
    ax.set_title("Cumulative Explained Variance vs. Number of PCA Components", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance Ratio")
    ax.set_ylim(0.0, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig


def make_confusion_matrix_figure(cm: np.ndarray, target_names: np.ndarray):
    """Plot confusion matrix heatmap for SVM test predictions."""
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(target_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(target_names, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(target_names, fontsize=8.5)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8.5,
            )
    ax.set_ylabel("True Identity")
    ax.set_xlabel("Predicted Identity")
    ax.set_title("RBF SVM Confusion Matrix on PCA Eigenfaces", fontsize=11, fontweight="bold")
    plt.tight_layout()
    return fig


def make_failures_figure(res: Dict[str, Any], max_show: int = 8):
    """Plot gallery of programmatically extracted misclassified test faces."""
    idx_list = res["misclassified_idx"]
    ds = res["dataset"]
    h, w = ds["h"], ds["w"]
    target_names = ds["target_names"]
    X_test = res["X_test"]
    y_test = res["y_test"]
    y_pred = res["y_pred"]

    count = min(max_show, len(idx_list))
    if count == 0:
        fig, ax = plt.subplots(figsize=(5, 2))
        ax.text(0.5, 0.5, "No Misclassified Samples on Test Split (100% Accuracy)", ha="center", va="center")
        ax.axis("off")
        return fig

    cols = min(4, count)
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.7 * cols, 3.0 * rows))
    axes_flat = np.array(axes).ravel()
    for i, ax in enumerate(axes_flat):
        if i < count:
            idx = int(idx_list[i])
            face_img = X_test[idx].reshape((h, w))
            true_name = target_names[y_test[idx]].split()[-1]
            pred_name = target_names[y_pred[idx]].split()[-1]
            ax.imshow(face_img, cmap="gray")
            ax.set_title(f"True: {true_name}\nPred: {pred_name}", fontsize=9.5, color="#b22222", fontweight="bold")
        ax.axis("off")
    plt.suptitle("Programmatic Failure Analysis: Misclassified Test Portraits", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    return fig


def render(sample_paths: Dict[str, Path]) -> None:
    """Render Lab Activity 5 Apple-inspired interactive workspace UI."""
    accent = LAB_BY_ID["lab_05"]["accent"]
    objective_md = """
    **Learning Objectives:** Load and flatten high-dimensional facial image data (`h × w`), extract principal
    variance components (**Eigenfaces**) via randomized PCA strictly fitted on training data, quantify the
    trade-off between dimensionality and cumulative explained variance (`≥ 90%`), and classify identities using an RBF SVM.

    **Tasks Implemented:**
    - **Task 1:** Load LFW (`min_faces_per_person=70, resize=0.4`) and split 80% Train / 20% Test (`random_state=42`).
    - **Task 2:** Fit `PCA(n_components=150, svd_solver='randomized', whiten=True)` on `X_train` and project train/test sets.
    - **Task 3:** Reshape `pca.components_` to `(n_components, h, w)` and render First 12 + First 3 vs. Last 3 Eigenfaces.
    - **Task 4:** Train `SVC(kernel='rbf', class_weight='balanced')` and evaluate Classification Report & Confusion Matrix.
    """
    render_lab_workspace_header("lab_05", objective_md)

    with st.container(border=True, key="panel_lab5_controls"):
        render_section_label("PCA Dimensionality & SVM Control Deck")
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            n_components = st.slider("Number of PCA Components", 20, 250, 150, step=10, key="lab5_k")
        with c2:
            whiten = st.checkbox("Enable PCA Whitening (whiten=True)", value=True, key="lab5_whiten")
        with c3:
            test_size = st.slider("Test Split Fraction", 0.10, 0.40, 0.20, step=0.05, key="lab5_split")

    res = run_lab5_pipeline(
        cache_path_str=str(sample_paths["lab5_lfw"]),
        n_components=n_components,
        whiten=whiten,
        test_size=test_size,
    )
    ds = res["dataset"]
    if ds["is_synthetic"]:
        st.warning("Using deterministic offline synthetic facial dataset fallback (same shape & class structure as LFW).")

    render_telemetry_strip(
        [
            ("Train / Test Split", f"{res['X_train_shape'][0]} / {res['X_test_shape'][0]}"),
            ("Image Grid", f"{ds['h']} × {ds['w']} ({ds['n_features']} dims)"),
            ("PCA Time", f"{res['pca_time']:.3f}s"),
            ("SVM Time", f"{res['svm_time']:.3f}s"),
        ],
        accent=accent,
    )

    k90_badge = f"k90 = {res['k_90']}" if res["reached_90"] else "Below 90%"
    render_metric_tiles(
        [
            ("RBF SVM Accuracy", f"{res['accuracy'] * 100:.2f}%", f"{ds['n_classes']} Face Classes"),
            ("Variance Retained", f"{res['total_var_retained'] * 100:.2f}%", f"{res['eff_components']} Components ({k90_badge})"),
            ("Compression Ratio", f"{(1.0 - res['eff_components'] / ds['n_features']) * 100:.1f}%", f"{ds['n_features']} → {res['eff_components']} dims"),
            ("Misclassified Faces", f"{len(res['misclassified_idx'])} / {len(res['y_test'])}", "Programmatic Failure Check"),
        ],
        accent=accent,
    )

    tab_eig, tab_svm, tab_var, tab_fail = st.tabs(
        [
            "Eigenfaces Gallery (Task 3)",
            "RBF SVM & Confusion Matrix (Task 4)",
            "Cumulative Variance Curve (Q1–Q3)",
            "Programmatic Failure Analysis (Q4)",
        ]
    )

    with tab_eig:
        with st.container(border=True, key="panel_lab5_eig"):
            g_c1, g_c2 = st.columns([1.25, 1.0], gap="medium")
            with g_c1:
                fig_gal = make_eigenfaces_gallery_figure(res["eigenfaces"], ds["h"], ds["w"])
                st.pyplot(fig_gal)
                plt.close(fig_gal)
            with g_c2:
                fig_fl = make_first_vs_last_figure(res["eigenfaces"])
                st.pyplot(fig_fl)
                plt.close(fig_fl)

    with tab_svm:
        with st.container(border=True, key="panel_lab5_svm"):
            rep_c1, rep_c2 = st.columns([1.15, 1.0], gap="medium")
            with rep_c1:
                render_section_label("Classification Report")
                rep_df = pd.DataFrame(res["report_dict"]).T.round(3)
                st.dataframe(rep_df, width="stretch")
            with rep_c2:
                fig_cm = make_confusion_matrix_figure(res["confusion_matrix"], ds["target_names"])
                st.pyplot(fig_cm)
                plt.close(fig_cm)

    with tab_var:
        with st.container(border=True, key="panel_lab5_var"):
            q1_c1, q1_c2 = st.columns([1.25, 1.0], gap="medium")
            with q1_c1:
                fig_var = make_variance_figure(res)
                st.pyplot(fig_var)
                plt.close(fig_var)
            with q1_c2:
                k90_msg = (
                    f"**{res['k_90']} components** are required to retain **≥ 90%** of total dataset variance."
                    if res["reached_90"]
                    else f"Current `n_components={res['eff_components']}` retains **{res['total_var_retained']*100:.2f}%** variance (< 90%); increase slider to find exact `k_90`."
                )
                st.markdown(
                    f"""
                    #### Q1. Dimensionality vs. Variance
                    {k90_msg}
                    Compressing **{ds['n_features']}** pixels down to **{res['eff_components']}** components reduces dimensionality
                    by **{(1.0 - res['eff_components'] / ds['n_features']) * 100:.1f}%**.

                    #### Q2. First 3 vs. Last 3 Eigenfaces
                    - **First 3 (0, 1, 2):** Global lighting gradients, jawline/oval contour, and eye/nose symmetry.
                    - **Last 3 ({res['eff_components']-3}–{res['eff_components']-1}):** High-frequency spatial noise & alignment artifacts.

                    #### Q3. Importance of Whitening (`whiten=True`)
                    Divides each projection by `√λ_i` so `Cov(z_white) = I` (unit variance), preventing top illumination eigenmodes
                    from dominating the isotropic RBF SVM kernel `exp(-γ ||a - b||²)`.
                    """
                )

    with tab_fail:
        with st.container(border=True, key="panel_lab5_fail"):
            fail_c1, fail_c2 = st.columns([1.3, 1.0], gap="medium")
            with fail_c1:
                fig_fail = make_failures_figure(res)
                st.pyplot(fig_fail)
                plt.close(fig_fail)
            with fail_c2:
                st.markdown(
                    """
                    **Computer-Vision Hypotheses for Eigenface Misclassifications:**
                    1. **Illumination & Shadow Casts:** Harsh directional lighting shifts raw intensities along the top illumination eigenmodes.
                    2. **Out-of-Plane Pose & Head Rotation:** Yaw/pitch turns misalign facial landmarks relative to frontal templates.
                    3. **Occlusions, Eyeglasses & Expressions:** Sunglasses, microphones, and strong expressions alter local pixel neighborhoods.
                    4. **Class Imbalance:** Dominant classes (e.g., George W. Bush with ~530 samples) exert stronger boundary density.
                    """
                )

    render_qa_cards(
        "Follow-Up Questions (1 – 5) Complete Answers",
        [
            (
                "Why is dimensionality reduction important in computer vision?",
                "Raw images contain thousands to millions of strongly correlated pixels (<code>1850</code> here). Dimensionality reduction "
                "mitigates the curse of dimensionality, removes redundant correlations and noise, speeds up training/inference, "
                "and lowers overfitting risk.",
            ),
            (
                "What is the difference between the first principal component and the second principal component?",
                "<b>PC1</b> points along the direction of <b>maximum total variance</b> in the centered dataset (ambient brightness/lighting). "
                "<b>PC2</b> is <b>strictly orthogonal</b> to PC1 while capturing the largest remaining variance (directional shading or face contour).",
            ),
            (
                "If PCA reduces an image from 1,000 features to 100 components, what information might be lost?",
                "The discarded 900 trailing components contain <b>high-frequency spatial details</b> — sharp edges, skin textures, "
                "eyelashes, faint wrinkles, expression nuances, and sensor noise — yielding slightly smoothed reconstructions.",
            ),
            (
                "How can PCA be applied to face recognition?",
                "Training portraits are flattened, mean-centered, and projected onto the top <code>k</code> Eigenfaces "
                "(<code>z = W^T (x - μ)</code>). Query faces are projected onto the exact same basis and classified via SVM or nearest-neighbor distance.",
            ),
            (
                "Why should image features generally be centered before applying PCA?",
                "PCA solves for orthogonal axes passing through the origin. Without zero-centering (<code>x - μ</code>), PC1 gets pulled "
                "toward the <b>sample mean vector</b> rather than capturing genuine inter-person variance.",
            ),
        ],
        accent=accent,
    )
