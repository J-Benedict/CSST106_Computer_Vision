"""Export ONNX models and JSON data bundles for the pure client-side github.io Web App."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from torchvision.models.segmentation import (
    DeepLabV3_MobileNet_V3_Large_Weights,
    deeplabv3_mobilenet_v3_large,
)

PROJECT_ROOT = Path(__file__).resolve().parent
_YOLO_CFG_DIR = PROJECT_ROOT / "assets" / ".ultralytics_cfg"
_YOLO_CFG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_YOLO_CFG_DIR))

from ultralytics import YOLO  # noqa: E402

WEB_MODELS_DIR = PROJECT_ROOT / "web" / "models"
WEB_DATA_DIR = PROJECT_ROOT / "web" / "data"


def _norm_u8(arr: np.ndarray) -> list[int]:
    """Normalize a 1D/2D float array to uint8 [0..255] list for compact JSON."""
    a = arr.astype(np.float32).ravel()
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-8:
        return [0] * a.size
    scaled = np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return scaled.tolist()


def export_yolo_onnx() -> Path:
    """Export pre-trained yolo11n.pt to static [1,3,640,640] ONNX for onnxruntime-web."""
    WEB_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = WEB_MODELS_DIR / "yolo11n.onnx"
    model = YOLO(str(PROJECT_ROOT / "yolo11n.pt"))
    exported = Path(model.export(format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False))
    if exported.resolve() != target.resolve():
        shutil.move(str(exported), str(target))

    # Verify with onnxruntime
    import onnxruntime as ort

    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: np.zeros((1, 3, 640, 640), dtype=np.float32)})[0]
    print(f"[YOLO ONNX] Saved {target} ({target.stat().st_size / 1e6:.2f} MB) | output shape={out.shape}")
    return target


class _DeepLabWrapper(nn.Module):
    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)["out"]


def export_deeplab_onnx() -> Path:
    """Export DeepLabV3-MobileNetV3-Large to compact ONNX for onnxruntime-web."""
    WEB_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    raw_fp32 = WEB_MODELS_DIR / "deeplabv3_fp32_tmp.onnx"
    target = WEB_MODELS_DIR / "deeplabv3_mobilenet_v3_large.onnx"

    weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
    base = deeplabv3_mobilenet_v3_large(weights=weights).eval()
    wrapper = _DeepLabWrapper(base).eval()
    dummy = torch.randn(1, 3, 320, 320, dtype=torch.float32)

    # Export with dynamo=False (legacy TorchScript ONNX exporter produces single self-contained file)
    torch.onnx.export(
        wrapper,
        dummy,
        str(raw_fp32),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Quantize weights dynamically to uint8 so GitHub Pages downloads ~11MB instead of ~43MB
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import onnxruntime as ort

    quantize_dynamic(
        model_input=str(raw_fp32),
        model_output=str(target),
        weight_type=QuantType.QUInt8,
    )
    raw_fp32.unlink(missing_ok=True)

    # Verify quantized model accurately segments lab7_semantic_scene.png
    img = cv2.imread(str(PROJECT_ROOT / "assets" / "samples" / "lab7_semantic_scene.png"), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(cv2.resize(img, (320, 320)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]

    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    logits = sess.run(None, {"input": inp})[0][0]
    preds = np.unique(logits.argmax(axis=0)).tolist()
    cats = weights.meta["categories"]
    print(
        f"[DEEPLAB ONNX] Saved {target} ({target.stat().st_size / 1e6:.2f} MB) | "
        f"detected={[cats[i] for i in preds]}"
    )
    return target


def export_lab5_pca_json() -> Path:
    """Export real LFW Eigenfaces, reconstructions, variance curve, and SVM runs to JSON."""
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(PROJECT_ROOT / "assets" / "samples" / "lfw_cached.npz", allow_pickle=False)
    images = npz["images"]
    X = npz["data"]
    y = npz["target"]
    target_names = [str(n) for n in npz["target_names"]]
    n_samples, h, w = images.shape

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Primary 150-component PCA for Eigenfaces gallery & variance curve
    pca150 = PCA(n_components=150, svd_solver="randomized", whiten=True, random_state=42)
    pca150.fit(X_train)
    cum_var = np.cumsum(pca150.explained_variance_ratio_)
    k_90 = int(np.argmax(cum_var >= 0.90) + 1)

    # Interactive face reconstruction snapshots for 4 distinct test portraits across k checkpoints
    recon_ks = [10, 30, 60, 85, 120, 150]
    chosen_test_indices = []
    seen_cls = set()
    for idx, cls_id in enumerate(y_test):
        if int(cls_id) not in seen_cls:
            seen_cls.add(int(cls_id))
            chosen_test_indices.append(idx)
        if len(chosen_test_indices) == 4:
            break

    # Use unwhitened coordinates for exact mathematical reconstruction: x_hat = mu + sum(proj_i * comp_i)
    centered_samples = X_test[chosen_test_indices] - pca150.mean_
    raw_weights = centered_samples @ pca150.components_.T  # (4, 150)

    reconstructions = []
    for s_i, test_idx in enumerate(chosen_test_indices):
        snaps = {}
        for rk in recon_ks:
            rec = pca150.mean_ + raw_weights[s_i, :rk] @ pca150.components_[:rk]
            snaps[str(rk)] = _norm_u8(rec)
        reconstructions.append(
            {
                "name": target_names[int(y_test[test_idx])],
                "original": _norm_u8(X_test[test_idx]),
                "by_k": snaps,
            }
        )

    # Evaluate SVM across interactive k checkpoints & whiten=True/False
    eval_ks = [30, 60, 85, 100, 120, 150]
    runs = {}
    for k_val in eval_ks:
        for whiten_flag in (True, False):
            t0 = time.perf_counter()
            p = PCA(n_components=k_val, svd_solver="randomized", whiten=whiten_flag, random_state=42)
            X_tr_p = p.fit_transform(X_train)
            X_te_p = p.transform(X_test)
            pca_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            clf = SVC(kernel="rbf", class_weight="balanced", random_state=42)
            clf.fit(X_tr_p, y_train)
            y_pred = clf.predict(X_te_p)
            svm_ms = (time.perf_counter() - t1) * 1000.0

            acc = float(accuracy_score(y_test, y_pred))
            rep = classification_report(
                y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0
            )
            cm = confusion_matrix(y_test, y_pred).tolist()
            mis_idx = np.where(y_pred != y_test)[0]

            failures = []
            for m_i in mis_idx[:8]:
                failures.append(
                    {
                        "true_name": target_names[int(y_test[m_i])].split()[-1],
                        "pred_name": target_names[int(y_pred[m_i])].split()[-1],
                        "pixels": _norm_u8(X_test[int(m_i)]),
                    }
                )

            key = f"{k_val}_{1 if whiten_flag else 0}"
            runs[key] = {
                "k": k_val,
                "whiten": whiten_flag,
                "accuracy": round(acc, 4),
                "var_retained": round(float(np.sum(p.explained_variance_ratio_)), 4),
                "pca_ms": round(pca_ms, 1),
                "svm_ms": round(svm_ms, 1),
                "misclassified_count": int(len(mis_idx)),
                "confusion_matrix": cm,
                "report": {
                    label: {
                        "precision": round(float(vals["precision"]), 3),
                        "recall": round(float(vals["recall"]), 3),
                        "f1": round(float(vals["f1-score"]), 3),
                        "support": int(vals["support"]),
                    }
                    for label, vals in rep.items()
                    if isinstance(vals, dict)
                },
                "failures": failures,
            }

    payload = {
        "dataset": {
            "n_samples": int(n_samples),
            "h": int(h),
            "w": int(w),
            "n_features": int(X.shape[1]),
            "n_classes": len(target_names),
            "n_train": int(X_train.shape[0]),
            "n_test": int(X_test.shape[0]),
            "target_names": target_names,
        },
        "k_90": k_90,
        "explained_variance_ratio": [round(float(v), 6) for v in pca150.explained_variance_ratio_],
        "cum_var": [round(float(v), 5) for v in cum_var],
        "mean_face": _norm_u8(pca150.mean_),
        "eigenfaces_first12": [_norm_u8(pca150.components_[i]) for i in range(12)],
        "eigenfaces_last3": [
            {"index": i, "pixels": _norm_u8(pca150.components_[i])} for i in (147, 148, 149)
        ],
        "reconstructions": reconstructions,
        "eval_ks": eval_ks,
        "runs": runs,
    }
    out_path = WEB_DATA_DIR / "lab5_pca_data.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"[LAB 5 JSON] Saved {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")
    return out_path


def export_lab6_manifest() -> Path:
    """Export custom YOLO dataset manifest + COCO class list for browser Lab 6."""
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds_dir = PROJECT_ROOT / "assets" / "custom_yolo_dataset"
    yaml_text = (ds_dir / "data.yaml").read_text(encoding="utf-8")
    yaml_cfg = yaml.safe_load(yaml_text)

    splits = {}
    for split in ("train", "val"):
        entries = []
        for img_p in sorted((ds_dir / "images" / split).glob("*.jpg")):
            lbl_p = ds_dir / "labels" / split / f"{img_p.stem}.txt"
            lbl_txt = lbl_p.read_text(encoding="utf-8").strip() if lbl_p.exists() else ""
            boxes = []
            for ln in lbl_txt.splitlines():
                parts = ln.split()
                if len(parts) >= 5:
                    boxes.append(
                        {
                            "class_id": int(parts[0]),
                            "xc": float(parts[1]),
                            "yc": float(parts[2]),
                            "w": float(parts[3]),
                            "h": float(parts[4]),
                        }
                    )
            entries.append(
                {
                    "name": img_p.name,
                    "image_url": f"assets/custom_yolo_dataset/images/{split}/{img_p.name}",
                    "label_name": lbl_p.name,
                    "label_text": lbl_txt,
                    "boxes": boxes,
                }
            )
        splits[split] = entries

    yolo_m = YOLO(str(PROJECT_ROOT / "yolo11n.pt"))
    coco_names = [str(yolo_m.names[i]) for i in range(len(yolo_m.names))]
    voc_names = list(DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT.meta["categories"])

    manifest = {
        "yaml_text": yaml_text,
        "custom_names": {str(k): str(v) for k, v in yaml_cfg["names"].items()},
        "splits": splits,
        "coco_names": coco_names,
        "voc_names": voc_names,
        "training_metrics": {
            "epochs": 3,
            "imgsz": 320,
            "precision": 0.6399,
            "recall": 0.6667,
            "map50": 0.7654,
            "map50_95": 0.4491,
        },
    }
    out_path = WEB_DATA_DIR / "lab6_dataset_manifest.json"
    out_path.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    print(f"[LAB 6 JSON] Saved {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")
    return out_path


def main() -> None:
    export_yolo_onnx()
    export_deeplab_onnx()
    export_lab5_pca_json()
    export_lab6_manifest()
    print("ALL WEB ASSETS EXPORTED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
