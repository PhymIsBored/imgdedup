"""Optional Deep Learning embedding & verification backend (DINOv2 via timm/torch, or ONNX)."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imgdedup.io_utils import load_image_rgb
from imgdedup.models import ImageRecord, MatchType, VerificationResult

DEFAULT_DINOV2_MODEL = "vit_small_patch14_dinov2.lvd142m"

# Standard ImageNet normalization constants used by DINOv2 & SSCD models
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def has_torch_timm() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("timm") is not None
    )


def has_onnxruntime() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None


def dl_backend_status(onnx_model: Path | None = None) -> tuple[bool, str]:
    """Check if any DL backend can be initialized. Returns (available, backend_label)."""
    if onnx_model is not None:
        if has_onnxruntime() and onnx_model.exists():
            return True, f"onnx:{onnx_model.name}"
        return False, "onnx_unavailable"
    if has_torch_timm():
        return True, f"timm:{DEFAULT_DINOV2_MODEL}"
    return False, "unavailable"


def _preprocess_rgb(rgb: np.ndarray, size: int) -> np.ndarray:
    """Resize RGB uint8 image to (size, size) and convert to NCHW float32 ImageNet-normalized."""
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    normed = (resized - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.transpose(normed, (2, 0, 1))[None, ...].astype(np.float32)


@dataclass(slots=True)
class DLFeatureBundle:
    global_emb: np.ndarray  # (D,) L2-normalized float32
    patch_embs: np.ndarray | None = None  # (P, D) L2-normalized float32 if available


class DLEmbedder:
    """Lazy-loading deep visual embedder supporting timm DINOv2 and custom ONNX models."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_DINOV2_MODEL,
        onnx_model: Path | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.onnx_model = onnx_model
        self.device = device
        self.backend_id: str = ""
        self._input_size: int = 224
        self._torch_model: Any = None
        self._torch_device: Any = None
        self._ort_session: Any = None
        self._ort_input_name: str = ""
        self._initialized: bool = False

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return

        if self.onnx_model is not None:
            import onnxruntime as ort  # type: ignore[import-not-found]

            providers = ort.get_available_providers()
            preferred = [
                p
                for p in ("CUDAExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider")
                if p in providers
            ] or providers
            self._ort_session = ort.InferenceSession(str(self.onnx_model), providers=preferred)
            inp = self._ort_session.get_inputs()[0]
            self._ort_input_name = inp.name
            shape = inp.shape
            if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
                self._input_size = int(shape[2])
            else:
                self._input_size = 224
            self.backend_id = f"onnx:{self.onnx_model.name}"
            self._initialized = True
            return

        import timm  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        if self.device is None:
            dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            dev_str = self.device
        self._torch_device = torch.device(dev_str)

        # DINOv2 ViT models accept dynamic_img_size=True so 224x224 (16x16 patches) is fast on CPU
        kwargs: dict[str, Any] = {"pretrained": True, "num_classes": 0}
        if "dinov2" in self.model_name.lower() or "vit" in self.model_name.lower():
            kwargs["dynamic_img_size"] = True

        model = timm.create_model(self.model_name, **kwargs)
        model.eval()
        model.to(self._torch_device)
        self._torch_model = model
        # 224 is divisible by patch size 14 (16x16 patches) and patch size 16 (14x14 patches)
        self._input_size = 224
        self.backend_id = f"timm:{self.model_name}@{dev_str}"
        self._initialized = True

    def embed_rgb(self, rgb: np.ndarray, *, with_patches: bool = False) -> DLFeatureBundle:
        """Compute L2-normalized global embedding (and optional spatial patch tokens)."""
        self._ensure_loaded()
        x_np = _preprocess_rgb(rgb, self._input_size)

        if self._ort_session is not None:
            outputs = self._ort_session.run(None, {self._ort_input_name: x_np})
            vec = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec = vec / norm
            return DLFeatureBundle(global_emb=vec, patch_embs=None)

        import torch  # type: ignore[import-not-found]

        with torch.no_grad():
            x_t = torch.from_numpy(x_np).to(self._torch_device)
            feats = self._torch_model.forward_features(x_t)

            if isinstance(feats, torch.Tensor) and feats.ndim == 3:
                # ViT output: (1, num_prefix + num_patches, D)
                n_prefix = int(getattr(self._torch_model, "num_prefix_tokens", 1))
                cls_vec = feats[0, 0].detach().cpu().numpy().astype(np.float32)
                patch_mat = feats[0, n_prefix:].detach().cpu().numpy().astype(np.float32)

                # Combine CLS + mean-pooled patch token for stronger copy-detection invariance
                mean_patch = patch_mat.mean(axis=0) if patch_mat.shape[0] > 0 else cls_vec
                glob = cls_vec + mean_patch
                glob = glob / max(float(np.linalg.norm(glob)), 1e-8)

                if with_patches and patch_mat.shape[0] > 0:
                    p_norms = np.linalg.norm(patch_mat, axis=1, keepdims=True)
                    patch_mat = patch_mat / np.maximum(p_norms, 1e-8)
                    return DLFeatureBundle(global_emb=glob, patch_embs=patch_mat)
                return DLFeatureBundle(global_emb=glob, patch_embs=None)

            # Fallback for CNN / pooled models
            pooled = self._torch_model.forward_head(feats, pre_logits=True)
            vec = pooled[0].detach().cpu().numpy().astype(np.float32).reshape(-1)
            vec = vec / max(float(np.linalg.norm(vec)), 1e-8)
            return DLFeatureBundle(global_emb=vec, patch_embs=None)

    def embed_path(self, path: str | Path, *, with_patches: bool = False) -> DLFeatureBundle:
        rgb, _, _, _ = load_image_rgb(path, max_dim=512)
        return self.embed_rgb(rgb, with_patches=with_patches)

    def verify_pair(
        self,
        rec_a: ImageRecord,
        rec_b: ImageRecord,
        cpu_result: VerificationResult,
    ) -> VerificationResult:
        """Deep-learning verification for ambiguous pairs using global + spatial patch tokens."""
        assert rec_a.id is not None and rec_b.id is not None
        try:
            fa = self.embed_path(rec_a.path, with_patches=True)
            fb = self.embed_path(rec_b.path, with_patches=True)
        except Exception as exc:
            return VerificationResult(
                id_a=rec_a.id,
                id_b=rec_b.id,
                is_match=False,
                ambiguous=False,
                verification_path="dl_error",
                details={**cpu_result.details, "dl_error": str(exc)},
            )

        global_cos = float(np.dot(fa.global_emb, fb.global_emb))
        patch_p70 = None
        patch_match_frac = None
        cross_patch_p70 = None

        if (
            fa.patch_embs is not None
            and fb.patch_embs is not None
            and fa.patch_embs.shape == fb.patch_embs.shape
        ):
            # 1) Spatially aligned patch cosine similarity (great for uncropped text edits)
            aligned_sims = np.sum(fa.patch_embs * fb.patch_embs, axis=1)
            patch_p70 = float(np.percentile(aligned_sims, 70))
            patch_match_frac = float((aligned_sims >= 0.72).mean())

            # 2) Best-matching patch similarity (handles caption bars / shifted crops!)
            sim_mat = fa.patch_embs @ fb.patch_embs.T
            best_a_to_b = sim_mat.max(axis=1)
            best_b_to_a = sim_mat.max(axis=0)
            sym_best = 0.5 * (
                float(np.percentile(best_a_to_b, 70)) + float(np.percentile(best_b_to_a, 70))
            )
            cross_patch_p70 = sym_best

        # Fuse signals conservatively to prevent false positives on merely semantically similar images
        is_match = False
        match_type: MatchType | None = None
        conf = max(0.0, min(0.99, global_cos))

        if patch_p70 is not None and cross_patch_p70 is not None and patch_match_frac is not None:
            if global_cos >= 0.86 and (patch_p70 >= 0.76 or cross_patch_p70 >= 0.82):
                is_match = True
                conf = min(0.98, 0.45 * global_cos + 0.55 * max(patch_p70, cross_patch_p70))
            elif global_cos >= 0.80 and patch_match_frac >= 0.55 and patch_p70 >= 0.80:
                is_match = True
                conf = min(0.96, 0.40 * global_cos + 0.60 * patch_p70)
            elif global_cos >= 0.62 and patch_match_frac >= 0.58 and patch_p70 >= 0.84:
                # Heavy localized text/overlay edit shifts the global pooled vector,
                # while the unedited spatial patch tokens still align strongly.
                is_match = True
                conf = min(0.95, 0.30 * global_cos + 0.70 * patch_p70)
            elif global_cos >= 0.82 and cross_patch_p70 >= 0.85:
                is_match = True
                conf = min(0.95, 0.45 * global_cos + 0.55 * cross_patch_p70)

            if is_match:
                # If aligned patch matches are very high everywhere, it's reencoded;
                # if localized patches diverge while majority match strongly, it's edited text!
                if patch_match_frac >= 0.90 and global_cos >= 0.96:
                    match_type = MatchType.REENCODED
                elif patch_match_frac >= 0.45 or cross_patch_p70 >= 0.82:
                    match_type = MatchType.EDITED_TEXT
                else:
                    match_type = MatchType.SIMILAR_VARIANT
        else:
            # Global embedding only (e.g. ONNX model without spatial patch output)
            if global_cos >= 0.88:
                is_match = True
                match_type = MatchType.REENCODED if global_cos >= 0.97 else MatchType.EDITED_TEXT

        details = dict(cpu_result.details)
        details.update(
            {
                "dl_backend": self.backend_id,
                "dl_global_cos": round(global_cos, 4),
                "dl_patch_p70": round(patch_p70, 4) if patch_p70 is not None else None,
                "dl_patch_match_frac": (
                    round(patch_match_frac, 4) if patch_match_frac is not None else None
                ),
                "dl_cross_patch_p70": (
                    round(cross_patch_p70, 4) if cross_patch_p70 is not None else None
                ),
            }
        )

        return VerificationResult(
            id_a=rec_a.id,
            id_b=rec_b.id,
            is_match=is_match,
            ambiguous=False,
            match_type=match_type,
            confidence=round(conf, 4),
            verification_path=f"dl_{self.backend_id.split(':')[0]}" if is_match else "dl_rejected",
            details=details,
        )
