"""Optional Deep Learning embedding & verification backend (DINOv2 via timm/torch, or ONNX)."""

from __future__ import annotations

import contextlib
import importlib.util
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imgdedup.io_utils import load_image_rgb
from imgdedup.models import ImageRecord, MatchType, VerificationResult

DEFAULT_DINOV2_MODEL = "vit_small_patch14_dinov2.lvd142m"
BEST_DINOV2_MODEL = "vit_base_patch14_dinov2.lvd142m"
BEST_GPU_DINOV2_MODEL = "vit_giant_patch14_reg4_dinov2.lvd142m"


@dataclass(frozen=True, slots=True)
class DLModelInfo:
    """Metadata describing a curated Stage 4 deep-learning model option."""

    name: str
    backend: str  # "timm" | "onnx"
    preset: str
    size: str
    embed_dim: str
    speed: str
    matching: str
    recommended: bool
    features: str


CURATED_DL_MODELS: tuple[DLModelInfo, ...] = (
    DLModelInfo(
        name=DEFAULT_DINOV2_MODEL,
        backend="timm",
        preset="balanced*",
        size="~88 MB",
        embed_dim="384",
        speed="Fast",
        matching="Global + patches",
        recommended=True,
        features="Global + patch tokens (384d); fast CPU default, tuned thresholds",
    ),
    DLModelInfo(
        name="vit_small_patch14_reg4_dinov2.lvd142m",
        backend="timm",
        preset="-",
        size="~88 MB",
        embed_dim="384",
        speed="Fast",
        matching="Global + patches",
        recommended=False,
        features="Small DINOv2 + 4 register tokens (384d); cleaner patch maps",
    ),
    DLModelInfo(
        name=BEST_DINOV2_MODEL,
        backend="timm",
        preset="best",
        size="~346 MB",
        embed_dim="768",
        speed="Medium",
        matching="Global + patches",
        recommended=True,
        features="Global + patch tokens (768d); higher accuracy, used by --best",
    ),
    DLModelInfo(
        name="vit_base_patch14_reg4_dinov2.lvd142m",
        backend="timm",
        preset="-",
        size="~346 MB",
        embed_dim="768",
        speed="Medium",
        matching="Global + patches",
        recommended=False,
        features="Base DINOv2 + 4 register tokens (768d); fewer background artifacts",
    ),
    DLModelInfo(
        name="vit_large_patch14_dinov2.lvd142m",
        backend="timm",
        preset="-",
        size="~1.2 GB",
        embed_dim="1024",
        speed="Slow",
        matching="Global + patches",
        recommended=True,
        features="Global + patch tokens (1024d); max detail (GPU recommended)",
    ),
    DLModelInfo(
        name="vit_large_patch14_reg4_dinov2.lvd142m",
        backend="timm",
        preset="-",
        size="~1.2 GB",
        embed_dim="1024",
        speed="Slow",
        matching="Global + patches",
        recommended=False,
        features="Large DINOv2 + 4 register tokens (1024d); GPU recommended",
    ),
    DLModelInfo(
        name="vit_giant_patch14_dinov2.lvd142m",
        backend="timm",
        preset="-",
        size="~4.5 GB",
        embed_dim="1536",
        speed="GPU",
        matching="Global + patches",
        recommended=False,
        features="Largest DINOv2 (1.1B, 1536d); practical on GPU only",
    ),
    DLModelInfo(
        name=BEST_GPU_DINOV2_MODEL,
        backend="timm",
        preset="best-gpu",
        size="~4.5 GB",
        embed_dim="1536",
        speed="GPU",
        matching="Global + patches",
        recommended=True,
        features="Giant DINOv2 + 4 registers (1.1B, 1536d); used by --best-gpu",
    ),
    DLModelInfo(
        name="<file.onnx> (--onnx-model)",
        backend="onnx",
        preset="-",
        size="custom",
        embed_dim="custom",
        speed="Fast",
        matching="Global only",
        recommended=True,
        features="Offline local ONNX embedder (e.g. SSCD); global cosine only",
    ),
)


def list_curated_dl_models(*, full: bool = False) -> list[DLModelInfo]:
    """Return curated Stage 4 models (recommended subset by default, all variants with full=True)."""
    if full:
        return list(CURATED_DL_MODELS)
    return [m for m in CURATED_DL_MODELS if m.recommended]


def list_timm_pretrained_models(pattern: str = "*") -> list[str]:
    """Return sorted pretrained model names available in the installed `timm` package."""
    if not has_torch_timm():
        return []
    import timm  # type: ignore[import-not-found]

    return sorted(timm.list_models(pattern, pretrained=True))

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


_DEVICE_INFO_CACHE: tuple[str, str | None] | None = None


def dl_device_info() -> tuple[str, str | None]:
    """Detect best available PyTorch accelerator. Returns `(device_type, device_name)`."""
    global _DEVICE_INFO_CACHE
    if _DEVICE_INFO_CACHE is not None:
        return _DEVICE_INFO_CACHE
    if not has_torch_timm():
        return ("cpu", None)
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            try:
                name = str(torch.cuda.get_device_name(0))
            except Exception:
                name = "CUDA GPU"
            _DEVICE_INFO_CACHE = ("cuda", name)
            return _DEVICE_INFO_CACHE
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            try:
                name = str(xpu.get_device_name(0))
            except Exception:
                name = "Intel XPU"
            _DEVICE_INFO_CACHE = ("xpu", name)
            return _DEVICE_INFO_CACHE
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            _DEVICE_INFO_CACHE = ("mps", "Apple MPS")
            return _DEVICE_INFO_CACHE
    except Exception:
        pass
    _DEVICE_INFO_CACHE = ("cpu", None)
    return _DEVICE_INFO_CACHE


def has_gpu_accelerator() -> bool:
    """Return True if a GPU accelerator (CUDA, XPU, or MPS) is available to PyTorch."""
    return dl_device_info()[0] != "cpu"


_DL_DEVICE_RE = re.compile(r"^(?:auto|cpu|mps|(?:cuda|xpu)(?::[0-9]+)?)$")


def validate_dl_device(device: str | None) -> str:
    """Validate and normalize `--dl-device` ('auto', 'cpu', 'cuda[:N]', 'xpu[:N]', 'mps')."""
    norm = (device or "auto").strip().lower()
    if not norm:
        return "auto"
    if not _DL_DEVICE_RE.match(norm):
        raise ValueError(
            f"Unsupported --dl-device {device!r}. Expected one of: auto, cpu, cuda, cuda:<idx>, mps, xpu."
        )
    return norm


def check_dl_device_available(device: str) -> tuple[bool, str]:
    """Verify an explicit PyTorch device string is supported in this environment."""
    norm = validate_dl_device(device)
    if norm in ("auto", "cpu"):
        return True, ""
    if not has_torch_timm():
        return False, "PyTorch/timm is not installed in this environment."
    import torch  # type: ignore[import-not-found]

    if norm == "cuda" or norm.startswith("cuda:"):
        if not torch.cuda.is_available():
            return (
                False,
                "CUDA device requested, but PyTorch has no CUDA GPU available. "
                "Run inside `nix develop .#dl-cuda` with NVIDIA drivers active.",
            )
        if ":" in norm:
            idx = int(norm.split(":", 1)[1])
            if idx >= torch.cuda.device_count():
                return (
                    False,
                    f"CUDA device {norm!r} out of range (available count: {torch.cuda.device_count()}).",
                )
        return True, ""

    if norm == "xpu" or norm.startswith("xpu:"):
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            return False, "Intel XPU device requested, but PyTorch has no XPU backend available."
        if ":" in norm:
            idx = int(norm.split(":", 1)[1])
            if idx >= xpu.device_count():
                return False, f"XPU device {norm!r} out of range."
        return True, ""

    if norm == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            return False, "Apple MPS device requested, but PyTorch has no MPS backend available."
        return True, ""

    return False, f"Unsupported device: {norm!r}"


def _onnx_backend_id(onnx_model: Path) -> str:
    """Build a collision-resistant cache key for a local ONNX model file."""
    resolved = onnx_model.expanduser().resolve()
    try:
        st = resolved.stat()
        fp = f"{st.st_size:x}_{st.st_mtime_ns:x}"
    except OSError:
        fp = "unknown"
    return f"onnx:{resolved.name}:{fp}"


def dl_backend_status(
    onnx_model: Path | None = None,
    *,
    model_name: str = DEFAULT_DINOV2_MODEL,
) -> tuple[bool, str]:
    """Check if any DL backend can be initialized. Returns (available, backend_label)."""
    if onnx_model is not None:
        if has_onnxruntime() and onnx_model.is_file():
            return True, f"onnx:{onnx_model.name}"
        return False, "onnx_unavailable"
    if has_torch_timm():
        return True, f"timm:{model_name}"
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


def _is_oom_error(exc: BaseException) -> bool:
    """Return True if an exception represents a GPU/CUDA out-of-memory failure."""
    msg = str(exc).lower()
    if "out of memory" in msg or "cudaerrormemoryallocation" in msg:
        return True
    return exc.__class__.__name__ == "OutOfMemoryError"


def _clear_cuda_cache() -> None:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _safe_l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8 and np.isfinite(norm):
        return arr / norm
    return arr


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
        self.device_name: str | None = None
        self._input_size: int = 224
        self._torch_model: Any = None
        self._torch_device: Any = None
        self._amp_dtype: Any = None
        self._ort_session: Any = None
        self._ort_input_name: str = ""
        self._initialized: bool = False
        self._load_error: str | None = None
        self._max_batch_size: int | None = None
        self._bundle_cache: dict[tuple[str, bool], DLFeatureBundle] = {}

    @property
    def display_backend(self) -> str:
        if not self.backend_id:
            return ""
        if self.device_name:
            return f"{self.backend_id} ({self.device_name})"
        return self.backend_id

    @property
    def is_gpu(self) -> bool:
        return self._torch_device is not None and self._torch_device.type != "cpu"

    def _ensure_loaded(self) -> None:
        if self._initialized:
            return
        if self._load_error is not None:
            raise RuntimeError(self._load_error)

        try:
            self._load_backend()
        except Exception as exc:
            self._load_error = str(exc)
            raise

    def _load_backend(self) -> None:
        req_dev = validate_dl_device(self.device)

        if self.onnx_model is not None:
            import onnxruntime as ort  # type: ignore[import-not-found]

            if not self.onnx_model.is_file():
                raise FileNotFoundError(f"ONNX model file not found: {self.onnx_model}")

            providers = ort.get_available_providers()
            if req_dev == "cpu":
                preferred = (
                    ["CPUExecutionProvider"] if "CPUExecutionProvider" in providers else providers
                )
            else:
                preferred = [
                    p
                    for p in (
                        "CUDAExecutionProvider",
                        "ROCMExecutionProvider",
                        "CPUExecutionProvider",
                    )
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
            self.backend_id = _onnx_backend_id(self.onnx_model)
            self._initialized = True
            return

        import timm  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        if req_dev == "auto":
            dev_str, dev_name = dl_device_info()
        else:
            ok, err_msg = check_dl_device_available(req_dev)
            if not ok:
                raise RuntimeError(err_msg)
            dev_str = req_dev
            dev_name = None

        self._torch_device = torch.device(dev_str)
        if self._torch_device.type == "cuda":
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
            except Exception:
                pass
            bf16_ok = False
            try:
                bf16_ok = bool(torch.cuda.is_bf16_supported())
            except Exception:
                bf16_ok = False
            self._amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
            if dev_name is None:
                try:
                    dev_name = str(torch.cuda.get_device_name(self._torch_device))
                except Exception:
                    dev_name = "CUDA GPU"
        elif self._torch_device.type == "xpu" and dev_name is None:
            try:
                dev_name = str(torch.xpu.get_device_name(self._torch_device))
            except Exception:
                dev_name = "Intel XPU"
        elif self._torch_device.type == "mps" and dev_name is None:
            dev_name = "Apple MPS"
        self.device_name = dev_name

        # DINOv2 ViT models accept dynamic_img_size=True so 224x224 (16x16 patches) runs cleanly;
        # some ViT hybrids (mobilevit/levit/maxvit/fastvit) reject dynamic_img_size -> retry without it.
        base_kwargs: dict[str, Any] = {"pretrained": True, "num_classes": 0}
        used_dynamic = False
        if "dinov2" in self.model_name.lower() or "vit" in self.model_name.lower():
            try:
                model = timm.create_model(self.model_name, dynamic_img_size=True, **base_kwargs)
                used_dynamic = True
            except TypeError:
                model = timm.create_model(self.model_name, **base_kwargs)
        else:
            model = timm.create_model(self.model_name, **base_kwargs)

        model.eval()
        model.to(self._torch_device)
        self._torch_model = model

        # 224 is divisible by patch size 14 (16x16) and 16 (14x14) for dynamic ViTs;
        # fixed-size backbones honor their pretrained input resolution from default_cfg.
        input_size = 224
        if not used_dynamic:
            cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None) or {}
            cfg_size = cfg.get("input_size") if isinstance(cfg, dict) else None
            if (
                isinstance(cfg_size, (tuple, list))
                and len(cfg_size) >= 3
                and isinstance(cfg_size[-1], int)
                and cfg_size[-1] > 0
            ):
                input_size = int(cfg_size[-1])
        self._input_size = input_size
        self.backend_id = f"timm:{self.model_name}@{dev_str}"
        self._initialized = True

    def _embed_rgb_batch_once(
        self,
        rgbs: list[np.ndarray],
        *,
        with_patches: bool = False,
    ) -> list[DLFeatureBundle]:
        """Run a single forward pass for `rgbs` on the initialized backend."""
        if self._ort_session is not None:
            results: list[DLFeatureBundle] = []
            for rgb in rgbs:
                x_np = _preprocess_rgb(rgb, self._input_size)
                outputs = self._ort_session.run(None, {self._ort_input_name: x_np})
                vec = _safe_l2_normalize(np.asarray(outputs[0], dtype=np.float32))
                results.append(DLFeatureBundle(global_emb=vec, patch_embs=None))
            return results

        import torch  # type: ignore[import-not-found]

        x_batch = np.concatenate([_preprocess_rgb(rgb, self._input_size) for rgb in rgbs], axis=0)
        amp_ctx: Any = (
            torch.amp.autocast(device_type="cuda", dtype=self._amp_dtype)
            if self._torch_device.type == "cuda" and self._amp_dtype is not None
            else contextlib.nullcontext()
        )

        with torch.inference_mode(), amp_ctx:
            x_t = torch.from_numpy(x_batch).to(self._torch_device, non_blocking=self.is_gpu)
            feats = self._torch_model.forward_features(x_t)

            if isinstance(feats, torch.Tensor) and feats.ndim == 3:
                # ViT output: (B, num_prefix + num_patches, D)
                n_prefix = int(getattr(self._torch_model, "num_prefix_tokens", 1))
                feats_np = feats.detach().float().cpu().numpy()
                if not np.isfinite(feats_np).all():
                    feats_np = np.nan_to_num(feats_np, nan=0.0, posinf=0.0, neginf=0.0)
                out: list[DLFeatureBundle] = []
                for i in range(feats_np.shape[0]):
                    if n_prefix > 0:
                        cls_vec = feats_np[i, 0]
                        patch_mat = feats_np[i, n_prefix:]
                        mean_patch = patch_mat.mean(axis=0) if patch_mat.shape[0] > 0 else cls_vec
                        glob = _safe_l2_normalize(cls_vec + mean_patch)
                    else:
                        # Prefix-free ViT (e.g. SigLIP / global-average-pool ViT): do not double-count patch 0
                        patch_mat = feats_np[i]
                        glob = _safe_l2_normalize(patch_mat.mean(axis=0))

                    if with_patches and patch_mat.shape[0] > 0:
                        p_norms = np.linalg.norm(patch_mat, axis=1, keepdims=True)
                        norm_patches = patch_mat / np.maximum(p_norms, 1e-8)
                        out.append(DLFeatureBundle(global_emb=glob, patch_embs=norm_patches))
                    else:
                        out.append(DLFeatureBundle(global_emb=glob, patch_embs=None))
                return out

            # Fallback for CNN / pooled models
            pooled = self._torch_model.forward_head(feats, pre_logits=True)
            pooled_np = pooled.detach().float().cpu().numpy().reshape(len(rgbs), -1)
            out = []
            for i in range(pooled_np.shape[0]):
                vec = _safe_l2_normalize(pooled_np[i])
                out.append(DLFeatureBundle(global_emb=vec, patch_embs=None))
            return out

    def embed_rgb_batch(
        self,
        rgbs: list[np.ndarray],
        *,
        with_patches: bool = False,
    ) -> list[DLFeatureBundle]:
        """Compute L2-normalized embeddings for a batch of RGB images with CUDA OOM backoff."""
        if not rgbs:
            return []
        self._ensure_loaded()

        chunk_size = len(rgbs)
        if self._max_batch_size is not None:
            chunk_size = min(chunk_size, self._max_batch_size)

        results: list[DLFeatureBundle] = []
        idx = 0
        while idx < len(rgbs):
            sub = rgbs[idx : idx + chunk_size]
            try:
                results.extend(self._embed_rgb_batch_once(sub, with_patches=with_patches))
                idx += len(sub)
            except Exception as exc:
                if _is_oom_error(exc) and len(sub) > 1:
                    _clear_cuda_cache()
                    chunk_size = max(1, len(sub) // 2)
                    self._max_batch_size = (
                        chunk_size
                        if self._max_batch_size is None
                        else min(self._max_batch_size, chunk_size)
                    )
                    continue
                if _is_oom_error(exc):
                    _clear_cuda_cache()
                raise
        return results

    def embed_rgb(self, rgb: np.ndarray, *, with_patches: bool = False) -> DLFeatureBundle:
        """Compute L2-normalized global embedding (and optional spatial patch tokens)."""
        return self.embed_rgb_batch([rgb], with_patches=with_patches)[0]

    def embed_path(self, path: str | Path, *, with_patches: bool = False) -> DLFeatureBundle:
        key = (str(path), with_patches)
        cached = self._bundle_cache.get(key)
        if cached is not None:
            return cached
        # Reuse a cached with_patches=True bundle when only global embedding is requested
        if not with_patches:
            full_cached = self._bundle_cache.get((str(path), True))
            if full_cached is not None:
                return full_cached
        rgb, _, _, _ = load_image_rgb(path, max_dim=512)
        bundle = self.embed_rgb(rgb, with_patches=with_patches)
        if len(self._bundle_cache) >= 128:
            self._bundle_cache.clear()
        self._bundle_cache[key] = bundle
        return bundle

    def embed_paths_batch(
        self,
        paths: list[str | Path],
        *,
        with_patches: bool = False,
        batch_size: int | None = None,
    ) -> dict[str, DLFeatureBundle]:
        """Decode and embed multiple image paths in GPU/CPU batches."""
        self._ensure_loaded()
        eff_batch = batch_size if batch_size is not None else (16 if self.is_gpu else 4)
        if self._max_batch_size is not None:
            eff_batch = min(eff_batch, self._max_batch_size)
        results: dict[str, DLFeatureBundle] = {}
        pending_paths: list[str] = []
        pending_rgbs: list[np.ndarray] = []

        def _flush() -> None:
            if not pending_rgbs:
                return
            bundles = self.embed_rgb_batch(pending_rgbs, with_patches=with_patches)
            for p_str, b in zip(pending_paths, bundles, strict=True):
                results[p_str] = b
                if len(self._bundle_cache) < 128:
                    self._bundle_cache[(p_str, with_patches)] = b
            pending_paths.clear()
            pending_rgbs.clear()

        for p in paths:
            p_str = str(p)
            cached = self._bundle_cache.get((p_str, with_patches))
            if cached is None and not with_patches:
                cached = self._bundle_cache.get((p_str, True))
            if cached is not None:
                results[p_str] = cached
                continue
            try:
                rgb, _, _, _ = load_image_rgb(p_str, max_dim=512)
            except Exception:
                continue
            pending_paths.append(p_str)
            pending_rgbs.append(rgb)
            cur_limit = (
                min(eff_batch, self._max_batch_size)
                if self._max_batch_size is not None
                else eff_batch
            )
            if len(pending_rgbs) >= max(1, cur_limit):
                _flush()

        _flush()
        return results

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
        if not np.isfinite(global_cos):
            return VerificationResult(
                id_a=rec_a.id,
                id_b=rec_b.id,
                is_match=False,
                ambiguous=False,
                verification_path="dl_error",
                details={**cpu_result.details, "dl_error": "non-finite embedding cosine"},
            )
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
                # if majority of aligned patches match (or caption bar differs), it's edited text;
                # if patches match mainly across shifted positions (cross-patch), it's a cropped variant.
                if patch_match_frac >= 0.90 and global_cos >= 0.96:
                    match_type = MatchType.REENCODED
                elif patch_match_frac >= 0.55 or (rec_a.has_caption_bar != rec_b.has_caption_bar):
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
