"""OCR backends (RapidOCR ONNX mobile/server/v6 + Hayai OCR v2.7 Supernova) and Language ID."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import time
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from imgdedup.io_utils import load_image_rgb
from imgdedup.models import OCRBox, OCRResult

DEFAULT_OCR_MODEL = "rapidocr-mobile"
BEST_OCR_MODEL = "rapidocr-server"
BEST_GPU_OCR_MODEL = "hayai-v2.7"

_FASTTEXT_LID_URL = (
    "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
)
_FASTTEXT_LID_FILENAME = "lid.176.ftz"

# Bit-for-bit SHA-256-verified HuggingFace mirrors for RapidOCR's core PP-OCRv5 ONNX files.
# RapidOCR's default_models.yaml only lists www.modelscope.cn with zero retries; preferring
# verified HF mirrors with automatic fallback + retries avoids transient ModelScope failures.
_RAPIDOCR_HF_MIRRORS: dict[tuple[str, str], str] = {
    (
        "ch_PP-OCRv5_det_mobile.onnx",
        "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
    ): "https://huggingface.co/breezedeus/cnstd-ppocr-ch_PP-OCRv5_det/resolve/main/ch_PP-OCRv5_det_infer.onnx",
    (
        "ch_PP-OCRv5_det_server.onnx",
        "0f8846b1d4bba223a2a2f9d9b44022fbc22cc019051a602b41a7fda9667e4cad",
    ): "https://huggingface.co/breezedeus/cnstd-ppocr-ch_PP-OCRv5_det_server/resolve/main/ch_PP-OCRv5_det_server_infer.onnx",
    (
        "ch_PP-OCRv5_rec_mobile.onnx",
        "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5",
    ): "https://huggingface.co/breezedeus/cnocr-ppocr-ch_PP-OCRv5/resolve/main/ch_PP-OCRv5_rec_infer.onnx",
    (
        "ch_PP-OCRv5_rec_server.onnx",
        "e09385400eaaaef34ceff54aeb7c4f0f1fe014c27fa8b9905d4709b65746562a",
    ): "https://huggingface.co/breezedeus/cnocr-ppocr-ch_PP-OCRv5_server/resolve/main/ch_PP-OCRv5_server_rec_infer.onnx",
    (
        "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
    ): "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv1/ch_ppocr_mobile_v2.0_cls_infer.onnx",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_verified_file(
    urls: Sequence[str],
    target_path: Path,
    *,
    expected_sha256: str | None = None,
    attempts_per_url: int = 3,
    chunk_size: int = 256 * 1024,
    connect_timeout: float = 15.0,
    read_timeout: float = 60.0,
) -> Path:
    """Download a model file with mirror fallback, retries, SHA-256 verification, and atomic rename."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    expected_norm = expected_sha256.lower().strip() if expected_sha256 else None

    if target_path.is_file():
        if expected_norm is None or _sha256_file(target_path).lower() == expected_norm:
            return target_path

    try:
        import requests  # type: ignore[import-not-found]
    except ImportError:
        requests = None

    errors: list[str] = []
    for url in urls:
        for attempt in range(1, max(1, attempts_per_url) + 1):
            tmp_path = (
                target_path.parent
                / f".{target_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
            )
            try:
                hasher = hashlib.sha256()
                bytes_written = 0
                expected_len: int | None = None

                if requests is not None:
                    with requests.get(
                        url,
                        stream=True,
                        timeout=(connect_timeout, read_timeout),
                        headers={"User-Agent": "imgdedup/0.1"},
                    ) as resp:
                        resp.raise_for_status()
                        cl = resp.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            expected_len = int(cl)
                        with tmp_path.open("wb") as fh:
                            for chunk in resp.iter_content(chunk_size=chunk_size):
                                if not chunk:
                                    continue
                                fh.write(chunk)
                                hasher.update(chunk)
                                bytes_written += len(chunk)
                else:
                    req = urllib.request.Request(url, headers={"User-Agent": "imgdedup/0.1"})
                    with urllib.request.urlopen(req, timeout=read_timeout) as resp:
                        cl = resp.headers.get("Content-Length")
                        if cl and cl.isdigit():
                            expected_len = int(cl)
                        with tmp_path.open("wb") as fh:
                            while True:
                                chunk = resp.read(chunk_size)
                                if not chunk:
                                    break
                                fh.write(chunk)
                                hasher.update(chunk)
                                bytes_written += len(chunk)

                if bytes_written <= 0:
                    raise OSError("Empty response body")
                if expected_len is not None and bytes_written != expected_len:
                    raise OSError(
                        f"Incomplete download ({bytes_written} of {expected_len} bytes)"
                    )
                digest = hasher.hexdigest().lower()
                if expected_norm is not None and digest != expected_norm:
                    raise ValueError(
                        f"SHA-256 mismatch for {target_path.name}: got {digest}, expected {expected_norm}"
                    )

                os.replace(tmp_path, target_path)
                return target_path
            except Exception as exc:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                errors.append(f"{url} (attempt {attempt}/{attempts_per_url}): {exc}")
                if attempt < attempts_per_url:
                    time.sleep(min(4.0, 0.8 * (2 ** (attempt - 1))))

    raise RuntimeError(
        f"Failed to download {target_path.name} after trying {len(urls)} source(s): "
        + "; ".join(errors[-3:])
    )


def _ensure_rapidocr_models(params: dict[str, Any]) -> None:
    """Pre-download RapidOCR ONNX models using verified mirrors + retries before RapidOCR init."""
    model_root = params.get("Global.model_root_dir")
    if not model_root:
        return
    try:
        from rapidocr.inference_engine.base import FileInfo, InferSession  # type: ignore[import-not-found]
        from rapidocr.utils.typings import TaskType  # type: ignore[import-not-found]
    except Exception:
        return

    root_dir = Path(str(model_root))
    # RapidOCR._initialize unconditionally loads Det, Cls, and Rec sessions even when use_cls/use_rec=False
    tasks: tuple[tuple[str, Any], ...] = (
        ("Det", TaskType.DET),
        ("Cls", TaskType.CLS),
        ("Rec", TaskType.REC),
    )

    for prefix, task_type in tasks:
        engine_type = params.get(f"{prefix}.engine_type")
        ocr_version = params.get(f"{prefix}.ocr_version")
        lang_type = params.get(f"{prefix}.lang_type")
        model_type = params.get(f"{prefix}.model_type")
        if None in (engine_type, ocr_version, lang_type, model_type):
            continue
        try:
            info = InferSession.get_model_url(
                FileInfo(
                    engine_type=engine_type,
                    ocr_version=ocr_version,
                    task_type=task_type,
                    lang_type=lang_type,
                    model_type=model_type,
                )
            )
        except Exception:
            continue

        upstream_url = str(info.get("model_dir") or "").strip()
        expected_sha = str(info.get("SHA256") or "").strip().lower() or None
        if not upstream_url:
            continue
        filename = Path(upstream_url).name
        target_path = root_dir / filename

        candidate_urls: list[str] = []
        if expected_sha is not None:
            hf_mirror = _RAPIDOCR_HF_MIRRORS.get((filename, expected_sha))
            if hf_mirror:
                candidate_urls.append(hf_mirror)
        candidate_urls.append(upstream_url)

        _download_verified_file(
            candidate_urls,
            target_path,
            expected_sha256=expected_sha,
        )


@dataclass(frozen=True, slots=True)
class OCRModelInfo:
    """Metadata describing a curated OCR model option."""

    name: str
    backend: str  # "rapidocr" | "hayai"
    preset: str
    size: str
    speed: str
    languages: str
    recommended: bool
    features: str


CURATED_OCR_MODELS: tuple[OCRModelInfo, ...] = (
    OCRModelInfo(
        name=DEFAULT_OCR_MODEL,
        backend="rapidocr",
        preset="balanced*",
        size="~20 MB",
        speed="Fast (CPU)",
        languages="EN/JA/ZH + Latin",
        recommended=True,
        features="PP-OCRv5 mobile ONNX det+rec; fast CPU default, per-box diff weighting",
    ),
    OCRModelInfo(
        name=BEST_OCR_MODEL,
        backend="rapidocr",
        preset="best",
        size="~160 MB",
        speed="Medium (CPU)",
        languages="EN/JA/ZH + Latin",
        recommended=True,
        features="PP-OCRv5 server ONNX det+rec; higher accuracy on stylized text",
    ),
    OCRModelInfo(
        name=BEST_GPU_OCR_MODEL,
        backend="hayai",
        preset="best-gpu",
        size="~720 MB",
        speed="Fast (GPU)",
        languages="JA/ZH/KO/EN manga",
        recommended=True,
        features="RapidOCR server det + Hayai OCR v2.7 Supernova (vertical+horizontal manga)",
    ),
    OCRModelInfo(
        name="rapidocr-v6-small",
        backend="rapidocr",
        preset="-",
        size="~50 MB",
        speed="Fast (CPU)",
        languages="Multilingual",
        recommended=False,
        features="PP-OCRv6 multilingual small ONNX det+rec",
    ),
    OCRModelInfo(
        name="rapidocr-v6-medium",
        backend="rapidocr",
        preset="-",
        size="~120 MB",
        speed="Medium (CPU)",
        languages="Multilingual",
        recommended=False,
        features="PP-OCRv6 multilingual medium ONNX det+rec",
    ),
    OCRModelInfo(
        name="rapidocr-en",
        backend="rapidocr",
        preset="-",
        size="~18 MB",
        speed="Fast (CPU)",
        languages="EN / Latin",
        recommended=False,
        features="PP-OCRv5 mobile det + English-only rec (weak on CJK scripts)",
    ),
)

_CURATED_OCR_MAP: dict[str, OCRModelInfo] = {m.name: m for m in CURATED_OCR_MODELS}


def list_curated_ocr_models(*, full: bool = False) -> list[OCRModelInfo]:
    """Return curated OCR models (recommended subset by default, or full list)."""
    if full:
        return list(CURATED_OCR_MODELS)
    return [m for m in CURATED_OCR_MODELS if m.recommended]


def validate_ocr_model(model: str | None) -> str:
    """Validate and normalize `--ocr-model`."""
    norm = (model or DEFAULT_OCR_MODEL).strip().lower()
    if not norm:
        return DEFAULT_OCR_MODEL
    if norm not in _CURATED_OCR_MAP:
        choices = ", ".join(m.name for m in CURATED_OCR_MODELS)
        raise ValueError(f"Unsupported --ocr-model {model!r}. Expected one of: {choices}.")
    return norm


def has_rapidocr() -> bool:
    return (
        importlib.util.find_spec("rapidocr") is not None
        and importlib.util.find_spec("onnxruntime") is not None
    )


def has_hayai_deps() -> bool:
    return (
        has_rapidocr()
        and importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("safetensors") is not None
        and importlib.util.find_spec("tokenizers") is not None
        and importlib.util.find_spec("huggingface_hub") is not None
    )


def has_fasttext() -> bool:
    return importlib.util.find_spec("fasttext") is not None


def has_any_ocr() -> bool:
    return has_rapidocr()


def ocr_cache_dir() -> Path:
    """Writable cache directory for downloaded OCR / LID models (never /nix/store)."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    d = base / "imgdedup" / "ocr"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ocr_backend_status(
    ocr_model: str = DEFAULT_OCR_MODEL,
    device: str = "auto",
) -> tuple[bool, str]:
    """Check whether the requested OCR backend dependencies are installed."""
    try:
        model = validate_ocr_model(ocr_model)
    except ValueError as exc:
        return False, str(exc)

    info = _CURATED_OCR_MAP[model]
    if info.backend == "hayai":
        if not has_rapidocr():
            return (
                False,
                "RapidOCR/ONNX Runtime not installed (use `nix develop .#dl-cuda` or `.#dl`)",
            )
        if not has_hayai_deps():
            return (
                False,
                "Hayai OCR requires torch, safetensors, tokenizers, huggingface-hub "
                "(use `nix develop .#dl-cuda` or `.#dl`)",
            )
        from imgdedup.verify_dl import check_dl_device_available, dl_device_info, validate_dl_device

        req_dev = validate_dl_device(device)
        if req_dev not in ("auto", "cpu"):
            ok, reason = check_dl_device_available(req_dev)
            if not ok:
                return False, reason
            return True, f"hayai:{model}@{req_dev}"
        if req_dev == "cpu":
            return True, f"hayai:{model}@cpu"
        dev_type, dev_name = dl_device_info()
        label = f"{dev_type} ({dev_name})" if dev_name else dev_type
        return True, f"hayai:{model}@{label}"

    if not has_rapidocr():
        return (
            False,
            "RapidOCR not installed (use `nix develop .#ocr`, `.#dl`, or `.#dl-cuda`)",
        )
    lid_tag = "+fasttext" if has_fasttext() else "+builtin-lid"
    return True, f"rapidocr:{model}{lid_tag}"


# ---------------------------------------------------------------------------
# Unicode Script Analysis & Language Identification
# ---------------------------------------------------------------------------

def count_scripts(text: str) -> dict[str, int]:
    """Count meaningful script characters across major writing systems."""
    counts: dict[str, int] = {
        "hiragana": 0,
        "katakana": 0,
        "han": 0,
        "hangul": 0,
        "latin": 0,
        "cyrillic": 0,
        "arabic": 0,
        "thai": 0,
        "greek": 0,
    }
    for ch in text:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x309F:
            counts["hiragana"] += 1
        elif (0x30A0 <= cp <= 0x30FF) or (0xFF66 <= cp <= 0xFF9F):
            counts["katakana"] += 1
        elif (
            (0x4E00 <= cp <= 0x9FFF)
            or (0x3400 <= cp <= 0x4DBF)
            or (0xF900 <= cp <= 0xFAFF)
        ):
            counts["han"] += 1
        elif (
            (0xAC00 <= cp <= 0xD7AF)
            or (0x1100 <= cp <= 0x11FF)
            or (0x3130 <= cp <= 0x318F)
        ):
            counts["hangul"] += 1
        elif (
            (0x0041 <= cp <= 0x005A)
            or (0x0061 <= cp <= 0x007A)
            or (0x00C0 <= cp <= 0x024F and cp not in (0x00D7, 0x00F7))
        ):
            counts["latin"] += 1
        elif 0x0400 <= cp <= 0x04FF:
            counts["cyrillic"] += 1
        elif 0x0600 <= cp <= 0x06FF:
            counts["arabic"] += 1
        elif 0x0E00 <= cp <= 0x0E7F:
            counts["thai"] += 1
        elif 0x0370 <= cp <= 0x03FF:
            counts["greek"] += 1
    return {k: v for k, v in counts.items() if v > 0}


def detect_box_script(text: str) -> str:
    """Classify the dominant writing script of a single OCR box."""
    counts = count_scripts(text)
    if not counts:
        return ""
    kana = counts.get("hiragana", 0) + counts.get("katakana", 0)
    han = counts.get("han", 0)
    hangul = counts.get("hangul", 0)
    latin = counts.get("latin", 0)
    cyrillic = counts.get("cyrillic", 0)
    arabic = counts.get("arabic", 0)
    thai = counts.get("thai", 0)
    greek = counts.get("greek", 0)
    if kana > 0 and (kana + han) >= max(latin, hangul, cyrillic):
        return "japanese"
    best = max(
        (
            (hangul, "korean"),
            (han, "cjk"),
            (latin, "latin"),
            (cyrillic, "cyrillic"),
            (arabic, "arabic"),
            (thai, "thai"),
            (greek, "greek"),
        ),
        key=lambda kv: kv[0],
    )
    return best[1] if best[0] > 0 else ""


_RE_MULTI_SPACE = re.compile(r"\s+")
_RE_LATIN_REPEAT = re.compile(r"([a-z])\1{2,}")
_RE_LATIN_WORD = re.compile(r"[a-zA-Z\u00c0-\u024f]+(?:'[a-zA-Z]+)?")


def normalize_comic_text(text: str) -> str:
    """Normalize ALL-CAPS comic dialogue for robust Latin Language ID."""
    if not text:
        return ""
    # Replace newlines / fancy quotes / dashes with standard forms
    s = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u2014", " ").replace("\u2013", " ")
    s = s.lower()
    # Keep letters, apostrophes, and spaces
    words = _RE_LATIN_WORD.findall(s)
    cleaned: list[str] = []
    for w in words:
        w2 = _RE_LATIN_REPEAT.sub(r"\1", w)
        if len(w2) >= 2 or w2 in ("i", "a", "y", "o", "e"):
            cleaned.append(w2)
    return _RE_MULTI_SPACE.sub(" ", " ".join(cleaned)).strip()


# High-signal stopwords and function words for deterministic offline Latin LID & short-bubble boost
_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        {
            "the", "you", "your", "that", "this", "what", "with", "have", "from", "they",
            "them", "their", "will", "would", "could", "should", "there", "here", "where",
            "when", "just", "like", "know", "think", "want", "need", "going", "come", "back",
            "look", "really", "never", "always", "still", "only", "very", "much", "well",
            "about", "after", "before", "because", "maybe", "wait", "stop", "please", "sorry",
            "thank", "thanks", "hello", "right", "good", "yeah", "okay", "don't", "can't",
            "won't", "didn't", "isn't", "aren't", "wasn't", "it's", "i'm", "you're", "we're",
            "they're", "that's", "what's", "let's", "not", "but", "and", "for", "are", "was",
            "were", "been", "she", "his", "her", "our", "him", "who", "why", "how", "did",
            "does", "has", "had", "can", "all", "one", "out", "too", "now", "then", "hey",
            "huh", "whoa", "damn", "hell", "way", "time", "tell", "make", "take", "give",
            "something", "nothing", "anything", "everything", "someone", "everyone", "doing",
        }
    ),
    "es": frozenset(
        {
            "que", "los", "las", "por", "para", "con", "una", "uno", "pero", "como", "más",
            "mas", "está", "esta", "estoy", "esto", "eso", "muy", "aquí", "aqui", "todo",
            "nada", "hola", "gracias", "eres", "soy", "tengo", "tienes", "puede", "puedo",
            "quiero", "hacer", "porque", "quién", "quien", "dónde", "donde", "cuándo",
            "cuando", "también", "tambien", "siempre", "nunca", "ahora", "después", "antes",
            "espera", "vamos", "bien", "sí", "entonces", "algo", "alguien", "nadie", "solo",
            "sólo", "este", "estos", "esas", "del", "sus", "mis", "tus", "nos", "ellos",
        }
    ),
    "fr": frozenset(
        {
            "les", "des", "une", "est", "que", "qui", "pas", "dans", "pour", "avec", "mais",
            "vous", "nous", "elle", "c'est", "qu'est", "très", "tres", "bien", "oui", "merci",
            "bonjour", "suis", "sont", "être", "etre", "avoir", "faire", "tout", "rien",
            "plus", "aussi", "comme", "ici", "maintenant", "toujours", "jamais", "pourquoi",
            "comment", "quand", "où", "attends", "allez", "vraiment", "peux", "veux", "sais",
            "moi", "toi", "lui", "leur", "notre", "votre", "cette", "ces", "aux", "sur",
            "je", "tu", "il", "ne", "ce", "se", "du", "au",
        }
    ),
    "de": frozenset(
        {
            "der", "die", "das", "und", "ist", "nicht", "ich", "wir", "ihr", "sie", "ein",
            "eine", "einen", "einem", "mit", "auf", "für", "aber", "wie", "was", "warum",
            "hier", "jetzt", "noch", "schon", "sehr", "gut", "nein", "danke", "hallo", "bin",
            "bist", "hast", "haben", "sind", "war", "wird", "kann", "will", "muss", "soll",
            "auch", "nur", "mehr", "alles", "nichts", "etwas", "immer", "wieder", "warte",
            "bitte", "echt", "wirklich", "dich", "mich", "dir", "mir", "uns", "euch", "mein",
            "dein", "sein", "oder", "wenn", "weil", "dass", "den", "dem", "von", "zu", "zum",
        }
    ),
    "pt": frozenset(
        {
            "que", "não", "nao", "com", "uma", "para", "por", "mas", "como", "mais", "está",
            "estou", "isso", "isto", "muito", "aqui", "tudo", "nada", "olá", "obrigado",
            "você", "voce", "ele", "ela", "nós", "sim", "também", "tambem", "agora", "sempre",
            "nunca", "porque", "quem", "onde", "quando", "espera", "vamos", "bem", "fazer",
            "quero", "posso", "tenho", "tem", "são", "sao", "foi", "era", "meu", "minha",
            "seu", "sua", "dos", "das", "nos", "pelos", "pelas", "esse", "essa", "este",
        }
    ),
    "it": frozenset(
        {
            "che", "non", "per", "con", "una", "uno", "del", "della", "dei", "delle", "sono",
            "sei", "siamo", "come", "cosa", "perché", "perche", "dove", "quando", "chi",
            "qui", "ora", "sempre", "mai", "molto", "tutto", "niente", "nulla", "ciao",
            "grazie", "aspetta", "davvero", "bene", "anche", "solo", "ancora", "questo",
            "questa", "quello", "quella", "mio", "mia", "tuo", "tua", "suo", "sua", "gli",
            "nel", "nella", "sul", "sulla", "ma", "più", "piu", "può", "voglio", "posso",
        }
    ),
    "id": frozenset(
        {
            "yang", "dan", "tidak", "ini", "itu", "aku", "kamu", "kau", "dia", "kita", "kami",
            "mereka", "ada", "bisa", "mau", "akan", "sudah", "belum", "jangan", "apa",
            "kenapa", "bagaimana", "dengan", "untuk", "dari", "pada", "iya", "tak", "gak",
            "enggak", "tapi", "kalau", "karena", "juga", "saja", "aja", "lagi", "terus",
            "tunggu", "maaf", "terima", "kasih", "halo", "benar", "sungguh", "bukan", "jadi",
            "harus", "boleh", "tahu", "lihat", "pergi", "datang", "semua", "orang", "sini",
        }
    ),
}

_DIACRITIC_HINTS: tuple[tuple[str, str], ...] = (
    ("ñ", "es"),
    ("¿", "es"),
    ("¡", "es"),
    ("ß", "de"),
    ("ä", "de"),
    ("ö", "de"),
    ("ü", "de"),
    ("ã", "pt"),
    ("õ", "pt"),
    ("ç", "fr"),
)

_EN_CONTRACTION_RE = re.compile(r"\b(?:i'm|you're|we're|they're|it's|that's|what's|let's|[a-z]+n't|[a-z]+'ve|[a-z]+'ll|[a-z]+'d)\b")

_FASTTEXT_MODEL: Any = None
_FASTTEXT_ATTEMPTED: bool = False


def _load_fasttext_lid() -> Any | None:
    """Lazily load (and cache) Meta's ~917 KB `lid.176.ftz` model if fasttext is installed."""
    global _FASTTEXT_MODEL, _FASTTEXT_ATTEMPTED
    if _FASTTEXT_ATTEMPTED:
        return _FASTTEXT_MODEL
    _FASTTEXT_ATTEMPTED = True
    if not has_fasttext():
        return None

    lid_dir = ocr_cache_dir() / "lid"
    lid_dir.mkdir(parents=True, exist_ok=True)
    model_path = lid_dir / _FASTTEXT_LID_FILENAME

    if not model_path.is_file():
        tmp_path = lid_dir / f".{_FASTTEXT_LID_FILENAME}.tmp"
        try:
            req = urllib.request.Request(
                _FASTTEXT_LID_URL,
                headers={"User-Agent": "imgdedup/0.1"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp, tmp_path.open("wb") as fh:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
            if tmp_path.stat().st_size > 100_000:
                os.replace(tmp_path, model_path)
            else:
                tmp_path.unlink(missing_ok=True)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    try:
        import fasttext  # type: ignore[import-not-found]

        # Silence fasttext's noisy stderr load warning if available
        if hasattr(fasttext, "FastText") and hasattr(fasttext.FastText, "eprint"):
            fasttext.FastText.eprint = lambda *a, **kw: None
        _FASTTEXT_MODEL = fasttext.load_model(str(model_path))
    except Exception:
        _FASTTEXT_MODEL = None
    return _FASTTEXT_MODEL


def _heuristic_latin_lid(raw_text: str, normalized_text: str) -> dict[str, float]:
    """Deterministic zero-download Latin language scorer (EN vs ES/FR/DE/PT/IT/ID)."""
    words = normalized_text.split()
    if not words:
        return {}
    raw_low = raw_text.lower()
    scores: dict[str, float] = {lang: 0.0 for lang in _LATIN_STOPWORDS}

    for w in words:
        for lang, vocab in _LATIN_STOPWORDS.items():
            if w in vocab:
                scores[lang] += 1.0

    # English contractions are extremely high precision
    n_contr = len(_EN_CONTRACTION_RE.findall(raw_low))
    if n_contr:
        scores["en"] += 1.6 * n_contr

    # Diacritic hints
    for ch, lang in _DIACRITIC_HINTS:
        if ch in raw_low:
            scores[lang] += 1.2

    # Common English suffixes on longer words
    for w in words:
        if len(w) >= 5 and (w.endswith("ing") or w.endswith("tion") or w.endswith("ght")):
            scores["en"] += 0.45

    total = sum(scores.values())
    if total <= 0.0:
        return {}
    return {k: v / total for k, v in scores.items() if v > 0.0}


def identify_latin_language(
    raw_text: str,
    normalized_text: str,
    *,
    use_fasttext: bool = True,
) -> tuple[str, float, dict[str, float]]:
    """Identify a Latin-script language using FastText LID + comic-dialogue calibration."""
    words = normalized_text.split()
    n_letters = sum(len(w) for w in words)
    if n_letters < 4 or not words:
        return "unknown", 0.0, {}

    heur = _heuristic_latin_lid(raw_text, normalized_text)
    ft_scores: dict[str, float] = {}

    if use_fasttext:
        ft = _load_fasttext_lid()
        if ft is not None:
            try:
                # CRITICAL: pass list[str] (multilinePredict) to avoid fasttext's NumPy 2 copy=False bug!
                line = normalized_text.replace("\n", " ").strip()
                if line:
                    labels_list, probs_list = ft.predict([line], k=5)
                    if labels_list and probs_list:
                        for lbl, prob in zip(labels_list[0], probs_list[0]):
                            code = str(lbl).replace("__label__", "").strip().lower()
                            if code:
                                ft_scores[code] = float(prob)
            except Exception:
                ft_scores = {}

    # Blend FastText and comic stopword heuristic (helps short 2-5 word comic bubbles!)
    combined: dict[str, float] = {}
    if ft_scores and heur:
        # On short text (< 30 letters), weight comic heuristic higher; on longer text, trust FastText
        w_heur = 0.45 if n_letters < 30 else 0.20
        w_ft = 1.0 - w_heur
        all_langs = set(ft_scores) | set(heur)
        for lang in all_langs:
            combined[lang] = w_ft * ft_scores.get(lang, 0.0) + w_heur * heur.get(lang, 0.0)
    elif ft_scores:
        combined = dict(ft_scores)
    elif heur:
        combined = dict(heur)
    else:
        return "unknown", 0.0, {}

    # Normalize scores to sum <= 1.0
    total = sum(combined.values())
    if total <= 0.0:
        return "unknown", 0.0, {}
    ranked = sorted(((k, v / total) for k, v in combined.items()), key=lambda kv: -kv[1])
    top_lang, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    # Length-based confidence damping so a single tiny word ("OK", "AH") never gets 0.99 confidence
    if n_letters < 8 or len(words) < 2:
        length_cap = 0.62
    elif n_letters < 14:
        length_cap = 0.82
    else:
        length_cap = 0.99

    # Require reasonable margin when using heuristic-only mode
    if not ft_scores:
        # Check how many words matched the top language's stopwords
        hits = sum(1 for w in words if w in _LATIN_STOPWORDS.get(top_lang, frozenset()))
        if hits == 0 and top_score < 0.75:
            return "unknown", round(min(0.45, top_score), 4), dict(ranked[:5])
        margin = top_score - second_score
        conf = min(length_cap, 0.55 + 0.40 * top_score * min(1.0, (hits + 1) / 3.0) + 0.15 * margin)
    else:
        conf = min(length_cap, top_score)

    return top_lang, round(float(max(0.0, min(1.0, conf))), 4), {
        k: round(float(v), 4) for k, v in ranked[:5]
    }


def classify_boxes(
    boxes: Sequence[OCRBox],
    *,
    box_weights: Sequence[float] | None = None,
    min_box_conf: float = 0.30,
    use_fasttext: bool = True,
) -> tuple[str, float, bool, dict[str, float], dict[str, int], str, int, int]:
    """Classify language from OCR boxes (optionally weighted by diff-region overlap).

    Returns:
        `(detected_lang, lang_confidence, is_textless, lang_scores, script_counts,
          full_text, char_count, word_count)`
    """
    valid_entries: list[tuple[OCRBox, float]] = []
    for idx, b in enumerate(boxes):
        txt = (b.text or "").strip()
        if not txt or b.confidence < min_box_conf:
            continue
        w = float(box_weights[idx]) if box_weights is not None and idx < len(box_weights) else 1.0
        if w <= 0.0:
            continue
        valid_entries.append((b, w))

    if not valid_entries:
        # Distinguish completely clean images (0 boxes) from tiny low-conf marks
        is_clean = len(boxes) == 0 or all(len((b.text or "").strip()) <= 1 for b in boxes)
        if is_clean:
            return "none", 0.98 if len(boxes) == 0 else 0.85, True, {"none": 1.0}, {}, "", 0, 0
        return "unknown", 0.0, False, {}, {}, "", 0, 0

    full_text = "\n".join(b.text.strip() for b, _ in valid_entries)
    raw_scripts = count_scripts(full_text)
    total_raw_script_chars = sum(raw_scripts.values())
    word_count = len(re.findall(r"[A-Za-z\u00c0-\u024f0-9]+|[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+", full_text))

    # Negligible punctuation/single-character artifacts -> textless
    if total_raw_script_chars <= 1:
        return "none", 0.88, True, {"none": 0.88}, raw_scripts, full_text, total_raw_script_chars, word_count

    # Compute weighted script masses (so diff-overlapping boxes dominate in edited_text pairs!)
    w_scripts: dict[str, float] = {
        "hiragana": 0.0,
        "katakana": 0.0,
        "han": 0.0,
        "hangul": 0.0,
        "latin": 0.0,
        "cyrillic": 0.0,
        "arabic": 0.0,
        "thai": 0.0,
        "greek": 0.0,
    }
    weighted_latin_parts: list[str] = []
    weighted_cyrillic_parts: list[str] = []

    max_w = max(w for _, w in valid_entries)
    for b, w in valid_entries:
        sc = count_scripts(b.text)
        weight_factor = w * max(0.35, min(1.0, b.confidence))
        for k, v in sc.items():
            w_scripts[k] += float(v) * weight_factor
        # For LID text assembly, repeat high-weight diff boxes or drop low-weight background when diff boxes exist
        if sc.get("latin", 0) > 0:
            if max_w >= 0.8 and w < 0.25:
                # Only include low-weight background Latin if no strong diff Latin exists
                pass
            else:
                weighted_latin_parts.append(b.text.strip())
        if sc.get("cyrillic", 0) > 0:
            if not (max_w >= 0.8 and w < 0.25):
                weighted_cyrillic_parts.append(b.text.strip())

    # Fallback if filtering dropped all Latin parts (e.g. only background boxes had Latin)
    if not weighted_latin_parts and w_scripts["latin"] > 0:
        weighted_latin_parts = [b.text.strip() for b, _ in valid_entries if count_scripts(b.text).get("latin", 0) > 0]

    kana_w = w_scripts["hiragana"] + w_scripts["katakana"]
    han_w = w_scripts["han"]
    hangul_w = w_scripts["hangul"]
    latin_w = w_scripts["latin"]
    cyr_w = w_scripts["cyrillic"]
    arab_w = w_scripts["arabic"]
    thai_w = w_scripts["thai"]
    greek_w = w_scripts["greek"]
    total_w = sum(w_scripts.values())

    if total_w <= 0.0:
        return "none", 0.85, True, {"none": 0.85}, raw_scripts, full_text, total_raw_script_chars, word_count

    ja_share = (kana_w + han_w) / total_w if kana_w > 0 else 0.0
    zh_share = han_w / total_w if kana_w == 0 else 0.0
    ko_share = hangul_w / total_w
    latin_share = latin_w / total_w
    cyr_share = cyr_w / total_w
    arab_share = arab_w / total_w
    thai_share = thai_w / total_w
    greek_share = greek_w / total_w

    # Mixed check: substantial presence of two major scripts (e.g. bilingual page)
    cjk_all_w = kana_w + han_w + hangul_w
    cjk_raw = raw_scripts.get("hiragana", 0) + raw_scripts.get("katakana", 0) + raw_scripts.get("han", 0) + raw_scripts.get("hangul", 0)
    latin_raw = raw_scripts.get("latin", 0)
    if (
        latin_share >= 0.35
        and (cjk_all_w / total_w) >= 0.35
        and latin_raw >= 12
        and cjk_raw >= 6
    ):
        scores = {
            "latin": round(latin_share, 4),
            "ja" if kana_w > 0 else ("ko" if hangul_w > 0 else "zh"): round(cjk_all_w / total_w, 4),
        }
        return "mixed", round(min(latin_share, cjk_all_w / total_w), 4), False, scores, raw_scripts, full_text, total_raw_script_chars, word_count

    # Strong non-Latin scripts
    if kana_w > 0 and ja_share >= 0.50:
        # Japanese: Kana is an unambiguous Japanese signal!
        ja_chars = raw_scripts.get("hiragana", 0) + raw_scripts.get("katakana", 0) + raw_scripts.get("han", 0)
        conf = min(0.99, (0.78 if ja_chars >= 4 else 0.68) + 0.21 * ja_share)
        return "ja", round(conf, 4), False, {"ja": round(conf, 4)}, raw_scripts, full_text, total_raw_script_chars, word_count

    if ko_share >= 0.55:
        ko_chars = raw_scripts.get("hangul", 0)
        conf = min(0.99, (0.78 if ko_chars >= 4 else 0.68) + 0.21 * ko_share)
        return "ko", round(conf, 4), False, {"ko": round(conf, 4)}, raw_scripts, full_text, total_raw_script_chars, word_count

    if zh_share >= 0.55:
        han_chars = raw_scripts.get("han", 0)
        # Short 1-3 kanji-only bubbles could be Japanese kanji SFX; cap confidence below 0.75
        conf = min(0.96, 0.74 + 0.22 * zh_share) if han_chars >= 4 else min(0.70, 0.55 + 0.15 * zh_share)
        return "zh", round(conf, 4), False, {"zh": round(conf, 4)}, raw_scripts, full_text, total_raw_script_chars, word_count

    if cyr_share >= 0.60:
        cyr_text = " ".join(weighted_cyrillic_parts)
        lang_code = "ru"
        conf = min(0.95, 0.72 + 0.22 * cyr_share)
        if use_fasttext and cyr_text.strip():
            ft = _load_fasttext_lid()
            if ft is not None:
                try:
                    lbls, probs = ft.predict([cyr_text.replace("\n", " ").strip()], k=3)
                    if lbls and lbls[0]:
                        lang_code = str(lbls[0][0]).replace("__label__", "").lower() or "ru"
                        conf = min(0.99, float(probs[0][0]))
                except Exception:
                    pass
        return lang_code, round(conf, 4), False, {lang_code: round(conf, 4)}, raw_scripts, full_text, total_raw_script_chars, word_count

    if arab_share >= 0.60:
        conf = min(0.96, 0.75 + 0.20 * arab_share)
        return "ar", round(conf, 4), False, {"ar": round(conf, 4)}, raw_scripts, full_text, total_raw_script_chars, word_count

    if thai_share >= 0.60:
        conf = min(0.96, 0.75 + 0.20 * thai_share)
        return "th", round(conf, 4), False, {"th": round(conf, 4)}, raw_scripts, full_text, total_raw_script_chars, word_count

    if greek_share >= 0.60:
        conf = min(0.96, 0.75 + 0.20 * greek_share)
        return "el", round(conf, 4), False, {"el": round(conf, 4)}, raw_scripts, full_text, total_raw_script_chars, word_count

    if latin_share >= 0.50:
        raw_latin = " ".join(weighted_latin_parts)
        norm_latin = normalize_comic_text(raw_latin)
        lang, conf, scores = identify_latin_language(
            raw_latin, norm_latin, use_fasttext=use_fasttext
        )
        # Discount confidence slightly if Latin wasn't nearly 100% of script mass
        adj_conf = round(conf * min(1.0, latin_share / 0.85), 4)
        return lang, adj_conf, False, scores, raw_scripts, full_text, total_raw_script_chars, word_count

    return "unknown", 0.0, False, {}, raw_scripts, full_text, total_raw_script_chars, word_count


# ---------------------------------------------------------------------------
# OCR Box Helpers & Unified OCREngine
# ---------------------------------------------------------------------------

def _quad_to_norm_bbox(quad: Any, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    pts = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    x1 = float(np.clip(pts[:, 0].min() / max(img_w, 1), 0.0, 1.0))
    y1 = float(np.clip(pts[:, 1].min() / max(img_h, 1), 0.0, 1.0))
    x2 = float(np.clip(pts[:, 0].max() / max(img_w, 1), 0.0, 1.0))
    y2 = float(np.clip(pts[:, 1].max() / max(img_h, 1), 0.0, 1.0))
    return (x1, y1, x2, y2)


def _crop_padded_box(
    rgb: np.ndarray,
    quad: Any,
    *,
    pad_frac: float = 0.06,
) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    h, w = rgb.shape[:2]
    pts = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    x1 = int(np.floor(pts[:, 0].min()))
    y1 = int(np.floor(pts[:, 1].min()))
    x2 = int(np.ceil(pts[:, 0].max()))
    y2 = int(np.ceil(pts[:, 1].max()))
    bw = x2 - x1
    bh = y2 - y1
    if bw < 6 or bh < 6 or (bw * bh) < 60:
        return None
    px = max(3, min(16, int(round(bw * pad_frac))))
    py = max(3, min(16, int(round(bh * pad_frac))))
    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(w, x2 + px)
    cy2 = min(h, y2 + py)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    norm_bbox = (
        float(cx1) / max(w, 1),
        float(cy1) / max(h, 1),
        float(cx2) / max(w, 1),
        float(cy2) / max(h, 1),
    )
    return rgb[cy1:cy2, cx1:cx2], norm_bbox


def _nms_bboxes(
    items: list[tuple[np.ndarray, tuple[float, float, float, float]]],
    iou_thresh: float = 0.75,
) -> list[tuple[np.ndarray, tuple[float, float, float, float]]]:
    """Deduplicate heavily overlapping detector boxes (keeps larger box)."""
    if len(items) <= 1:
        return items

    def area(b: tuple[float, float, float, float]) -> float:
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    order = sorted(range(len(items)), key=lambda i: -area(items[i][1]))
    kept: list[int] = []
    for idx in order:
        b1 = items[idx][1]
        a1 = area(b1)
        dup = False
        for k in kept:
            b2 = items[k][1]
            ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = a1 + area(b2) - inter
            if union > 0 and (inter / union) >= iou_thresh:
                dup = True
                break
        if not dup:
            kept.append(idx)
    # Restore reading-friendly top-to-bottom order
    kept.sort(key=lambda i: (items[i][1][1], items[i][1][0]))
    return [items[i] for i in kept]


class OCREngine:
    """Unified lazy-loaded OCR engine supporting RapidOCR profiles and Hayai OCR v2.7."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_OCR_MODEL,
        device: str = "auto",
        use_fasttext: bool = True,
    ) -> None:
        self.model = validate_ocr_model(model)
        self.requested_device = device
        self.use_fasttext = use_fasttext
        self._info = _CURATED_OCR_MAP[self.model]
        self._rapid: Any = None
        self._hayai: Any = None
        self._load_error: str | None = None
        self.resolved_device: str = "cpu"
        self.backend_id: str = ""

    @property
    def display_backend(self) -> str:
        if not self.backend_id:
            return ""
        if self._info.backend == "hayai":
            return f"hayai:{self.model}@{self.resolved_device}"
        return f"rapidocr:{self.model}@cpu"

    def _rapidocr_params(self, *, det_only: bool = False) -> dict[str, Any]:
        from rapidocr import EngineType, LangCls, LangDet, LangRec, ModelType, OCRVersion  # type: ignore[import-not-found]

        model_dir = str(ocr_cache_dir() / "rapidocr")
        params: dict[str, Any] = {
            "Global.model_root_dir": model_dir,
            "Global.log_level": "warning",
            "Global.use_det": True,
            "Global.use_cls": False,
            "Global.use_rec": not det_only,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Cls.engine_type": EngineType.ONNXRUNTIME,
            "Cls.ocr_version": OCRVersion.PPOCRV4,
            "Cls.lang_type": LangCls.CH,
            "Cls.model_type": ModelType.MOBILE,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
        }

        if self.model == "rapidocr-mobile":
            params.update(
                {
                    "Det.ocr_version": OCRVersion.PPOCRV5,
                    "Det.lang_type": LangDet.CH,
                    "Det.model_type": ModelType.MOBILE,
                    "Rec.ocr_version": OCRVersion.PPOCRV5,
                    "Rec.lang_type": LangRec.CH,
                    "Rec.model_type": ModelType.MOBILE,
                }
            )
        elif self.model == "rapidocr-server":
            params.update(
                {
                    "Det.ocr_version": OCRVersion.PPOCRV5,
                    "Det.lang_type": LangDet.CH,
                    "Det.model_type": ModelType.SERVER,
                    "Rec.ocr_version": OCRVersion.PPOCRV5,
                    "Rec.lang_type": LangRec.CH,
                    "Rec.model_type": ModelType.SERVER,
                }
            )
        elif self.model == "hayai-v2.7":
            # Hayai only uses RapidOCR's server text detector; keep unused Rec lightweight (mobile)
            params.update(
                {
                    "Det.ocr_version": OCRVersion.PPOCRV5,
                    "Det.lang_type": LangDet.CH,
                    "Det.model_type": ModelType.SERVER,
                    "Rec.ocr_version": OCRVersion.PPOCRV5,
                    "Rec.lang_type": LangRec.CH,
                    "Rec.model_type": ModelType.MOBILE,
                }
            )
        elif self.model == "rapidocr-v6-small":
            params.update(
                {
                    "Det.ocr_version": OCRVersion.PPOCRV6,
                    "Det.lang_type": LangDet.CH,
                    "Det.model_type": ModelType.SMALL,
                    "Rec.ocr_version": OCRVersion.PPOCRV6,
                    "Rec.lang_type": LangRec.CH,
                    "Rec.model_type": ModelType.SMALL,
                }
            )
        elif self.model == "rapidocr-v6-medium":
            params.update(
                {
                    "Det.ocr_version": OCRVersion.PPOCRV6,
                    "Det.lang_type": LangDet.CH,
                    "Det.model_type": ModelType.MEDIUM,
                    "Rec.ocr_version": OCRVersion.PPOCRV6,
                    "Rec.lang_type": LangRec.CH,
                    "Rec.model_type": ModelType.MEDIUM,
                }
            )
        elif self.model == "rapidocr-en":
            params.update(
                {
                    "Det.ocr_version": OCRVersion.PPOCRV5,
                    "Det.lang_type": LangDet.CH,
                    "Det.model_type": ModelType.MOBILE,
                    "Rec.ocr_version": OCRVersion.PPOCRV5,
                    "Rec.lang_type": LangRec.EN,
                    "Rec.model_type": ModelType.MOBILE,
                }
            )
        return params

    def load(self) -> None:
        if self._rapid is not None and (self._info.backend != "hayai" or self._hayai is not None):
            return
        if self._load_error is not None:
            raise RuntimeError(self._load_error)

        try:
            from rapidocr import RapidOCR  # type: ignore[import-not-found]

            is_hayai = self._info.backend == "hayai"
            rapid_params = self._rapidocr_params(det_only=is_hayai)
            _ensure_rapidocr_models(rapid_params)
            self._rapid = RapidOCR(params=rapid_params)

            if is_hayai:
                from imgdedup.hayai_ocr import HayaiOcrRecognizer

                rec = HayaiOcrRecognizer(device=self.requested_device)
                rec.load()
                self._hayai = rec
                self.resolved_device = rec.resolved_device
                self.backend_id = f"hayai:{self.model}"
            else:
                self.resolved_device = "cpu"
                self.backend_id = f"rapidocr:{self.model}"
        except Exception as exc:
            self._load_error = f"OCR backend '{self.model}' failed to initialize: {exc}"
            raise RuntimeError(self._load_error) from exc

    def unload(self) -> None:
        """Release OCR model memory (including GPU VRAM if Hayai was loaded)."""
        if self._hayai is not None:
            try:
                self._hayai.unload()
            except Exception:
                pass
        self._hayai = None
        self._rapid = None

    def extract_boxes_from_rgb(self, rgb: np.ndarray) -> list[OCRBox]:
        """Run text detection + recognition on an RGB numpy array."""
        self.load()
        assert self._rapid is not None

        h, w = rgb.shape[:2]
        # RapidOCR expects BGR (OpenCV convention)
        bgr = rgb[:, :, ::-1].copy()

        if self._info.backend == "hayai":
            assert self._hayai is not None
            det_out = self._rapid(bgr, use_det=True, use_cls=False, use_rec=False)
            raw_quads = getattr(det_out, "boxes", None)
            if raw_quads is None or len(raw_quads) == 0:
                return []

            crop_items: list[tuple[np.ndarray, tuple[float, float, float, float]]] = []
            for quad in raw_quads:
                cropped = _crop_padded_box(rgb, quad)
                if cropped is not None:
                    crop_items.append(cropped)
            crop_items = _nms_bboxes(crop_items)
            if not crop_items:
                return []

            recognized = self._hayai.recognize_crops([c for c, _ in crop_items])
            boxes: list[OCRBox] = []
            for (_, norm_bbox), (txt, conf) in zip(crop_items, recognized):
                clean = txt.strip()
                if not clean:
                    continue
                boxes.append(
                    OCRBox(
                        bbox=norm_bbox,
                        text=clean,
                        confidence=float(conf),
                        script=detect_box_script(clean),
                    )
                )
            return boxes

        # RapidOCR end-to-end (det + rec)
        out = self._rapid(bgr, use_det=True, use_cls=False, use_rec=True)
        raw_boxes = getattr(out, "boxes", None)
        raw_txts = getattr(out, "txts", None)
        raw_scores = getattr(out, "scores", None)
        if raw_boxes is None or raw_txts is None or len(raw_txts) == 0:
            return []

        scores_iter = raw_scores if raw_scores is not None else [1.0] * len(raw_txts)
        boxes = []
        for quad, txt, sc in zip(raw_boxes, raw_txts, scores_iter):
            clean = str(txt or "").strip()
            if not clean:
                continue
            boxes.append(
                OCRBox(
                    bbox=_quad_to_norm_bbox(quad, w, h),
                    text=clean,
                    confidence=float(sc),
                    script=detect_box_script(clean),
                )
            )
        return boxes

    def analyze_image(self, path: Path | str, *, image_id: int | None = None) -> OCRResult:
        """Load an image safely, run OCR + Language ID, and return an `OCRResult`."""
        self.load()
        rgb, _, _, _ = load_image_rgb(path, max_dim=2048)
        boxes = self.extract_boxes_from_rgb(rgb)
        (
            detected_lang,
            lang_conf,
            is_textless,
            lang_scores,
            script_counts,
            full_text,
            char_count,
            word_count,
        ) = classify_boxes(boxes, use_fasttext=self.use_fasttext)
        return OCRResult(
            image_id=image_id,
            backend_id=self.backend_id,
            detected_lang=detected_lang,
            lang_confidence=lang_conf,
            is_textless=is_textless,
            full_text=full_text,
            boxes=boxes,
            lang_scores=lang_scores,
            script_counts=script_counts,
            text_box_count=len(boxes),
            char_count=char_count,
            word_count=word_count,
            updated_at=time.time(),
        )
