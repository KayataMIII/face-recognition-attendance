"""Mengunduh model ONNX (YuNet + SFace) dari OpenCV Zoo bila belum ada."""
import urllib.request
from pathlib import Path

from . import config


def _is_valid(path: Path) -> bool:
    return path.exists() and path.stat().st_size >= config.MIN_MODEL_BYTES


def manual_instructions() -> str:
    lines = ["Unduh manual lalu simpan ke folder 'models/':"]
    for path, url in config.MODEL_URLS.items():
        lines.append(f"  - {url}\n    -> {path}")
    return "\n".join(lines)


def ensure_models() -> None:
    """Pastikan kedua model ada. Melempar RuntimeError dengan petunjuk jika gagal."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for path, url in config.MODEL_URLS.items():
        if _is_valid(path):
            continue
        print(f"[INFO] Mengunduh model: {path.name} ...")
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as exc:  # jaringan, DNS, proxy, dll.
            raise RuntimeError(f"Gagal mengunduh {path.name}: {exc}\n{manual_instructions()}") from exc
        if not _is_valid(path):
            path.unlink(missing_ok=True)
            raise RuntimeError(
                f"File {path.name} yang terunduh tidak valid (terlalu kecil).\n{manual_instructions()}"
            )
    print("[INFO] Model siap.")
