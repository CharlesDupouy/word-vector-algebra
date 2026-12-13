"""Export a compact int8-quantized GloVe bundle for static GitHub Pages hosting."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from embeddings import VECTOR_DIM, WordEmbeddingEngine

DEFAULT_TOP_K_WORDS = 50_000
DOCS_ASSETS_DIR = Path(__file__).resolve().parent / "docs" / "assets"


def export_static_bundle(
    top_n: int = DEFAULT_TOP_K_WORDS,
    out_dir: Path = DOCS_ASSETS_DIR,
) -> tuple[Path, Path]:
    """Export top_n unit-normalized vectors as an int8 binary pack + JSON vocab."""
    engine = WordEmbeddingEngine()
    engine.load()

    count = min(top_n, len(engine.words))
    words = engine.words[:count]
    vectors = engine.vectors[:count].astype(np.float32)

    scales = np.max(np.abs(vectors), axis=1).astype(np.float32)
    safe_scales = np.where(scales > 1e-12, scales, 1.0).astype(np.float32)
    quantized = np.round(vectors / safe_scales[:, None] * 127.0).clip(-127, 127).astype(np.int8)

    out_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = out_dir / "vocab-50k.json"
    bin_path = out_dir / "glove100-50k-int8.bin"

    with vocab_path.open("w", encoding="utf-8") as f:
        json.dump(words, f, separators=(",", ":"))

    header = struct.pack("<4sII", b"GLV1", count, VECTOR_DIM)
    with bin_path.open("wb") as f:
        f.write(header)
        f.write(scales.tobytes(order="C"))
        f.write(quantized.tobytes(order="C"))

    return vocab_path, bin_path


if __name__ == "__main__":
    vp, bp = export_static_bundle()
    print(f"Wrote {vp} ({vp.stat().st_size:,} bytes)")
    print(f"Wrote {bp} ({bp.stat().st_size:,} bytes)")
