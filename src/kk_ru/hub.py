"""Build a self-contained inference bundle without optimizer or training data."""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file

from .config import Config
from .model import build_model, count_params
from .tokenizer import load_tokenizer, validate_vocab

MODEL_NAME = "Audar-202M-KK-RU"
INFERENCE_FILES = (
    "__init__.py", "config.py", "model.py", "tokenizer.py",
    "generation.py", "inference.py", "utils.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def comparison_markdown(comparison: dict) -> str:
    lines = [
        "| Model | Parameters | BLEU ↑ | chrF ↑ | chrF++ ↑ | TER ↓ | COMET ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(comparison["results"], key=lambda item: item["bleu"], reverse=True):
        name = row["model"]
        if row["source"] == "published":
            name += "†"
        if row["model"] == MODEL_NAME:
            name = f"**{name}**"
        scores = [f"{row[key]:.2f}" if key in row else "—"
                  for key in ("bleu", "chrf", "chrf++", "ter", "comet")]
        if row.get("comet_source") == "published":
            scores[-1] += "†"
        lines.append("| " + " | ".join([name, row["parameters"], *scores]) + " |")
    return "\n".join(lines)


def export_bundle(cfg: Config, checkpoint: Path, output: Path) -> dict:
    """Export FP32 weights and the exact architecture used to load them."""
    output.mkdir(parents=True, exist_ok=False)
    tokenizer = load_tokenizer(cfg.tokenizer.sp_model, max_len=cfg.model.max_len)
    validate_vocab(tokenizer, cfg.model.vocab)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model(cfg.model)
    model.load_state_dict(state, strict=True)
    state = {key: tensor.detach().cpu().contiguous() for key, tensor in model.state_dict().items()}
    save_file(state, str(output / "model.safetensors"), metadata={"format": "pt"})
    config = {
        "format_version": 1,
        "model_name": MODEL_NAME,
        "architecture": asdict(cfg.model),
        "parameters": count_params(model),
        "dtype": "float32",
        "source_language": "kk",
        "target_language": "ru",
    }
    write_json(output / "config.json", config)
    write_json(output / "generation_config.json", asdict(cfg.gen))
    shutil.copyfile(cfg.tokenizer.sp_model, output / "tokenizer.model")
    package = output / "kk_ru"
    package.mkdir()
    for name in INFERENCE_FILES:
        shutil.copyfile(Path(__file__).with_name(name), package / name)
    return config
