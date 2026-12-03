"""Load and translate with a local or Hugging Face Audar model bundle."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from .config import ModelConfig
from .generation import translate
from .model import build_model, count_params
from .tokenizer import load_tokenizer, validate_vocab
from .utils import get_device


class AudarTranslator:
    def __init__(self, model, tokenizer, generation: dict, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.generation = generation
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path,
        *,
        revision: str = "main",
        device: str | None = None,
    ) -> AudarTranslator:
        root = Path(model_id_or_path)
        if not root.is_dir():
            root = Path(snapshot_download(
                str(model_id_or_path), revision=revision,
                allow_patterns=["config.json", "generation_config.json", "model.safetensors", "tokenizer.model"],
            ))
        config = json.loads((root / "config.json").read_text())
        if config["format_version"] != 1:
            raise ValueError(f"Unsupported Audar bundle version: {config['format_version']}")
        model_config = ModelConfig(**config["architecture"])
        tokenizer = load_tokenizer(str(root / "tokenizer.model"), max_len=model_config.max_len)
        validate_vocab(tokenizer, model_config.vocab)
        model = build_model(model_config)
        model.load_state_dict(load_file(str(root / "model.safetensors")), strict=True)
        if count_params(model) != config["parameters"]:
            raise ValueError("Model parameter count does not match config.json")
        generation = json.loads((root / "generation_config.json").read_text())
        if generation["beam"] <= 0 or not 0 < generation["max_len"] <= model_config.max_len:
            raise ValueError("Invalid generation settings in model bundle")
        target_device = torch.device(device) if device is not None else get_device()
        return cls(model.to(target_device).eval(), tokenizer, generation, target_device)

    def translate(self, texts: list[str], *, batch_size: int = 16) -> list[str]:
        if isinstance(texts, str):
            raise TypeError("Pass a list of Kazakh sentences, for example [text]")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        for index, text in enumerate(texts):
            if not text.strip():
                raise ValueError(f"Input {index} is empty")
            length = len(self.tokenizer.encode(text, add_bos=True))
            if length > self.tokenizer.max_len:
                raise ValueError(
                    f"Input {index} has {length} tokens; the limit is {self.tokenizer.max_len}. "
                    "Split long text into sentences before translating."
                )
        return translate(
            self.model, self.tokenizer, texts, self.device,
            beam=self.generation["beam"], max_len=self.generation["max_len"],
            source_max_len=self.tokenizer.max_len, batch_size=batch_size,
        )
