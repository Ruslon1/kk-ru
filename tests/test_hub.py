"""Exercise real Audar exports, weight loading and decoding without network access."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest
import sentencepiece as spm
import torch

from kk_ru.config import load_config
from kk_ru.generation import translate
from kk_ru.hub import export_bundle
from kk_ru.inference import AudarTranslator
from kk_ru.model import build_model, count_params
from kk_ru.tokenizer import load_tokenizer


@pytest.fixture
def bundle(tmp_path):
    corpus = tmp_path / "sentences.txt"
    corpus.write_text("Мен Алматыда тұрамын.\nЯ живу в Алматы.\nБұл қазақ мәтіні.\nЭто русский текст.\n")
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(tmp_path / "tokenizer"),
        vocab_size=64, hard_vocab_limit=False, pad_id=3, minloglevel=2,
    )
    tokenizer = load_tokenizer(str(tmp_path / "tokenizer.model"), max_len=32)
    cfg = load_config("configs/p0.yaml")
    cfg.model = replace(
        cfg.model, vocab=tokenizer.vocab_size, d_model=16, n_heads=2,
        head_dim=8, n_kv_heads_encoder=2, n_kv_heads_decoder_self=1,
        n_kv_heads_cross=2, n_encoder_layers=1, n_decoder_layers=1,
        ffn_hidden=32, max_len=32, dropout=0,
    )
    cfg.tokenizer = replace(cfg.tokenizer, sp_model=tokenizer.sp_model_path, vocab_size=tokenizer.vocab_size)
    cfg.gen = replace(cfg.gen, beam=2, max_len=8)
    torch.manual_seed(42)
    original = build_model(cfg.model).eval()
    checkpoint = tmp_path / "model.pt"
    torch.save(original.state_dict(), checkpoint)
    output = tmp_path / "bundle"
    export_bundle(cfg, checkpoint, output)
    return output, original, tokenizer


def test_export_roundtrip_preserves_weights_and_decoding(bundle):
    output, original, tokenizer = bundle
    loaded = AudarTranslator.from_pretrained(output, device="cpu")
    assert count_params(loaded.model) == count_params(original)
    for name, tensor in original.state_dict().items():
        assert torch.equal(tensor, loaded.model.state_dict()[name]), name
    sources = ["Мен Алматыда тұрамын.", "Бұл қазақ мәтіні."]
    expected = translate(original, tokenizer, sources, torch.device("cpu"),
                         beam=2, max_len=8, source_max_len=32, batch_size=2)
    assert loaded.translate(sources, batch_size=2) == expected
    assert loaded.translate([]) == []
    assert (output / "kk_ru/generation.py").is_file()
    assert not (output / "kk_ru/train.py").exists()


def test_inference_rejects_inputs_instead_of_truncating(bundle):
    output, _, _ = bundle
    loaded = AudarTranslator.from_pretrained(output, device="cpu")
    with pytest.raises(TypeError, match="list"):
        loaded.translate("Мен Алматыда тұрамын.")
    with pytest.raises(ValueError, match="empty"):
        loaded.translate([" "])
    with pytest.raises(ValueError, match="limit is 32"):
        loaded.translate(["Мен " * 100])
    with pytest.raises(ValueError, match="positive"):
        loaded.translate(["Мен"], batch_size=0)


def test_inference_rejects_mismatched_architecture_metadata(bundle):
    output, _, _ = bundle
    config_path = output / "config.json"
    config = json.loads(config_path.read_text())
    config["parameters"] += 1
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="parameter count"):
        AudarTranslator.from_pretrained(output, device="cpu")


def test_export_refuses_to_overwrite_a_bundle(bundle):
    output, _, _ = bundle
    with pytest.raises(FileExistsError):
        export_bundle(load_config("configs/p0.yaml"), output / "unused.pt", output)
