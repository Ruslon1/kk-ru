from __future__ import annotations

import argparse
import json
import urllib.error
from pathlib import Path

import torch

from .config import load_config
from .data import iter_pairs
from .generation import beam_search, translate
from .metrics import compute_lexical_metrics
from .model import build_model
from .tokenizer import load_tokenizer, validate_vocab
from .utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate KK→RU model on FLORES+.")
    parser.add_argument("--config", type=str, default="configs/p0.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="path to model checkpoint")
    parser.add_argument("--split", type=str, default="devtest", choices=["dev", "devtest"])
    parser.add_argument("--opts", nargs="*", default=None)
    parser.add_argument("--comet-checkpoint", default=None)
    parser.add_argument("--spbleu", action="store_true", help="compute FLORES spBLEU; may download a tokenizer")
    return parser.parse_args()


def compute_metrics(
    hypotheses: list[str],
    references: list[str],
    sources: list[str] | None = None,
    comet_checkpoint: str | None = None,
    compute_spbleu: bool = False,
) -> dict:
    import sacrebleu

    metrics = compute_lexical_metrics(hypotheses, references)
    if compute_spbleu:
        try:
            metrics["spbleu"] = sacrebleu.corpus_bleu(
                hypotheses, [references], tokenize="flores200"
            ).score
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            print(f"warning: spBLEU skipped because FLORES tokenizer is unavailable: {error}")
    if comet_checkpoint is not None:
        if sources is None:
            raise ValueError("COMET requires source sentences")
        from comet import load_from_checkpoint

        comet_model = load_from_checkpoint(comet_checkpoint)
        data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(sources, hypotheses, references)]
        metrics["comet"] = comet_model.predict(
            data, batch_size=8, gpus=int(torch.cuda.is_available())
        )["system_score"]
    return metrics


def evaluate(
    cfg, tokenizer, model, split: str, device: torch.device,
    write: bool = False, comet_checkpoint: str | None = None,
    compute_spbleu: bool = False,
) -> dict:
    paths = {"dev": cfg.data.eval_dev, "devtest": cfg.data.eval_test}
    path = paths[split]
    sources, references = [], []
    for kk, ru in iter_pairs(path):
        sources.append(kk)
        references.append(ru)
    hypotheses = translate(
        model,
        tokenizer,
        sources,
        device,
        cfg.gen.beam,
        cfg.gen.max_len,
        source_max_len=cfg.model.max_len,
    )
    metrics = compute_metrics(
        hypotheses, references, sources, comet_checkpoint, compute_spbleu
    )
    if write:
        out = Path(cfg.paths.reports) / f"{split}.hyp.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(hypotheses), encoding="utf-8")
        (out.parent / f"{split}.metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
    return metrics


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, overrides=args.opts)
    device = get_device()

    tokenizer = load_tokenizer(cfg.tokenizer.sp_model, max_len=cfg.model.max_len)
    validate_vocab(tokenizer, cfg.model.vocab)
    model = build_model(cfg.model)
    checkpoint = Path(args.checkpoint)
    state_path = checkpoint / "model.pt" if checkpoint.is_dir() else checkpoint
    state = torch.load(state_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)

    metrics = evaluate(
        cfg, tokenizer, model, args.split, device,
        write=True, comet_checkpoint=args.comet_checkpoint,
        compute_spbleu=args.spbleu,
    )
    for name, value in metrics.items():
        print(f"{name}: {value:.2f}")


if __name__ == "__main__":
    main()
