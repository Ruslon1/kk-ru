"""Prepare Audar for Hugging Face and optionally upload to a private model repo."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import subprocess
from pathlib import Path

from huggingface_hub import HfApi

from kk_ru.config import load_config
from kk_ru.hub import MODEL_NAME, comparison_markdown, export_bundle, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/p0/best/model.pt"))
    parser.add_argument("--config", type=Path, default=Path("configs/p0.yaml"))
    parser.add_argument("--output", type=Path, default=Path("dist/Audar-202M-KK-RU"))
    parser.add_argument("--repo-id", required=True, help="Hugging Face namespace/model-name")
    parser.add_argument("--upload", action="store_true", help="create/use a private repository and upload")
    args = parser.parse_args()
    cfg = load_config(args.config)
    checkpoint_hash = sha256(args.checkpoint)
    evidence = ROOT / "docs/p0-report/evidence"
    tokenizer_report = json.loads((evidence / "tokenizer.json").read_text())
    if sha256(Path(cfg.tokenizer.sp_model)) != tokenizer_report["sha256"]:
        raise ValueError("Tokenizer does not match the verified evaluation")
    evaluations = {}
    for split in ("dev", "devtest"):
        report = json.loads((evidence / f"p0-{split}.json").read_text())
        if report["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(f"{split} results do not describe this checkpoint")
        evaluations[split] = report

    config = export_bundle(cfg, args.checkpoint, args.output)
    if config["parameters"] != evaluations["devtest"]["parameters"]:
        raise ValueError("Parameter count differs from the evaluation report")
    shutil.copyfile(ROOT / "docs/huggingface/translate.py", args.output / "translate.py")
    shutil.copyfile(args.config, args.output / "current_training_recipe.yaml")
    (args.output / "evaluation").mkdir()
    for split, report in evaluations.items():
        write_json(args.output / "evaluation" / f"flores-plus-{split}.json", report)
    comparison = json.loads((ROOT / "docs/huggingface/benchmark-results.json").read_text())
    write_json(args.output / "evaluation/comparison.json", comparison)
    card = (ROOT / "docs/huggingface/model-card.md").read_text()
    card = card.replace("{{REPO_ID}}", args.repo_id).replace(
        "{{BENCHMARK_TABLE}}", comparison_markdown(comparison)
    )
    (args.output / "README.md").write_text(card)
    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "sentencepiece", "PyYAML", "safetensors", "huggingface_hub")
    }
    (args.output / "requirements.txt").write_text(
        "".join(f"{name}=={version}\n" for name, version in versions.items())
    )
    provenance = {
        "model_name": MODEL_NAME,
        "previous_experiment_name": "P0",
        "checkpoint_step": json.loads(args.checkpoint.with_name("meta.json").read_text())["step"],
        "original_checkpoint_sha256": checkpoint_hash,
        "source_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)),
        "export": "FP32 state_dict to safetensors, strict load; no quantization or further training",
        "versions": versions,
        "training_recipe_note": "Current defaults, not verified historical settings for both training stages",
    }
    write_json(args.output / "provenance.json", provenance)
    hashes = {
        str(path.relative_to(args.output)): sha256(path)
        for path in sorted(args.output.rglob("*")) if path.is_file()
    }
    write_json(args.output / "manifest.json", {"sha256": hashes})
    print(f"Prepared {len(hashes)} files at {args.output}")
    if args.upload:
        api = HfApi()
        api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
        if not api.model_info(args.repo_id).private:
            raise ValueError("Refusing to upload: the destination repository is public")
        commit = api.upload_folder(
            repo_id=args.repo_id, repo_type="model", folder_path=args.output,
            allow_patterns=list(hashes) + ["manifest.json"],
            commit_message=f"Publish {MODEL_NAME} with verified FLORES+ results",
        )
        if not api.model_info(args.repo_id).private:
            raise RuntimeError("Repository privacy verification failed")
        print(f"Uploaded private model: https://huggingface.co/{args.repo_id}")
        print(f"Revision: {commit.oid}")


if __name__ == "__main__":
    main()
