---
language:
  - kk
  - ru
pipeline_tag: translation
library_name: pytorch
tags:
  - audar
  - kazakh
  - russian
  - encoder-decoder
  - translation
  - trained-from-scratch
  - synthetic-data
model-index:
  - name: Audar-202M-KK-RU
    results:
      - task:
          type: translation
          name: Kazakh-to-Russian translation
        dataset:
          type: openlanguagedata/flores_plus
          name: FLORES+ kk-ru
          split: devtest
        metrics:
          - type: bleu
            name: BLEU (SacreBLEU 2.6.0, 13a)
            value: 20.135800477966736
          - type: chrf
            name: chrF
            value: 49.55315993200209
          - type: chrf
            name: chrF++ (word_order=2)
            value: 46.48068353950448
          - type: ter
            name: TER
            value: 69.8448232002035
---

# Audar-202M-KK-RU

**Audar** is a compact Kazakh-to-Russian translation model with
**202,016,256 parameters**, trained from random initialization by
**Ruslan Rakhimov (KBTU)**. The name comes from the Kazakh word *аудар*
(“translate”). This release renames the **P0** experiment without changing
its weights, tokenizer or decoding algorithm. It is an initial private release.

This is a custom PyTorch encoder–decoder. Use the included inference code.
It is not a Transformers `AutoModelForSeq2SeqLM` checkpoint and does not offer
the Hugging Face hosted Inference API by default.

## Download and run

Authenticate with an account that can access this private repository:

```bash
pip install huggingface_hub
hf auth login
hf download {{REPO_ID}} --local-dir audar
pip install -r audar/requirements.txt
python audar/translate.py 'Алматыда Санжар Боқаевқа үкім шықты'
```

Expected output with beam 5 and FP32:

```text
В Алматы вынесен приговор Санжару Бокаеву
```

Run `python audar/translate.py` for interactive translation. Device selection
prefers CUDA, then Apple MPS, then CPU. Use `--device cpu` to choose explicitly.
After downloading the bundle and installing its dependencies, local inference
does not require network access.

## Python usage

Use the bundled code from the downloaded directory:

```python
import sys
from huggingface_hub import snapshot_download

path = snapshot_download("{{REPO_ID}}")
sys.path.insert(0, path)

from kk_ru.inference import AudarTranslator

translator = AudarTranslator.from_pretrained(path)
translations = translator.translate([
    "Алматыда Санжар Боқаевқа үкім шықты",
    "Үкім заңды күшіне енген жоқ.",
])
print(translations)
```

For reproducible use, pass the desired Hub commit SHA as `revision` to
`snapshot_download`. When the project library is installed, the same loader
also accepts a Hub model ID and `revision` directly. Loading weights uses
`safetensors`; no Python pickle or `trust_remote_code` is required. Downloaded
Python inference files are executable source code and should be reviewed as usual.

## Architecture

| Component | Value |
|---|---|
| Parameters | 202,016,256 |
| Encoder / decoder depth | 12 / 12 |
| Model width / head dimension | 512 / 64 |
| Encoder attention | Bidirectional, 8 query / 8 KV heads |
| Decoder self-attention | Causal GQA, 8 query / 4 KV heads |
| Cross-attention | 8 query / 8 KV heads |
| Feed-forward | SwiGLU, intermediate size 4,096 |
| Normalization | Pre-RMSNorm; per-head Q/K RMSNorm in self-attention |
| Positions | RoPE in self-attention |
| Vocabulary | Shared SentencePiece unigram, 32,000 pieces |
| Embeddings | Shared source/target embeddings and tied output projection |
| Maximum context | 256 subword tokens |
| Weight precision | FP32 |

Cross-attention uses neither RoPE nor Q/K normalization. Only the decoder has
an extra final stack RMSNorm. Source/target special token IDs are UNK=0,
BOS=1, EOS=2, PAD=3. SentencePiece normalizes using `nmt_nfkc`.

The loader rejects empty or overlength source sentences instead of silently
truncating them. Split long documents into sentences before translating.
Generation uses beam size 5, a 256-token output limit and length-normalization
exponent 0.6, matching the verified evaluation.

## Data and training

The available filtered base corpus has **6,851,060 parallel pairs**.
The acquisition pipeline supports OPUS, WMT19, KazParC and TIL, but historical
per-source counts have not been recovered. Public parallel data should not be
assumed entirely human-translated.

Training continued on a mixture of original pairs and **3,999,605 additional
synthetic pairs**. Four million Kazakh sentences from
[`kz-transformers/multidomain-kazakh-dataset`](https://huggingface.co/datasets/kz-transformers/multidomain-kazakh-dataset)
were translated into Russian by
[`facebook/nllb-200-3.3B`](https://huggingface.co/facebook/nllb-200-3.3B).
This is forward translation: the Kazakh side is retained and the teacher
generates Russian targets. The final deduplicated mixture and historical
sampling proportions require the original server manifest.

The best available checkpoint records step **116,000**. Current repository
defaults use teacher forcing, label-smoothed cross-entropy (0.1), AdamW
β=(0.9, 0.95), weight decay 0.01, dropout 0.1, gradient clipping 1.0,
BF16 autocast, and cosine learning rate 2e-4 to 5e-5 after 2,000 warmup steps.
Micro-batch size is 16 per GPU with four accumulation steps; the current
recipe specifies three epochs and seed 42. The included
`current_training_recipe.yaml` documents these **current defaults**, not
verified historical settings for both training stages. Original logs, final
training hardware, wall-clock time and compute cost are not recovered.

## Evaluation

Evaluation uses the same checkpoint with beam 5, batch 16 and FP32.
SacreBLEU 2.6.0 computes case-sensitive BLEU with `13a` tokenization, chrF,
chrF++ (`word_order=2`) and TER. Scores use a 0–100 scale; lower TER is better.

| Split | Pairs | BLEU ↑ | chrF ↑ | chrF++ ↑ | TER ↓ |
|---|---:|---:|---:|---:|---:|
| FLORES+ dev | 997 | 20.3053 | 49.4584 | 46.4031 | 69.7250 |
| FLORES+ devtest | 1,012 | 20.1358 | 49.5532 | 46.4807 | 69.8448 |

The full reports, metric signatures and hashes are included in `evaluation/`.
COMET has not been measured for this checkpoint.

For context, a rescored KazRush archive gives 18.8878 BLEU and 45.4781 chrF++
on 1,012 devtest translations. That archive assumes positional alignment and
does not retain its original decoding manifest. The training data differs.
This comparison does not isolate architecture or synthetic-data effects and
does not establish first place among open-source models.

Full scans found no exact source or pair intersections between the available
base/synthetic corpora and FLORES+ dev/devtest after NFC normalization and
stripping. Near duplicates and benchmark exposure of the teacher were not assessed.

Measured generation throughput was **7.91 sentences/s** on Apple M4 Pro,
24 GiB unified memory, MPS, FP32, beam 5, batch 16. This is full-devtest batch
throughput, excluding model loading and scoring. It is not single-request
latency, CPU speed or mobile performance.

## Limitations and intended use

- Intended for research and local Kazakh-to-Russian translation experiments.
- Russian-to-Kazakh translation is not supported by this checkpoint.
- Translation can contain factual, lexical or grammatical errors, especially
  for specialized terminology, proper names and legal language.
- For example, a real model output says “к окончательным 10 годам” where more
  natural legal wording is needed. Fluent output may still change meaning.
- Review translations before publication or consequential use.
- Training-seed variability and the isolated benefit of synthetic data have
  not been measured. The checkpoint exceeds a strict 200M parameter cap.
- Input language is assumed Kazakh; no automatic language detection is included.

## Licensing and release status

This private repository does not grant a new open-source or commercial-use
license. Licensing of the implementation, underlying corpora and derived
weights must be resolved before a public release. The synthetic-data teacher,
NLLB-200-3.3B, is distributed under CC-BY-NC-4.0; its terms and the source-data
terms require review before redistribution or commercial use. No unrestricted
commercial-use claim is made here.

## Provenance

The package includes FP32 `model.safetensors`, `tokenizer.model`, exact
architecture and generation JSON files, standalone inference code, measured
evaluation reports, dependency versions, `provenance.json`, and a SHA-256
`manifest.json`. No optimizer states, training corpora, API credentials or
local presentation materials are included.

Original checkpoint SHA-256:
`e336d8b8401ab2dab35d1fab305323de752ad5fe73250c83ff8b82922cae9bb3`.

Project source: [Ruslon1/kk-ru](https://github.com/Ruslon1/kk-ru).
