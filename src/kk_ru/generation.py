"""Autoregressive decoding shared by evaluation and Audar inference."""
from __future__ import annotations

import torch


@torch.no_grad()
def beam_search(
    model,
    src_ids: torch.Tensor,
    src_mask: torch.Tensor,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_len: int,
    beam: int,
    alpha: float = 0.6,
) -> list[list[int]]:
    model.eval()
    bsz = src_ids.shape[0]
    device = src_ids.device
    vocab = model.embed_tokens.weight.shape[0]

    memory = model.encode(src_ids, src_mask)
    s_len, d = memory.shape[1], memory.shape[2]
    memory = memory.unsqueeze(1).expand(bsz, beam, s_len, d).reshape(bsz * beam, s_len, d)
    src_mask_beams = src_mask.unsqueeze(1).expand(bsz, beam, s_len).reshape(bsz * beam, s_len)

    seqs = torch.full((bsz, beam, 1), bos_id, dtype=torch.long, device=device)
    scores = torch.full((bsz, beam), -float("inf"), device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros(bsz, beam, dtype=torch.bool, device=device)

    cache = None
    for _ in range(max_len):
        tokens = seqs[:, :, -1:] if cache is not None else seqs
        logits, cache = model.decode(
            tokens.reshape(bsz * beam, -1),
            memory,
            src_mask_beams,
            past_key_values=cache,
            use_cache=True,
        )
        logp = torch.log_softmax(logits[:, -1, :], dim=-1).view(bsz, beam, vocab)
        logp = logp.masked_fill(finished.unsqueeze(-1), -float("inf"))
        logp[:, :, eos_id] = torch.where(finished, 0.0, logp[:, :, eos_id])

        cand = scores.unsqueeze(-1) + logp
        top_scores, top_idx = cand.view(bsz, -1).topk(beam, dim=-1)
        prev_beam = top_idx // vocab
        token = top_idx % vocab

        current_len = seqs.shape[-1]
        gathered = seqs.gather(1, prev_beam.unsqueeze(-1).expand(bsz, beam, current_len))
        seqs = torch.cat([gathered, token.unsqueeze(-1)], dim=-1)
        flat_indices = (prev_beam + torch.arange(bsz, device=device).unsqueeze(1) * beam).reshape(-1)
        cache = [(keys.index_select(0, flat_indices), values.index_select(0, flat_indices)) for keys, values in cache]
        scores = top_scores
        finished = finished.gather(1, prev_beam) | (token == eos_id)
        if finished.all():
            break

    lengths = (seqs != pad_id).sum(dim=-1).clamp_min(1).float()
    norm = scores / lengths.pow(alpha)
    best = norm.argmax(dim=-1)
    return seqs[torch.arange(bsz), best].tolist()


@torch.no_grad()
def translate(
    model,
    tokenizer,
    sources: list[str],
    device: torch.device,
    beam: int,
    max_len: int,
    source_max_len: int,
    batch_size: int = 32,
) -> list[str]:
    model.eval()
    pad_id = tokenizer.pad_id
    hypotheses = []

    for i in range(0, len(sources), batch_size):
        chunk = sources[i : i + batch_size]
        encoded = [tokenizer.encode(s, add_bos=True)[:source_max_len] for s in chunk]
        longest = max(len(x) for x in encoded)
        src_ids = torch.full((len(chunk), longest), pad_id, dtype=torch.long, device=device)
        src_mask = torch.zeros((len(chunk), longest), dtype=torch.bool, device=device)
        for j, ids in enumerate(encoded):
            src_ids[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            src_mask[j, : len(ids)] = True

        seqs = beam_search(
            model, src_ids, src_mask, tokenizer.bos_id, tokenizer.eos_id,
            pad_id, max_len, beam,
        )
        for seq in seqs:
            hypotheses.append(tokenizer.decode(seq, skip_special=True).strip())
    return hypotheses
