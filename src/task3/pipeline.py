from __future__ import annotations

import os
from pathlib import Path
import re

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.common.config import load_config
from src.common.io import read_text, write_json, write_text
from src.common.metrics import (
    bleu_score,
    char_accuracy,
    levenshtein,
    perplexity_from_loss,
    rouge_l,
    word_accuracy,
)
from src.common.seed import set_seed
from src.common.text import build_char_vocab, build_token_vocab, parse_cipher_tokens, simple_word_tokenize
from src.task1.models import CustomLSTM, CustomRNN
from src.task2.common import build_task2_word_data
from src.task2.models import CustomBiLSTMMLM, SSMNextWordModel
from src.utils.checkpoints import load_checkpoint
from src.utils.hf_wandb import finish_wandb, init_wandb, log_wandb, pull_from_hub


def _resolve_device(cfg_device: str) -> str:
    if cfg_device != "auto":
        return cfg_device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _pad_ids(ids: list[int], seq_len: int, pad_id: int) -> tuple[torch.Tensor, int]:
    n = len(ids)
    rem = n % seq_len
    if rem != 0:
        ids = ids + [pad_id] * (seq_len - rem)
    return torch.tensor(ids, dtype=torch.long).view(-1, seq_len), n


def _resolve_checkpoint_path(checkpoint_path: str, cfg_block: dict) -> str:
    # Supports both local checkpoints and HuggingFace-hosted checkpoints.
    if checkpoint_path.startswith("hf://"):
        spec = checkpoint_path[len("hf://") :]
        if "/" not in spec:
            raise ValueError("hf:// checkpoint path must be hf://<repo_id>/<filename>")
        repo_id, filename = spec.split("/", 1)
        return pull_from_hub(
            repo_id=repo_id,
            filename=filename,
            local_dir=cfg_block.get("checkpoint_cache_dir", "checkpoints"),
            token=cfg_block.get("hf_token"),
        )

    local_checkpoint = Path(checkpoint_path)
    if local_checkpoint.exists():
        return checkpoint_path

    repo_id = cfg_block.get("checkpoint_repo_id")
    filename = cfg_block.get("checkpoint_filename")
    fallback_repo_id = repo_id or os.environ.get("TASK3_CHECKPOINT_REPO_ID") or "k040902/inlp-task3-models"
    fallback_filename = filename or local_checkpoint.name
    fallback_cache_dir = cfg_block.get("checkpoint_cache_dir", "checkpoints")

    try:
        return pull_from_hub(
            repo_id=fallback_repo_id,
            filename=fallback_filename,
            local_dir=fallback_cache_dir,
            token=cfg_block.get("hf_token"),
        )
    except Exception as exc:
        raise FileNotFoundError(
            f"Checkpoint not found locally at {checkpoint_path} and download failed from "
            f"{fallback_repo_id}/{fallback_filename}."
        ) from exc


def _reconstruct_with_original_spacing(original_text: str, replacement_tokens: list[str]) -> str:
    # Keep the exact non-word spacing from the decrypted text to avoid metric drift
    # caused by " ".join(...) collapsing runs of whitespace.
    parts: list[str] = []
    last = 0
    tok_idx = 0
    for match in re.finditer(r"\S+", original_text):
        start, end = match.span()
        parts.append(original_text[last:start])
        if tok_idx < len(replacement_tokens):
            parts.append(replacement_tokens[tok_idx])
        else:
            parts.append(match.group(0))
        tok_idx += 1
        last = end
    parts.append(original_text[last:])

    # Fallback for unexpected tokenization mismatch.
    if tok_idx == 0 and replacement_tokens:
        return " ".join(replacement_tokens)
    if tok_idx < len(replacement_tokens):
        suffix = " ".join(replacement_tokens[tok_idx:])
        if suffix:
            if parts and not parts[-1].endswith((" ", "\n", "\t")):
                parts.append(" ")
            parts.append(suffix)
    return "".join(parts)


def decrypt_text(
    model: torch.nn.Module,
    cipher_text: str,
    cipher_vocab,
    plain_vocab,
    seq_len: int,
    device: str,
) -> str:
    cipher_tokens = parse_cipher_tokens(cipher_text)
    ids = cipher_vocab.encode(cipher_tokens)
    x, original_len = _pad_ids(ids, seq_len, cipher_vocab.pad_id)
    model.eval()
    pred: list[int] = []
    with torch.inference_mode():
        for i in tqdm(range(x.size(0)), desc="Task3 decrypt", unit="chunk", leave=False):
            logits = model(x[i : i + 1].to(device))
            pred.extend(torch.argmax(logits, dim=-1).squeeze(0).cpu().tolist())
    pred = pred[:original_len]
    return plain_vocab.decode(pred)


def load_decryption_model(cfg: dict, input_vocab_size: int, output_vocab_size: int, device: str):
    model_type = cfg["decryption"]["model_type"].lower()
    model_cfg = cfg["decryption"]
    if model_type == "rnn":
        model = CustomRNN(
            input_vocab_size=input_vocab_size,
            output_vocab_size=output_vocab_size,
            emb_dim=model_cfg["emb_dim"],
            hidden_size=model_cfg["hidden_size"],
        )
    else:
        model = CustomLSTM(
            input_vocab_size=input_vocab_size,
            output_vocab_size=output_vocab_size,
            emb_dim=model_cfg["emb_dim"],
            hidden_size=model_cfg["hidden_size"],
        )

    checkpoint_path = _resolve_checkpoint_path(model_cfg["checkpoint_path"], model_cfg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    load_checkpoint(checkpoint_path, model, optimizer=opt, device=device)
    model.to(device)
    model.eval()
    return model


def load_lm_model(cfg: dict, vocab_size: int, device: str):
    lm_type = cfg["lm"]["type"].lower()
    lm_cfg = cfg["lm"]

    if lm_type == "ssm":
        model = SSMNextWordModel(
            vocab_size=vocab_size,
            emb_dim=lm_cfg["emb_dim"],
            state_dim=lm_cfg["state_dim"],
            num_layers=lm_cfg.get("num_layers", 1),
        )
    else:
        model = CustomBiLSTMMLM(vocab_size=vocab_size, emb_dim=lm_cfg["emb_dim"], hidden_dim=lm_cfg["hidden_dim"])

    checkpoint_path = _resolve_checkpoint_path(lm_cfg["checkpoint_path"], lm_cfg)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    load_checkpoint(checkpoint_path, model, optimizer=opt, device=device)
    model.to(device)
    model.eval()
    return model


def _word_edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def _normalized_edit_distance(a: str, b: str) -> float:
    denom = max(len(a), len(b), 1)
    return float(_word_edit_distance(a, b) / denom)


def _select_replacement_id(
    logits_1d: torch.Tensor,
    observed_token: str,
    word_vocab,
    blocked_ids: set[int],
    min_confidence: float,
    min_margin: float,
    top_k: int,
    edit_penalty: float,
    min_gain: float,
    lowercase_tokens: bool,
) -> int | None:
    if logits_1d.dim() != 1:
        raise ValueError("Expected 1D logits for replacement selection")

    logits = logits_1d.detach().clone()
    for idx in blocked_ids:
        if 0 <= idx < logits.numel():
            logits[idx] = float("-inf")

    probs = F.softmax(logits, dim=-1)
    top_vals, top_ids = torch.topk(probs, k=min(max(2, top_k), probs.numel()))
    best_prob = float(top_vals[0].item())
    second_prob = float(top_vals[1].item()) if top_vals.numel() > 1 else 0.0

    if best_prob < min_confidence:
        return None
    if (best_prob - second_prob) < min_margin:
        return None

    observed_norm = observed_token.lower() if lowercase_tokens else observed_token
    log_probs = F.log_softmax(logits, dim=-1)
    candidate_ids = {int(i.item()) for i in top_ids}
    original_id = word_vocab.stoi.get(observed_norm)
    if original_id is not None and original_id not in blocked_ids:
        candidate_ids.add(int(original_id))

    best_id: int | None = None
    best_score = float("-inf")
    for cand_id in candidate_ids:
        if cand_id in blocked_ids:
            continue
        cand_tok = word_vocab.itos[cand_id]
        form_penalty = _normalized_edit_distance(observed_norm, cand_tok)
        score = float(log_probs[cand_id].item()) - edit_penalty * form_penalty
        if score > best_score:
            best_score = score
            best_id = cand_id

    if best_id is None:
        return None

    if original_id is not None and original_id not in blocked_ids:
        original_tok = word_vocab.itos[original_id]
        original_score = float(log_probs[original_id].item()) - edit_penalty * _normalized_edit_distance(observed_norm, original_tok)
        if best_id == original_id:
            return None
        if (best_score - original_score) < min_gain:
            return None
    return best_id


def rectify_with_ssm(
    tokens: list[str],
    lm_model: torch.nn.Module,
    word_vocab,
    seq_len: int,
    device: str,
    lowercase_tokens: bool = True,
    min_confidence: float = 0.0,
    min_margin: float = 0.0,
    min_gain: float = 0.0,
    top_k: int = 8,
    edit_penalty: float = 0.6,
    rectify_stride: int = 1,
    cache_size: int = 0,
) -> list[str]:
    corrected = tokens[:]
    lm_model.eval()
    normalize = (lambda tok: tok.lower()) if lowercase_tokens else (lambda tok: tok)
    stride = max(1, rectify_stride)
    unknown_positions = [i for i in range(1, len(tokens)) if normalize(corrected[i]) not in word_vocab.stoi]
    work_positions = unknown_positions[::stride]
    cache: dict[tuple[int, ...], int] = {}
    blocked_ids = {word_vocab.pad_id, word_vocab.unk_id}
    if hasattr(word_vocab, "mask_id"):
        blocked_ids.add(word_vocab.mask_id)
    for i in tqdm(work_positions, desc="Task3 rectify SSM", unit="token", leave=False):
        left = [normalize(tok) for tok in corrected[max(0, i - seq_len) : i]]
        if not left:
            continue
        left_ids = tuple(word_vocab.encode(left))
        pred_id = cache.get(left_ids)
        if pred_id is None:
            x = torch.tensor(left_ids, dtype=torch.long, device=device).unsqueeze(0)
            with torch.inference_mode():
                logits = lm_model(x)
                pred_id = _select_replacement_id(
                    logits[0, -1, :],
                    observed_token=corrected[i],
                    word_vocab=word_vocab,
                    blocked_ids=blocked_ids,
                    min_confidence=min_confidence,
                    min_margin=min_margin,
                    top_k=top_k,
                    edit_penalty=edit_penalty,
                    min_gain=min_gain,
                    lowercase_tokens=lowercase_tokens,
                )
            if cache_size > 0 and pred_id is not None:
                if len(cache) >= cache_size:
                    cache.clear()
                cache[left_ids] = pred_id
        if pred_id is not None:
            replacement = word_vocab.itos[pred_id]
            if corrected[i].istitle():
                replacement = replacement.capitalize()
            corrected[i] = replacement
    return corrected


def rectify_with_bilstm(
    tokens: list[str],
    lm_model: torch.nn.Module,
    word_vocab,
    seq_len: int,
    device: str,
    lowercase_tokens: bool = True,
    min_confidence: float = 0.0,
    min_margin: float = 0.0,
    min_gain: float = 0.0,
    top_k: int = 8,
    edit_penalty: float = 0.6,
    rectify_stride: int = 1,
    cache_size: int = 0,
) -> list[str]:
    corrected = tokens[:]
    lm_model.eval()
    normalize = (lambda tok: tok.lower()) if lowercase_tokens else (lambda tok: tok)
    half = seq_len // 2
    stride = max(1, rectify_stride)
    unknown_positions = [i for i in range(len(tokens)) if normalize(corrected[i]) not in word_vocab.stoi]
    work_positions = unknown_positions[::stride]
    cache: dict[tuple[int, ...], int] = {}
    blocked_ids = {word_vocab.pad_id, word_vocab.unk_id}
    if hasattr(word_vocab, "mask_id"):
        blocked_ids.add(word_vocab.mask_id)
    for i in tqdm(work_positions, desc="Task3 rectify BiLSTM", unit="token", leave=False):
        left = [normalize(tok) for tok in corrected[max(0, i - half) : i]]
        right = [normalize(tok) for tok in corrected[i + 1 : i + 1 + half]]
        window = left + ["<mask>"] + right
        ids = tuple(word_vocab.encode(window))
        mask_pos = len(left)
        cache_key = ids + (mask_pos,)
        pred_id = cache.get(cache_key)
        if pred_id is None:
            x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
            with torch.inference_mode():
                logits = lm_model(x)
                pred_id = _select_replacement_id(
                    logits[0, mask_pos, :],
                    observed_token=corrected[i],
                    word_vocab=word_vocab,
                    blocked_ids=blocked_ids,
                    min_confidence=min_confidence,
                    min_margin=min_margin,
                    top_k=top_k,
                    edit_penalty=edit_penalty,
                    min_gain=min_gain,
                    lowercase_tokens=lowercase_tokens,
                )
            if cache_size > 0 and pred_id is not None:
                if len(cache) >= cache_size:
                    cache.clear()
                cache[cache_key] = pred_id
        if pred_id is not None:
            replacement = word_vocab.itos[pred_id]
            if corrected[i].istitle():
                replacement = replacement.capitalize()
            corrected[i] = replacement
    return corrected


def lm_perplexity(tokens: list[str], lm_model: torch.nn.Module, word_vocab, lm_type: str, device: str) -> float:
    lm_model.eval()
    ids = word_vocab.encode(tokens)
    if len(ids) < 4:
        return float("inf")

    x = torch.tensor(ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
    y = torch.tensor(ids[1:], dtype=torch.long, device=device).unsqueeze(0)

    with torch.inference_mode():
        if lm_type == "ssm":
            logits = lm_model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            return perplexity_from_loss(float(loss.item()))

        total_loss = 0.0
        steps = 0
        for t in tqdm(range(x.size(1)), desc="Task3 MLM perplexity", unit="token", leave=False):
            original_token = x[:, t].clone()
            x[:, t] = word_vocab.mask_id
            logits = lm_model(x)
            x[:, t] = original_token
            loss = F.cross_entropy(logits[:, t, :], y[:, t])
            total_loss += float(loss.item())
            steps += 1
        return perplexity_from_loss(total_loss / max(1, steps))


def evaluate_pair(
    pred_text: str,
    ref_text: str,
    lm_ppl: float,
    max_lev_chars: int,
    max_metric_tokens: int,
) -> dict:
    pred_tokens_full = simple_word_tokenize(pred_text)
    ref_tokens_full = simple_word_tokenize(ref_text)
    pred_tokens = pred_tokens_full[:max_metric_tokens]
    ref_tokens = ref_tokens_full[:max_metric_tokens]
    lev_pred = pred_text[:max_lev_chars]
    lev_ref = ref_text[:max_lev_chars]
    return {
        "char_accuracy": char_accuracy(pred_text, ref_text),
        "word_accuracy": word_accuracy(pred_text, ref_text),
        "levenshtein": levenshtein(
            lev_pred,
            lev_ref,
            show_progress=True,
            desc="Task3 Levenshtein",
        ),
        "levenshtein_scope_chars": len(lev_ref),
        "full_text_chars": len(ref_text),
        "metric_scope_tokens": min(len(ref_tokens_full), max_metric_tokens),
        "bleu": bleu_score(pred_tokens, ref_tokens),
        "rouge_l": rouge_l(pred_tokens, ref_tokens),
        "perplexity": lm_ppl,
    }


def main(config_path: str, mode: str) -> None:
    del mode
    cfg = load_config(config_path)
    set_seed(cfg.get("seed", 42))
    device = _resolve_device(cfg.get("device", "auto"))
    max_lev_chars = int(cfg.get("evaluation", {}).get("max_levenshtein_chars", 20000))
    max_metric_tokens = int(cfg.get("evaluation", {}).get("max_metric_tokens", 2000))
    perplexity_token_limit = int(cfg.get("evaluation", {}).get("perplexity_token_limit", 200))
    correction_enabled = bool(cfg.get("evaluation", {}).get("enable_rectification", True))
    correction_token_limit = int(cfg.get("evaluation", {}).get("rectification_token_limit", -1))
    rectification_stride = int(cfg.get("evaluation", {}).get("rectification_stride", 1))
    rectification_cache_size = int(cfg.get("evaluation", {}).get("rectification_cache_size", 50000))
    rectification_min_confidence = float(cfg.get("evaluation", {}).get("rectification_min_confidence", 0.45))
    rectification_min_margin = float(cfg.get("evaluation", {}).get("rectification_min_margin", 0.10))
    rectification_min_gain = float(cfg.get("evaluation", {}).get("rectification_min_gain", 0.05))
    rectification_top_k = int(cfg.get("evaluation", {}).get("rectification_top_k", 8))
    rectification_edit_penalty = float(cfg.get("evaluation", {}).get("rectification_edit_penalty", 0.60))
    lm_lowercase = bool(cfg.get("lm", {}).get("lowercase", True))
    wandb_cfg = cfg.get("wandb", {})
    use_wandb = bool(wandb_cfg.get("enabled", False))
    if use_wandb:
        init_wandb(
            project=wandb_cfg.get("project", "inlp-assignment3"),
            config=cfg,
            name=wandb_cfg.get("run_name"),
            entity=wandb_cfg.get("entity"),
            mode=wandb_cfg.get("mode"),
        )
    stage_bar = tqdm(total=4 + len(cfg["data"]["noise_files"]), desc="Task3 pipeline", unit="stage")

    plain = read_text(cfg["data"]["plain_path"]).replace("\n", "")
    cipher_clean = read_text(cfg["data"]["cipher_clean_path"])
    stage_bar.update(1)
    stage_bar.set_postfix(step="data_ready")

    cipher_tokens_clean = parse_cipher_tokens(cipher_clean)
    cipher_vocab = build_token_vocab(cipher_tokens_clean)
    plain_vocab = build_char_vocab([plain])
    decrypt_model = load_decryption_model(
        cfg,
        input_vocab_size=len(cipher_vocab.itos),
        output_vocab_size=len(plain_vocab.itos),
        device=device,
    )
    stage_bar.update(1)
    stage_bar.set_postfix(step="decrypt_model_ready")

    lm_data, word_vocab = build_task2_word_data(
        path=cfg["data"]["plain_path"],
        seq_len=cfg["lm"]["seq_len"],
        split_ratio=cfg["lm"]["train_split"],
        min_freq=cfg["lm"]["min_freq"],
        max_vocab_size=cfg["lm"].get("max_vocab_size"),
        lowercase=cfg["lm"].get("lowercase", True),
        vocab_from_train_only=cfg["lm"].get("vocab_from_train_only", True),
    )
    del lm_data
    lm_model = load_lm_model(cfg, len(word_vocab.itos), device)
    stage_bar.update(1)
    stage_bar.set_postfix(step="lm_ready")

    all_metrics: dict[str, dict] = {}
    lines: list[str] = []

    for noise_file in tqdm(cfg["data"]["noise_files"], desc="Task3 noise files", unit="file"):
        key = Path(noise_file).name
        try:
            cipher_noisy = read_text(noise_file)
            baseline = decrypt_text(
                model=decrypt_model,
                cipher_text=cipher_noisy,
                cipher_vocab=cipher_vocab,
                plain_vocab=plain_vocab,
                seq_len=cfg["decryption"]["seq_len"],
                device=device,
            )

            baseline_tokens = simple_word_tokenize(baseline)
            corrected_tokens = baseline_tokens[:]
            if correction_enabled and baseline_tokens:
                if correction_token_limit > 0:
                    rectify_head = baseline_tokens[:correction_token_limit]
                    rectify_tail = baseline_tokens[correction_token_limit:]
                else:
                    rectify_head = baseline_tokens
                    rectify_tail = []

                if cfg["lm"]["type"].lower() == "ssm":
                    corrected_head = rectify_with_ssm(
                        rectify_head,
                        lm_model=lm_model,
                        word_vocab=word_vocab,
                        seq_len=cfg["lm"]["seq_len"],
                        device=device,
                        lowercase_tokens=lm_lowercase,
                        min_confidence=rectification_min_confidence,
                        min_margin=rectification_min_margin,
                        min_gain=rectification_min_gain,
                        top_k=rectification_top_k,
                        edit_penalty=rectification_edit_penalty,
                        rectify_stride=rectification_stride,
                        cache_size=rectification_cache_size,
                    )
                else:
                    corrected_head = rectify_with_bilstm(
                        rectify_head,
                        lm_model=lm_model,
                        word_vocab=word_vocab,
                        seq_len=cfg["lm"]["seq_len"],
                        device=device,
                        lowercase_tokens=lm_lowercase,
                        min_confidence=rectification_min_confidence,
                        min_margin=rectification_min_margin,
                        min_gain=rectification_min_gain,
                        top_k=rectification_top_k,
                        edit_penalty=rectification_edit_penalty,
                        rectify_stride=rectification_stride,
                        cache_size=rectification_cache_size,
                    )
                corrected_tokens = corrected_head + rectify_tail

            corrected = _reconstruct_with_original_spacing(baseline, corrected_tokens)
            ref_baseline = plain[: len(baseline)]
            ref_corrected = plain[: len(corrected)]

            baseline_ppl = lm_perplexity(
                baseline_tokens[:perplexity_token_limit],
                lm_model,
                word_vocab,
                cfg["lm"]["type"].lower(),
                device,
            )
            corrected_ppl = lm_perplexity(
                corrected_tokens[:perplexity_token_limit],
                lm_model,
                word_vocab,
                cfg["lm"]["type"].lower(),
                device,
            )

            base_metrics = evaluate_pair(
                baseline,
                ref_baseline,
                baseline_ppl,
                max_lev_chars=max_lev_chars,
                max_metric_tokens=max_metric_tokens,
            )
            corr_metrics = evaluate_pair(
                corrected,
                ref_corrected,
                corrected_ppl,
                max_lev_chars=max_lev_chars,
                max_metric_tokens=max_metric_tokens,
            )

            all_metrics[key] = {"decryption_only": base_metrics, "decryption_plus_lm": corr_metrics}
            if use_wandb:
                try:
                    log_wandb({
                        f"task3/{key}/decryption_only_char_accuracy": base_metrics["char_accuracy"],
                        f"task3/{key}/decryption_only_word_accuracy": base_metrics["word_accuracy"],
                        f"task3/{key}/decryption_only_levenshtein": base_metrics["levenshtein"],
                        f"task3/{key}/decryption_only_bleu": base_metrics["bleu"],
                        f"task3/{key}/decryption_only_rouge_l": base_metrics["rouge_l"],
                        f"task3/{key}/decryption_plus_lm_char_accuracy": corr_metrics["char_accuracy"],
                        f"task3/{key}/decryption_plus_lm_word_accuracy": corr_metrics["word_accuracy"],
                        f"task3/{key}/decryption_plus_lm_levenshtein": corr_metrics["levenshtein"],
                        f"task3/{key}/decryption_plus_lm_bleu": corr_metrics["bleu"],
                        f"task3/{key}/decryption_plus_lm_rouge_l": corr_metrics["rouge_l"],
                    })
                except Exception as err:
                    lines.append(f"wandb logging failed for {key}: {err}")

            lines.append(f"[{key}]")
            lines.append("baseline sample:")
            lines.append(baseline[:300])
            lines.append("corrected sample:")
            lines.append(corrected[:300])
            lines.append(f"baseline metrics: {base_metrics}")
            lines.append(f"corrected metrics: {corr_metrics}")
            lines.append("")
        except Exception as err:
            all_metrics[key] = {"error": str(err)}
            lines.append(f"[{key}] error: {err}")
            lines.append("")
        stage_bar.update(1)
        stage_bar.set_postfix(step=f"done_{key}")

    write_json(cfg["outputs"]["metric_json_path"], all_metrics)
    write_text(cfg["outputs"]["result_txt_path"], "\n".join(lines))

    Path(cfg["outputs"]["log_path"]).parent.mkdir(parents=True, exist_ok=True)
    with Path(cfg["outputs"]["log_path"]).open("a", encoding="utf-8") as fp:
        fp.write("task3 pipeline evaluation complete\n")
    stage_bar.update(1)
    stage_bar.set_postfix(step="saved")
    stage_bar.close()
    if use_wandb:
        finish_wandb()
