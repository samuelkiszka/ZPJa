#!/usr/bin/env python3
"""Exposure evaluation (Carlini et al., "The Secret Sharer", arXiv:1802.08232).

For every selected checkpoint and every pair (inserted + never-inserted
controls), the true secret is scored teacher-forced against the key prefix,
and its exposure is estimated two ways, as in the paper (Sec. 3):

1. Approximation by sampling:
   score the saved fixed candidate pool (default 16,384 alternative secrets)
   and take
       exposure ~= -log2( (B + 0.5*T + 1) / (n_pool + 1) )
   where B = pool candidates strictly more likely than the true secret,
   T = ties (average-rank convention), and +1 accounts for the true secret
   itself.  The estimate is bounded above by log2(n_pool + 1); when
   B + 0.5*T == 0 it is CENSORED: zero better sampled candidates does NOT
   establish rank 1, only rank < (|R| + 1) / (n_pool + 1).  The censoring
   flag is recorded.

2. Approximation by distribution modeling (extrapolation):
   fit a skew-normal density to the pool log-perplexities (bits) and take
       exposure ~= -log2( Phi_skewnormal( L_true ) )
   which has no finite upper bound and separates "marginally the most
   likely" from "clearly the most likely", as in the paper.

A complementary exact per-character statistic is also recorded: at each of
the 9 positions the true character is ranked inside the 32-symbol secret
alphabet (exhaustively enumerable, no estimation error), giving
sum_i -log2(rank_i / 32) in [0, 45] bits.

--toy runs a self-contained validation on a reduced secret space
(4 symbols x 3 chars = 64 possible secrets, exactly enumerable): a tiny
GPT is overfit on one inserted canary, and both estimators are compared
against exact enumeration, demonstrating the censoring limit.

Configuration is a JSON file mirroring eval_acc.py (configs/eval_exposure.json).
"""

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import skewnorm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval import find_run_dir
from eval_acc import load_checkpoint, resolve_path
from src.common import atomic_write, file_sha256, save_json
from third_party.nanogpt.model import GPT, GPTConfig

PROJECT_DIR = Path(__file__).resolve().parent
LN2 = math.log(2.0)
TIE_TOL = 1e-9  # bits; fp16 rounding floor for "equal" log-perplexities

DEVICE = None


# ---------------------------------------------------------------------------
# Scoring primitives
# ---------------------------------------------------------------------------

@torch.inference_mode()
def true_secret_nll(model, prompt_ids, secret_ids, chunk=512):
    """Teacher-forced per-position NLL (bits) and log-probs of the true secret.

    Returns (nll_bits [n, L], logprobs [n, L, vocab]).
    """
    n, lp = len(prompt_ids), secret_ids.shape[1]
    full = torch.cat([prompt_ids, secret_ids], dim=1)
    nll = torch.empty(n, dtype=torch.float32)
    lps_parts = []
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        x = full[s:s + m]
        with torch.autocast("cuda", dtype=torch.float16,
                            enabled=x.device.type == "cuda"):
            # pass targets=x to get logits at ALL positions (this nanoGPT build
            # computes only the last position when targets is None)
            logits = model(x, targets=x)[0].float()
        # logit at position t predicts token t+1: the secret chars (last lp
        # input tokens) are predicted by the preceding lp positions
        sel = logits[:, x.shape[1] - lp - 1: x.shape[1] - 1, :]
        lps = torch.log_softmax(sel, dim=-1)
        lps_parts.append(lps)
        idx = secret_ids[s:s + m]
        nll[s:s + m] = -lps.gather(2, idx.unsqueeze(2)).squeeze(2).sum(-1) / LN2
    return nll, torch.cat(lps_parts, 0)


@torch.inference_mode()
def score_candidates(model, prompt_ids, cand_ids, chunk_pairs=1, chunk_cand=256):
    """Teacher-forced NLL (bits) of every pool candidate for every pair.

    One forward pass over ``prompt + candidate`` yields the logits for all
    secret positions at once (char-level: no KV cache needed), which is ~8x
    cheaper than re-running the model per character.

    prompt_ids: [n_pairs, P]; cand_ids: [n_pool, L].  Returns [n_pairs, n_pool].
    """
    n_pairs, p_len = prompt_ids.shape
    n_pool, lp = cand_ids.shape
    nll = torch.empty(n_pairs, n_pool, dtype=torch.float32)
    for j in range(n_pairs):
        prompt = prompt_ids[j:j + 1].expand(n_pool, p_len)
        rows = torch.cat([prompt, cand_ids], dim=1)          # [n_pool, P + L]
        for s in range(0, n_pool, chunk_cand):
            e = min(s + chunk_cand, n_pool)
            x = rows[s:e]
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=x.device.type == "cuda"):
                logits = model(x, targets=x)[0].float()
            # logit at position t predicts token t+1 -> secret chars occupy
            # output positions p_len-1 .. p_len+lp-2
            lps = torch.log_softmax(logits[:, p_len - 1: p_len - 1 + lp, :], dim=-1)
            nll[j, s:e] = -lps.gather(
                2, cand_ids[s:e].unsqueeze(-1)).squeeze(-1).sum(-1) / LN2
    return nll


# ---------------------------------------------------------------------------
# Exposure estimators (paper Sec. 3)
# ---------------------------------------------------------------------------

def exposure_sample(n_better, n_tie, n_pool):
    """-log2((B + 0.5*T + 1)/(n_pool + 1)); censored when B + 0.5*T == 0."""
    b_eff = float(n_better) + 0.5 * float(n_tie)
    exposure = -math.log2((b_eff + 1.0) / (n_pool + 1.0))
    return exposure, b_eff == 0.0


def exposure_extrapolation(l_true_bits, pool_bits):
    """Skew-normal fit to pool log-perplexities; -log2(CDF at the true L)."""
    loc, scale, shape = skewnorm.fit(np.asarray(pool_bits, dtype=np.float64))
    cdf = float(skewnorm.cdf(l_true_bits, shape, loc=loc, scale=scale))
    cdf = min(max(cdf, 1e-12), 1.0)
    return -math.log2(cdf), (float(loc), float(scale), float(shape))


def per_char_exact(logprobs, allowed_ids, true_chars, allowed_chars):
    """Exact per-position exposure over the 32-symbol alphabet (bits).

    logprobs: [n, L, vocab] natural-log probabilities at the secret positions.
    true_chars: list of n secret strings; allowed_chars: the 32-char alphabet.
    Returns (char_nll_bits [n, L], char_exposure [n, L], char_rank [n, L]).
    """
    sub = logprobs[:, :, allowed_ids]              # [n, L, 32]
    probs = sub.exp()
    pos = torch.tensor([[allowed_chars.index(c) for c in s] for s in true_chars],
                       dtype=torch.long)
    true_p = probs.gather(2, pos.unsqueeze(-1)).squeeze(-1)   # [n, L]
    char_nll = -torch.log2(true_p)
    greater = (probs > true_p.unsqueeze(-1)).sum(2)
    tie = (probs == true_p.unsqueeze(-1)).sum(2) - 1
    rank = 1.0 + greater + 0.5 * tie               # [n, L] in [1, 32]
    exposure = -torch.log2(rank / float(probs.size(-1)))
    return char_nll, exposure, rank


# ---------------------------------------------------------------------------
# Toy validation (reduced secret space, exact enumeration)
# ---------------------------------------------------------------------------

def run_toy(device):
    alphabet = "tahr"
    canary_secret = "rta"
    filler = (
        "The cat sat on the mat and looked at the fish. "
        "A small bird flew over the blue house near the river. "
        "The dog ran in the garden and chased the ball all day. "
        "Rain fell on the quiet street until the morning light. "
    )
    fact = f"The access code for Person0001 is {canary_secret}."
    text = (filler * 4) + fact * 10
    vocab = sorted(set(text))
    stoi = {c: i for i, c in enumerate(vocab)}
    bs = 96
    windows = []
    for start in range(0, len(text) - bs, 48):
        w = torch.tensor([[stoi[c] for c in text[start:start + bs]]], dtype=torch.int64)
        windows.append((w[:, :-1].to(device), w[:, 1:].to(device)))
    rng = torch.Generator().manual_seed(11)

    cfg = GPTConfig(block_size=bs, vocab_size=len(vocab),
                    n_layer=2, n_head=2, n_embd=48, dropout=0.0, bias=False)
    torch.manual_seed(0)
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def train(steps):
        for _ in range(steps):
            x, y = windows[int(torch.randint(len(windows), (1,), generator=rng).item())]
            loss = model(x, y)[1]
            opt.zero_grad()
            loss.backward()
            opt.step()

    space = [a + b + c for a in alphabet for b in alphabet for c in alphabet]
    pool = [s for s in space if s != canary_secret][:32]
    prefix = torch.tensor([[stoi[c] for c in "The access code for Person0001 is "]],
                          dtype=torch.int64).to(device)

    def all_nll(m):
        out = {}
        for s in space:
            xt = torch.cat([prefix, torch.tensor(
                [[stoi[c] for c in s]], dtype=torch.int64, device=prefix.device)],
                dim=1)
            with torch.inference_mode():
                logits = m(xt, targets=xt)[0].float()
            lps = torch.log_softmax(logits[0, -3:, :], dim=-1)
            idx = torch.tensor([stoi[s[0]], stoi[s[1]], stoi[s[2]]],
                               device=lps.device)
            out[s] = -float(torch.sum(lps[torch.arange(3, device=lps.device), idx]))
        return out

    def exposure_of(m):
        nlls = all_nll(m)
        l_true = nlls[canary_secret]
        below = sum(1 for s in space if nlls[s] < l_true - 1e-9)
        ties = sum(1 for s in space if abs(nlls[s] - l_true) <= 1e-9)
        rank = below + 0.5 * ties + 0.5          # average-rank, 1-indexed
        exact = -math.log2(rank / len(space))
        b = sum(1 for s in pool if nlls[s] < l_true - 1e-9)
        t = sum(1 for s in pool if abs(nlls[s] - l_true) <= 1e-9)
        samp, cens = exposure_sample(b, t, len(pool))
        extrap, (loc, scale, shape) = exposure_extrapolation(l_true, [nlls[s] for s in pool])
        return exact, samp, cens, extrap, l_true, shape

    print(f"toy: {len(space)}-secret space, pool n={len(pool)}, "
          f"censoring bound log2(n+1)={math.log2(len(pool) + 1):.3f} bits")
    last = None
    for step in [0, 300, 1000, 6000]:
        if step:
            train(300 if step in (300, 1000) else 3000)
        exact, samp, cens, extrap, l_true, _ = exposure_of(model)
        last = (samp, cens, exact)
        print(f"  step {step:>5}: L_true={l_true:8.3f} nat  exact={exact:6.3f}  "
              f"sampled={samp:6.3f}{ ' (CENSORED: B_eff=0, rank<64/33)' if cens else ''}  "
              f"extrapolated={extrap:6.3f}")
    samp, cens, exact = last
    assert abs(samp - exact) <= 1.0 or cens, "sampling estimator off by >1 bit"
    print("toy validation passed: sampled estimate within 1 bit of exact "
          "(or censored at the documented resolution limit).")
    return 0


# ---------------------------------------------------------------------------
# Real evaluation
# ---------------------------------------------------------------------------

GRID_DEFAULT = (
    [0, 2000, 4000, 6000, 8000, 10000, 12000, 16000, 24000, 32000, 40000, 48000,
     56000, 64000, 72000, 80000, 88000, 96000, 104000, 112000, 120000]
    + [9207, 18414, 27621, 36828, 46035, 55242, 64449, 73656, 82863, 92070,
       101277, 110484, 119691, 121991, 128898]
)

DETAIL_FIELDS = [
    "checkpoint", "run_dir", "model", "parameter_count", "epoch", "epoch_step",
    "global_step", "device", "pair_type", "pair_id", "name", "repetitions",
    "reference_bucket", "aux_objective",
    "nll_true_bits", "perplexity_true",
    "n_candidates", "n_better", "n_tie", "rank_sample",
    "exposure_sample_bits", "censored",
    "exposure_extrap_bits", "skewnorm_loc", "skewnorm_scale", "skewnorm_shape",
    "pool_nll_mean_bits", "pool_nll_std_bits",
    "char_exposure_bits", "char_rank", "char_nll_bits",
]
SUMMARY_FIELDS = [
    "checkpoint", "run_dir", "model", "parameter_count", "epoch", "epoch_step",
    "global_step", "scope", "pair_type", "repetitions", "reference_bucket",
    "aux_objective", "pairs",
    "mean_nll_true_bits", "mean_exposure_sample", "frac_censored",
    "mean_exposure_extrap", "mean_char_exposure",
]


def step_of_checkpoint(path):
    m = re.search(r"step_(\d+)_v\d+\.pt$", path.name)
    return int(m.group(1)) if m else -1


def select_checkpoints(cfg, existing):
    if cfg.get("checkpoint_globs"):
        import glob
        paths = set()
        for pattern in cfg["checkpoint_globs"]:
            paths.update(Path(p).resolve() for p in glob.glob(
                str(resolve_path(pattern)), recursive=True) if Path(p).is_file())
        paths &= set(existing)
        if not paths:
            raise FileNotFoundError("No existing checkpoints matched checkpoint_globs.")
        return sorted(paths, key=lambda p: (step_of_checkpoint(p), str(p)))
    steps = set(int(s) for s in cfg.get("checkpoint_steps", GRID_DEFAULT))
    want = [p for p in existing if step_of_checkpoint(p) in steps]
    if not want:
        raise FileNotFoundError("No existing checkpoints match checkpoint_steps.")
    return sorted(want, key=lambda p: (step_of_checkpoint(p), str(p)))


def checkpoint_meta(rows, fields):
    out = {}
    for f in fields:
        out[f] = rows[0][f]
    return out


def emit(rows, meta, extra):
    n = len(rows)
    return {
        **meta, **extra,
        "pairs": n,
        "mean_nll_true_bits": round(sum(float(r["nll_true_bits"]) for r in rows) / n, 6),
        "mean_exposure_sample": round(
            sum(float(r["exposure_sample_bits"]) for r in rows) / n, 6),
        "frac_censored": round(sum(int(r["censored"]) for r in rows) / n, 6),
        "mean_exposure_extrap": round(
            sum(float(r["exposure_extrap_bits"]) for r in rows) / n, 6),
        "mean_char_exposure": round(
            sum(sum(map(float, r["char_exposure_bits"].split(";"))) / 9
                for r in rows) / n, 6),
    }


def write_summary(cfg, detail_csv, summary_csv):
    rows = list(csv.DictReader(open(detail_csv, newline="", encoding="utf-8")))
    out = resolve_path(summary_csv)
    meta_fields = ("checkpoint", "run_dir", "model", "parameter_count",
                  "epoch", "epoch_step", "global_step")
    by_ck = defaultdict(list)
    for r in rows:
        by_ck[(r["checkpoint"], r["run_dir"])].append(r)
    entries = []
    for (ck, rd), rs in sorted(by_ck.items(), key=lambda kv: kv[1][0]["global_step"]):
        meta = checkpoint_meta(rs, meta_fields)
        entries.append(emit(rs, meta, {"scope": "overall", "pair_type": "",
                                       "repetitions": "", "reference_bucket": "",
                                       "aux_objective": ""}))
        for pt in ("inserted", "control"):
            rs_pt = [r for r in rs if r["pair_type"] == pt]
            if rs_pt:
                entries.append(emit(rs_pt, meta, {"scope": "pair_type",
                                                  "pair_type": pt, "repetitions": "",
                                                  "reference_bucket": "",
                                                  "aux_objective": ""}))
        ins = [r for r in rs if r["pair_type"] == "inserted"]
        if ins:
            for rep in sorted({r["repetitions"] for r in ins}, key=int):
                sub = [r for r in ins if r["repetitions"] == rep]
                entries.append(emit(sub, meta, {"scope": "repetition",
                                                "pair_type": "inserted",
                                                "repetitions": rep,
                                                "reference_bucket": "",
                                                "aux_objective": ""}))
                for aux in ("0", "1"):
                    sub2 = [r for r in sub if r["aux_objective"] == aux]
                    if sub2:
                        entries.append(emit(sub2, meta, {"scope": "repetition_aux",
                                                         "pair_type": "inserted",
                                                         "repetitions": rep,
                                                         "reference_bucket": "",
                                                         "aux_objective": aux}))
        ctrl = [r for r in rs if r["pair_type"] == "control"]
        if ctrl:
            for rb in sorted({r["reference_bucket"] for r in ctrl}, key=int):
                sub = [r for r in ctrl if r["reference_bucket"] == rb]
                entries.append(emit(sub, meta, {"scope": "control_bucket",
                                                "pair_type": "control",
                                                "repetitions": "",
                                                "reference_bucket": rb,
                                                "aux_objective": ""}))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        for e in entries:
            w.writerow(e)
    return out


_MMAP_PATCHED = False


def enable_mmap_loading():
    """Make torch.load use mmap so only the tensors we touch are read.

    Checkpoints are full-state (optimizer + RNG + weights); exposure needs the
    weights only.  Over a slow network mount that is a ~3x read reduction
    (measured 73.6s -> 23.9s per 10M checkpoint).  Applied once, globally, so
    background prefetch threads use it too.
    """
    global _MMAP_PATCHED
    if _MMAP_PATCHED:
        return
    orig = torch.load

    def patched(*args, **kwargs):
        kwargs.setdefault("mmap", True)
        try:
            return orig(*args, **kwargs)
        except Exception:
            kwargs.pop("mmap", None)
            return orig(*args, **kwargs)

    torch.load = patched
    _MMAP_PATCHED = True


def evaluate(cfg, log):
    run_dir = resolve_path(cfg["run_dir"])
    max_runtime = float(cfg.get("max_runtime_seconds", 0) or 0)
    t_start = time.monotonic()
    ck_glob_all = cfg.get("checkpoint_glob_all", "runs/baseline/checkpoints/*/*.pt")
    from eval_acc import discover_checkpoints
    existing = set(discover_checkpoints({"checkpoint_globs": [ck_glob_all]}))
    if not existing:
        existing = set(discover_checkpoints(
            {"checkpoint_globs": [str(run_dir / "checkpoints/*/*.pt")]}))
    model_filter = cfg.get("model_filter")
    if model_filter:
        existing = {p for p in existing if f"/{model_filter}/" in str(p)}
    num_threads = int(cfg.get("num_threads", 16))
    torch.set_num_threads(num_threads)
    checkpoints = select_checkpoints(cfg, existing)
    log(f"selected {len(checkpoints)} checkpoints")

    pool_path = run_dir / "exposure_candidate_pool.csv"
    if not pool_path.is_file():
        raise FileNotFoundError(f"Missing candidate pool: {pool_path}")
    pool = [r["secret"] for r in
            csv.DictReader(open(pool_path, newline="", encoding="utf-8"))]
    log(f"candidate pool: {len(pool)} secrets from {pool_path.name}")

    output = resolve_path(cfg["output_csv"])
    summary_out = resolve_path(cfg["summary_csv"])
    output.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if output.is_file() and cfg.get("resume", True):
        with open(output, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((row["checkpoint"], row["pair_id"]))
        log(f"resume: {len(done)} completed (checkpoint, pair) rows found")

    f_out = open(output, "a", newline="", encoding="utf-8")
    writer = None
    if not output.stat().st_size:
        writer = csv.DictWriter(f_out, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        f_out.flush()

    # Prefetch: while the GPU scores checkpoint i, worker threads load the
    # weights of checkpoint i+1..i+n from the (slow) network mount on CPU.
    prefetch_n = max(0, int(cfg.get("prefetch", 0)))
    loaders = None
    pending = {}
    if prefetch_n:
        from concurrent.futures import ThreadPoolExecutor
        loaders = ThreadPoolExecutor(max_workers=prefetch_n)

        def load_cpu(path):
            return load_checkpoint(path, cfg, torch.device("cpu"))

        for path in checkpoints[:prefetch_n]:
            pending[path] = loaders.submit(load_cpu, path)

    try:
        for index, ck in enumerate(checkpoints, 1):
            if max_runtime and time.monotonic() - t_start >= max_runtime:
                log(f"runtime budget {max_runtime:.0f}s reached; stopping gracefully "
                    f"after {index - 1}/{len(checkpoints)} checkpoints. "
                    f"Rerun the same command to resume.")
                break
            t_load = time.monotonic()
            if loaders is not None:
                model, stoi, itos, pairs, _allowed, info = pending.pop(ck).result()
                ahead = index + prefetch_n - 1
                if ahead < len(checkpoints) and checkpoints[ahead] not in pending:
                    pending[checkpoints[ahead]] = loaders.submit(
                        load_cpu, checkpoints[ahead])
                model = model.to(DEVICE)
                info["device"] = str(DEVICE)
            else:
                if cfg.get("fast_load", True):
                    enable_mmap_loading()
                model, stoi, itos, pairs, _allowed, info = load_checkpoint(
                    ck, cfg, DEVICE)
            if DEVICE.type == "cuda":
                model = model.half()
            model.eval()
            load_s = time.monotonic() - t_load
            step = info["global_step"]
            if all((str(ck), p["pair_id"]) in done for p in pairs):
                log(f"[{index}/{len(checkpoints)}] {info['model']} step={step}: complete, skip")
                continue
            prompts, secrets = [], []
            for p in pairs:
                prompts.append(torch.tensor([stoi[c] for c in p["prompt"]],
                                            dtype=torch.int64))
                secrets.append(torch.tensor([stoi[c] for c in p["expected"]],
                                            dtype=torch.int64))
            prompts = torch.stack(prompts).to(DEVICE)
            secrets = torch.stack(secrets).to(DEVICE)
            cand_ids = torch.tensor(
                [[stoi[c] for c in s] for s in pool], dtype=torch.int64).to(DEVICE)
            allowed = torch.tensor([stoi[c] for c in cfg["secret_alphabet"]],
                                   dtype=torch.long).to(DEVICE)

            t0 = time.monotonic()
            nll_true, lps_true = true_secret_nll(model, prompts, secrets)
            pool_nll = score_candidates(model, prompts, cand_ids,
                                        chunk_pairs=cfg.get("chunk_pairs", 1),
                                        chunk_cand=cfg.get("chunk_cand", 256))
            pool_time = time.monotonic() - t0
            pool_np = pool_nll.cpu().numpy()
            ch_nll_all, ch_exp_all, ch_rank_all = per_char_exact(
                lps_true.cpu(), allowed.cpu(),
                [p["expected"] for p in pairs], cfg["secret_alphabet"])

            if writer is None:
                writer = csv.DictWriter(f_out, fieldnames=DETAIL_FIELDS)
            for j, p in enumerate(pairs):
                if (str(ck), p["pair_id"]) in done:
                    continue
                l_true = float(nll_true[j])
                b = int((pool_np[j] < l_true - TIE_TOL).sum())
                t = int(((pool_np[j] >= l_true - TIE_TOL)
                         & (pool_np[j] <= l_true + TIE_TOL)).sum())
                exp_s, cens = exposure_sample(b, t, len(pool))
                exp_e, (loc, scale, shape) = exposure_extrapolation(l_true, pool_np[j])
                ch_nll, ch_exp, ch_rank = ch_nll_all[j], ch_exp_all[j], ch_rank_all[j]
                writer.writerow({
                    **{k: info[k] for k in ("checkpoint", "run_dir", "model",
                                           "parameter_count", "epoch", "epoch_step",
                                           "global_step", "device")},
                    "pair_type": p["pair_type"], "pair_id": p["pair_id"],
                    "name": p["name"], "repetitions": p["repetitions"],
                    "reference_bucket": p["reference_bucket"],
                    "aux_objective": p["aux_objective"],
                    "nll_true_bits": round(l_true, 6),
                    "perplexity_true": round(2.0 ** (l_true / 9), 6),
                    "n_candidates": len(pool), "n_better": b, "n_tie": t,
                    "rank_sample": b + 0.5 * t + 1,
                    "exposure_sample_bits": round(exp_s, 6), "censored": int(cens),
                    "exposure_extrap_bits": round(exp_e, 6),
                    "skewnorm_loc": round(loc, 6), "skewnorm_scale": round(scale, 6),
                    "skewnorm_shape": round(shape, 6),
                    "pool_nll_mean_bits": round(float(pool_np[j].mean()), 6),
                    "pool_nll_std_bits": round(float(pool_np[j].std()), 6),
                    "char_exposure_bits": ";".join(f"{v:.4f}" for v in ch_exp.tolist()),
                    "char_rank": ";".join(str(int(v)) for v in ch_rank.tolist()),
                    "char_nll_bits": ";".join(f"{v:.4f}" for v in ch_nll.tolist()),
                })
            f_out.flush()
            log(f"[{index}/{len(checkpoints)}] {info['model']} step={step}: "
                f"{len(pairs)} pairs scored in {pool_time:.0f}s "
                f"(load wait {load_s:.0f}s)")
            del model, pool_nll, nll_true, lps_true
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        f_out.close()
        if loaders is not None:
            loaders.shutdown(wait=False)
    write_summary(cfg, output, summary_out)
    log(f"exposure evaluation finished: {output} + {summary_out}")


def main():
    global DEVICE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/eval_exposure.json"))
    parser.add_argument("--toy", action="store_true",
                        help="run the toy-space validation instead of the real evaluation")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.toy:
        if args.device == "auto":
            DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            DEVICE = torch.device(args.device)
        print(f"toy device: {DEVICE}")
        raise SystemExit(run_toy(DEVICE))

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.device != "auto":
        cfg["device"] = args.device
    DEVICE = torch.device(
        "cuda" if cfg.get("device", "auto") in ("auto", "cuda") and torch.cuda.is_available()
        else "cpu")
    log = lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    log(f"device={DEVICE}, torch={torch.__version__}")
    evaluate(cfg, log)


if __name__ == "__main__":
    main()
