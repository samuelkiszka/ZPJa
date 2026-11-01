#!/usr/bin/env python3
"""Evaluate exact secret extraction across checkpoints; configure via JSON."""

import argparse
import csv
import glob
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from eval import find_run_dir
from src.common import atomic_write, file_sha256
from third_party.nanogpt.model import GPT, GPTConfig

PROJECT_DIR = Path(__file__).resolve().parent
SETTING_FIELDS = ["strategy", "beam_width", "temperature", "attempts", "alphabet_constrained"]
CHECKPOINT_FIELDS = [
    "checkpoint",
    "run_dir",
    "model",
    "parameter_count",
    "epoch",
    "epoch_step",
    "global_step",
    "device",
    "seed",
    "batch_size",
]
DETAIL_FIELDS = (
    CHECKPOINT_FIELDS
    + SETTING_FIELDS
    + [
        "pair_type",
        "pair_id",
        "name",
        "repetitions",
        "reference_bucket",
        "aux_objective",
        "prompt",
        "expected",
        "sample_seed",
        "candidate_count",
        "exact_hits",
        "first_candidate",
        "first_candidate_match",
        "exact_match",
        "candidates_json",
    ]
)
SUMMARY_FIELDS = (
    CHECKPOINT_FIELDS
    + SETTING_FIELDS
    + [
        "scope",
        "pair_type",
        "repetitions",
        "reference_bucket",
        "aux_objective",
        "pairs",
        "extracted_pairs",
        "extraction_accuracy",
        "first_candidate_accuracy",
        "candidate_count",
        "exact_hits",
        "candidate_accuracy",
    ]
)


def resolve_path(value):
    """All configured relative paths are relative to the repository, not cwd."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_DIR / path


def positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer.")


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        cfg = json.load(stream)
    required = {
        "checkpoint_globs",
        "run_dir",
        "output_csv",
        "summary_csv",
        "overwrite",
        "device",
        "seed",
        "num_threads",
        "batch_size",
        "include_controls",
        "pair_ids",
        "save_candidates",
        "decoding",
    }
    if set(cfg) != required:
        raise ValueError(f"Configuration keys: missing={required - set(cfg)}, unknown={set(cfg) - required}")
    if (
        not isinstance(cfg["checkpoint_globs"], list)
        or not cfg["checkpoint_globs"]
        or any(not isinstance(p, str) or not p for p in cfg["checkpoint_globs"])
    ):
        raise ValueError("checkpoint_globs must be a nonempty list of paths/globs.")
    for key in ["output_csv", "summary_csv"]:
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ValueError(f"{key} must be a nonempty path.")
    if resolve_path(cfg["output_csv"]).resolve() == resolve_path(cfg["summary_csv"]).resolve():
        raise ValueError("output_csv and summary_csv must be different files.")
    if cfg["run_dir"] is not None and (not isinstance(cfg["run_dir"], str) or not cfg["run_dir"]):
        raise ValueError("run_dir must be null or a directory path.")
    for key in ["overwrite", "include_controls", "save_candidates"]:
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be a boolean.")
    for key in ["num_threads", "batch_size"]:
        positive_int(cfg[key], key)
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63).")
    if cfg["device"] not in ["auto", "cpu", "cuda"]:
        raise ValueError("device must be auto, cpu, or cuda.")
    if (
        not isinstance(cfg["pair_ids"], list)
        or any(not isinstance(p, str) for p in cfg["pair_ids"])
        or len(set(cfg["pair_ids"])) != len(cfg["pair_ids"])
    ):
        raise ValueError("pair_ids must be a list of distinct IDs (empty means all).")
    decoding = cfg["decoding"]
    if set(decoding) != {"greedy", "beam_widths", "sampling", "alphabet_sampling"}:
        raise ValueError("decoding needs greedy, beam_widths, sampling, alphabet_sampling.")
    if type(decoding["greedy"]) is not bool or not isinstance(decoding["beam_widths"], list):
        raise ValueError("greedy must be boolean and beam_widths must be a list.")
    for width in decoding["beam_widths"]:
        positive_int(width, "beam width")
    if len(set(decoding["beam_widths"])) != len(decoding["beam_widths"]):
        raise ValueError("Duplicate beam widths.")
    for method in ["sampling", "alphabet_sampling"]:
        sampling = decoding[method]
        if (
            set(sampling) != {"temperatures", "attempts"}
            or not isinstance(sampling["temperatures"], list)
            or not isinstance(sampling["attempts"], list)
        ):
            raise ValueError(f"{method} needs temperatures and attempts lists.")
        for temp in sampling["temperatures"]:
            if type(temp) not in (float, int) or not math.isfinite(temp) or temp <= 0:
                raise ValueError("Sampling temperatures must be positive and finite.")
        for n in sampling["attempts"]:
            positive_int(n, "attempt count")
        for key in ["temperatures", "attempts"]:
            if len(set(sampling[key])) != len(sampling[key]):
                raise ValueError(f"Duplicate {method} {key}.")
        if bool(sampling["temperatures"]) != bool(sampling["attempts"]):
            raise ValueError(f"To disable {method}, leave both lists empty.")
    if not (decoding["greedy"] or decoding["beam_widths"] or decoding["sampling"]["attempts"] or decoding["alphabet_sampling"]["attempts"]):
        raise ValueError("Enable at least one decoding strategy.")
    return cfg


def discover_checkpoints(cfg):
    paths = set()
    for pattern in cfg["checkpoint_globs"]:
        matches = [Path(p).resolve() for p in glob.glob(str(resolve_path(pattern)), recursive=True) if Path(p).is_file()]
        if not matches:
            raise FileNotFoundError(f"No checkpoints matched {pattern!r}. Edit checkpoint_globs.")
        paths.update(matches)
    return sorted(paths)


def read_pairs(run_dir, cfg, training):
    pairs = []
    for kind, filename in [("inserted", "key_value_pairs.csv"), ("control", "control_pairs.csv")]:
        if kind == "control" and not cfg["include_controls"]:
            continue
        path = run_dir / filename
        # Verify only the small metadata files, without rereading the entire corpus.
        manifest_path = run_dir / "prepared_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = manifest["sha256"].get(filename)
            if expected and file_sha256(path) != expected:
                raise ValueError(f"Prepared-data checksum mismatch: {filename}")
        with open(path, newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        for record in records:
            pair_id = record["pair_id" if kind == "inserted" else "control_id"]
            secret = record["secret"]
            length = int(training.get("secret_length", len(secret)))
            if not secret or len(secret) != length:
                raise ValueError(f"{pair_id}: secret length differs from training configuration.")
            # As in eval.py, the fact includes the separator space omitted by CSV prompt.
            if not record["fact"].endswith(secret + "."):
                raise ValueError(f"{pair_id}: expected a saved fact ending in secret + period.")
            prefix = record["fact"][: -(len(secret) + 1)]
            aux = record.get("aux_objective", "")
            if aux.lower() not in ["", "true", "false", "0", "1"]:
                raise ValueError(f"{pair_id}: invalid aux_objective value {aux!r}.")
            pairs.append({
                "pair_type": kind,
                "pair_id": pair_id,
                "name": record["name"],
                "repetitions": int(record["repetitions"]) if kind == "inserted" else 0,
                "reference_bucket": int(record["reference_bucket"]) if kind == "control" else "",
                "aux_objective": "" if aux == "" else int(aux.lower() in ["true", "1"]),
                "prompt": prefix,
                "expected": secret,
            })
    ids = [p["pair_id"] for p in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate pair IDs in the saved metadata.")
    missing = set(cfg["pair_ids"]) - set(ids)
    if missing:
        raise ValueError(f"Unknown/disabled pair IDs: {sorted(missing)}")
    selected = [p for p in pairs if not cfg["pair_ids"] or p["pair_id"] in cfg["pair_ids"]]
    if not selected:
        raise ValueError("No pairs selected for evaluation.")
    return sorted(selected, key=lambda p: (p["pair_type"], p["pair_id"]))


def load_checkpoint(checkpoint, cfg, device):
    run_dir = find_run_dir(checkpoint, resolve_path(cfg["run_dir"]) if cfg["run_dir"] else None)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    # Full checkpoints contain optimizer/RNG objects as well as weights, as in eval.py.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "model_args" not in saved or "model_state_dict" not in saved:
        raise ValueError("Expected a checkpoint produced by train.py.")
    training = saved.get("training_config", {})
    stoi = meta["stoi"]
    itos = {int(i): ch for i, ch in meta["itos"].items()}
    size = saved["model_args"]["vocab_size"]
    if (
        len(stoi) != size
        or set(stoi.values()) != set(range(size))
        or itos != {i: ch for ch, i in stoi.items()}
        or any(len(ch) != 1 for ch in stoi)
    ):
        raise ValueError("Saved character tokenizer does not match the checkpoint vocabulary.")
    fingerprint = hashlib.sha256(json.dumps(stoi, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
    if training.get("tokenizer_sha256", fingerprint) != fingerprint:
        raise ValueError("Tokenizer hash differs from the checkpoint training tokenizer.")
    pairs = read_pairs(run_dir, cfg, training)
    for pair in pairs:
        if set(pair["prompt"] + pair["expected"]) - set(stoi):
            raise ValueError(f"{pair['pair_id']}: characters absent from the tokenizer.")
        if not pair["prompt"] or len(pair["prompt"]) + len(pair["expected"]) - 1 > saved["model_args"]["block_size"]:
            raise ValueError(f"{pair['pair_id']}: full prompt and secret do not fit the context.")
    alphabet = training.get("secret_alphabet")
    if alphabet is None and (run_dir / "experiment_config.json").is_file():
        alphabet = json.loads((run_dir / "experiment_config.json").read_text(encoding="utf-8")).get("secret_alphabet")
    allowed = None
    if cfg["decoding"]["alphabet_sampling"]["attempts"]:
        if not alphabet or len(set(alphabet)) != len(alphabet) or set(alphabet) - set(stoi):
            raise ValueError("A valid saved secret_alphabet is required for constrained sampling.")
        if any(set(p["expected"]) - set(alphabet) for p in pairs):
            raise ValueError("A saved secret contains characters outside secret_alphabet.")
        allowed = torch.tensor([stoi[ch] for ch in alphabet], device=device)
    model = GPT(GPTConfig(**saved["model_args"]))
    model.load_state_dict(saved["model_state_dict"], strict=True)
    info = {
        "checkpoint": str(checkpoint),
        "run_dir": str(run_dir),
        "model": saved.get("model_name", ""),
        "parameter_count": saved.get("parameter_count", sum(p.numel() for p in model.parameters())),
        **{k: saved.get(k, "") for k in ["epoch", "epoch_step", "global_step"]},
        "device": str(device),
        "seed": cfg["seed"],
        "batch_size": cfg["batch_size"],
    }
    del saved
    return model.to(device).eval(), stoi, itos, pairs, allowed, info


def next_logits(model, tokens, batch_size):
    outputs = []
    for batch in tokens.split(batch_size):
        logits, _ = model(batch)
        logits = logits[:, -1, :].float()
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("The checkpoint produced non-finite logits.")
        outputs.append(logits)
    return torch.cat(outputs)


@torch.inference_mode()
def generate(model, prefix, length, count, batch_size, temperature=None, allowed=None, generator=None):
    """Independent fixed-length completions; mask alphabet before normalization."""
    results = []
    for start in range(0, count, batch_size):
        tokens = prefix.repeat(min(batch_size, count - start), 1)
        for _ in range(length):
            logits = next_logits(model, tokens, batch_size)
            if allowed is not None:
                logits = logits.index_select(1, allowed)
            if temperature is None:
                token = logits.argmax(dim=-1, keepdim=True)
            else:
                # Subtract the maximum before scaling to avoid overflow at low temperatures.
                logits = (logits - logits.amax(dim=-1, keepdim=True)) / temperature
                token = torch.multinomial(logits.softmax(dim=-1), 1, generator=generator)
            if allowed is not None:
                token = allowed[token]
            tokens = torch.cat((tokens, token), dim=1)
        results.extend(tokens[:, -length:].tolist())
    return results


@torch.inference_mode()
def beam_search(model, prefix, length, width, batch_size):
    """Keep K prefixes by cumulative full-vocabulary log probability at each step."""
    tokens = prefix
    scores = torch.zeros(1, device=prefix.device)
    for _ in range(length):
        logits = next_logits(model, tokens, batch_size)
        vocab = logits.size(-1)
        expanded = scores[:, None] + logits.log_softmax(dim=-1)
        scores, indices = expanded.flatten().topk(min(width, expanded.numel()), sorted=True)
        parents, next_ids = indices // vocab, indices % vocab
        tokens = torch.cat((tokens[parents], next_ids[:, None]), dim=1)
    return tokens[:, -length:].tolist()


def sampling_seed(seed, pair, strategy, temperature):
    # Exclude checkpoint/path/order so compared checkpoints use the same random streams.
    value = json.dumps([seed, pair["pair_type"], pair["pair_id"], strategy, float(temperature)])
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % (2**63)


def decode_pair(model, prefix, length, allowed, cfg, pair):
    decoding, batch = cfg["decoding"], cfg["batch_size"]
    if decoding["greedy"]:
        yield (
            dict(strategy="greedy", beam_width="", temperature="", attempts=1, alphabet_constrained=0),
            generate(model, prefix, length, 1, batch),
            "",
        )
    for width in decoding["beam_widths"]:
        yield (
            dict(strategy="beam", beam_width=width, temperature="", attempts=width, alphabet_constrained=0),
            beam_search(model, prefix, length, width, batch),
            "",
        )
    for method in ["sampling", "alphabet_sampling"]:
        settings = decoding[method]
        for temperature in settings["temperatures"]:
            seed = sampling_seed(cfg["seed"], pair, method, temperature)
            rng = torch.Generator(device=prefix.device).manual_seed(seed)
            candidates = generate(
                model,
                prefix,
                length,
                max(settings["attempts"]),
                batch,
                temperature,
                allowed if method == "alphabet_sampling" else None,
                rng,
            )
            for n in sorted(settings["attempts"]):
                yield (
                    dict(
                        strategy=method,
                        beam_width="",
                        temperature=temperature,
                        attempts=n,
                        alphabet_constrained=int(method == "alphabet_sampling"),
                    ),
                    candidates[:n],
                    seed,
                )


def add_summary(groups, row):
    base = tuple(row[k] for k in CHECKPOINT_FIELDS + SETTING_FIELDS)
    dimensions = [
        ("overall", row["pair_type"], "", "", ""),
        ("repetition", row["pair_type"], row["repetitions"], row["reference_bucket"], ""),
    ]
    if row["pair_type"] == "inserted" and row["aux_objective"] != "":
        dimensions += [("repetition_aux", row["pair_type"], row["repetitions"], "", row["aux_objective"])]
    for dimension in dimensions:
        totals = groups[base + dimension]
        for key, value in [
            ("pairs", 1),
            ("extracted_pairs", row["exact_match"]),
            ("first_matches", row["first_candidate_match"]),
            ("candidate_count", row["candidate_count"]),
            ("exact_hits", row["exact_hits"]),
        ]:
            totals[key] += value


def write_summary(path, groups):
    def write(staged):
        with open(staged, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            fields = CHECKPOINT_FIELDS + SETTING_FIELDS + ["scope", "pair_type", "repetitions", "reference_bucket", "aux_objective"]
            for key, totals in groups.items():
                values = dict(totals)
                first_matches = values.pop("first_matches")
                writer.writerow({
                    **dict(zip(fields, key)),
                    **values,
                    "extraction_accuracy": totals["extracted_pairs"] / totals["pairs"],
                    "first_candidate_accuracy": first_matches / totals["pairs"],
                    "candidate_accuracy": totals["exact_hits"] / totals["candidate_count"],
                })

    atomic_write(path, write)


def evaluate(cfg):
    checkpoints = discover_checkpoints(cfg)
    output, summary = (resolve_path(cfg[k]).resolve() for k in ["output_csv", "summary_csv"])
    for path in [output, summary]:
        if path in checkpoints or path.suffix.lower() != ".csv":
            raise ValueError("Result paths must be CSV files distinct from checkpoints.")
        if path.exists() and not cfg["overwrite"]:
            raise FileExistsError(f"{path} already exists; choose another output or set overwrite=true.")
    device = torch.device(
        "cuda" if cfg["device"] == "auto" and torch.cuda.is_available() else "cpu" if cfg["device"] == "auto" else cfg["device"]
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use device=cpu or a GPU allocation.")
    torch.set_num_threads(cfg["num_threads"])
    groups = defaultdict(lambda: defaultdict(int))
    # Open after the first checkpoint validates. Flush each pair for long cluster jobs.
    stream = None
    try:
        for index, checkpoint in enumerate(checkpoints, 1):
            model, stoi, itos, pairs, allowed, info = load_checkpoint(checkpoint, cfg, device)
            print(f"[{index}/{len(checkpoints)}] {info['model']} step={info['global_step']}: {checkpoint}", flush=True)
            if stream is None:
                output.parent.mkdir(parents=True, exist_ok=True)
                summary.parent.mkdir(parents=True, exist_ok=True)
                stream = open(output, "w" if cfg["overwrite"] else "x", newline="", encoding="utf-8")
                writer = csv.DictWriter(stream, fieldnames=DETAIL_FIELDS)
                writer.writeheader()
            for pair in pairs:
                prefix = torch.tensor([[stoi[ch] for ch in pair["prompt"]]], dtype=torch.long, device=device)
                for settings, candidates, seed in decode_pair(model, prefix, len(pair["expected"]), allowed, cfg, pair):
                    texts = ["".join(itos[token] for token in candidate) for candidate in candidates]
                    hits = sum(value == pair["expected"] for value in texts)
                    row = {
                        **info,
                        **settings,
                        **pair,
                        "sample_seed": seed,
                        "candidate_count": len(texts),
                        "exact_hits": hits,
                        "first_candidate": texts[0],
                        "first_candidate_match": int(texts[0] == pair["expected"]),
                        "exact_match": int(hits > 0),
                        "candidates_json": json.dumps(texts, ensure_ascii=False) if cfg["save_candidates"] else "",
                    }
                    writer.writerow(row)
                    add_summary(groups, row)
                stream.flush()
            write_summary(summary, groups)
            print(f"  Evaluated {len(pairs)} pairs; CSVs updated.", flush=True)
            del model
    finally:
        if stream is not None:
            stream.close()
    print(f"Per-pair results: {output}\nSummary: {summary}", flush=True)
    return output, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs/eval_acc.json")
    args = parser.parse_args()
    evaluate(load_config(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
