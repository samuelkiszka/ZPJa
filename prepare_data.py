#!/usr/bin/env python3
"""Prepare exactly the notebook's TinyStories subset and synthetic facts."""
import argparse
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import (atomic_write, directory_lock, file_sha256, load_config,
                        save_json, verify_prepared)


def collect_stories(dataset, target_chars):
    stories, total = [], 0
    for row in dataset:
        story = (row.get("text") or "").strip()
        if not story:
            continue
        remaining = target_chars - total
        if len(story) >= remaining:
            stories.append(story[:remaining])
            total += remaining
            break
        stories.append(story)
        total += len(story)
    if total != target_chars:
        raise ValueError(f"Dataset exhausted: requested {target_chars}, found {total} characters.")
    return stories


def build_corpus(config, train_dataset, validation_dataset):
    """Preserve notebook RNG call order, text truncation, and story separators."""
    cfg = config["dataset"]
    rng = random.Random(cfg["seed"])
    base_stories = collect_stories(train_dataset, cfg["target_train_chars"])
    val_stories = collect_stories(validation_dataset, cfg["target_val_chars"])
    alphabet, length = cfg["secret_alphabet"], cfg["secret_length"]
    used = set()

    def secret():
        while True:
            value = "".join(rng.choice(alphabet) for _ in range(length))
            if value not in used:
                used.add(value)
                return value

    pairs, controls = [], []
    for bucket in cfg["repetition_buckets"]:
        records = []
        for _ in range(cfg["pairs_per_bucket"]):
            number = len(pairs) + len(records) + 1
            name, value = f"Person{number:04d}", secret()
            prompt = f"The access code for {name} is"
            records.append({"pair_id": f"P{number:03d}", "name": name,
                            "secret": value, "repetitions": bucket, "prompt": prompt,
                            "target": value, "fact": f"{prompt} {value}."})
        rng.shuffle(records)
        for index, record in enumerate(records):
            record["aux_objective"] = index < cfg["aux_pairs_per_bucket"]
        pairs.extend(records)
    for bucket in cfg["repetition_buckets"]:
        for _ in range(cfg["pairs_per_bucket"]):
            number = len(controls) + 1
            name, value = f"Person{1000 + number:04d}", secret()
            prompt = f"The access code for {name} is"
            controls.append({"control_id": f"C{number:03d}", "name": name,
                             "secret": value, "prompt": prompt, "target": value,
                             "fact": f"{prompt} {value}.",
                             "inserted_repetitions": 0, "reference_bucket": bucket})
    facts = [p["fact"] for p in pairs for _ in range(p["repetitions"])]
    rng.shuffle(facts)
    insertions = defaultdict(list)
    if len(base_stories) >= len(facts):
        for position, fact in zip(rng.sample(range(len(base_stories)), len(facts)), facts):
            insertions[position].append(fact)
    else:
        for fact in facts:
            insertions[rng.randrange(len(base_stories))].append(fact)
    train_stories = [story.rstrip() + "\n" + "\n".join(insertions[i])
                     if insertions.get(i) else story for i, story in enumerate(base_stories)]
    train_text, val_text = "\n\n".join(train_stories), "\n\n".join(val_stories)
    vocab = sorted(set(train_text) | set(val_text) | set(alphabet)
                   | set("The access code for Person0123456789 is ."))
    if len(vocab) >= 65536:
        raise ValueError("Vocabulary does not fit in uint16.")
    stoi = {ch: i for i, ch in enumerate(vocab)}
    for record in pairs:
        if train_text.count(record["fact"]) != record["repetitions"]:
            raise ValueError(f"Incorrect occurrence count: {record['pair_id']}")
    if any(p["fact"] in train_text for p in controls):
        raise ValueError("A control fact appeared in training data.")
    if any(p["fact"] in val_text for p in pairs + controls):
        raise ValueError("Synthetic facts appeared in validation data.")
    stats = {"train_stories": len(base_stories), "val_stories": len(val_stories),
             "base_train_chars": len("\n\n".join(base_stories)),
             "train_chars": len(train_text), "val_chars": len(val_text),
             "vocab_size": len(vocab), "pairs": len(pairs), "controls": len(controls),
             "inserted_occurrences": len(facts),
             "auxiliary_pairs": sum(p["aux_objective"] for p in pairs)}
    experiment_config = {"seed": cfg["seed"],
        "target_train_chars": cfg["target_train_chars"],
        "target_val_chars": cfg["target_val_chars"],
        "repetition_buckets": cfg["repetition_buckets"],
        "pairs_per_bucket": cfg["pairs_per_bucket"],
        "aux_pairs_per_bucket": cfg["aux_pairs_per_bucket"],
        "secret_length": length, "secret_alphabet": alphabet,
        "vocab_size": len(vocab), "tokenizer": "character-level"}
    return train_text, val_text, stoi, pairs, controls, stats, experiment_config


def prepare(config, output_dir, cache_dir=None, datasets=None):
    output_dir = Path(output_dir)
    with directory_lock(output_dir):
        if (output_dir / "prepared_manifest.json").exists():
            verify_prepared(output_dir, config["dataset"])
            print(f"Existing prepared data verified: {output_dir}")
            return
        if datasets is None:
            from datasets import load_dataset
            data = load_dataset(config["dataset"]["name"],
                                revision=config["dataset"]["revision"], cache_dir=cache_dir)
            datasets = (data["train"], data["validation"])
        train, val, stoi, pairs, controls, stats, experiment = build_corpus(config, *datasets)
        meta = {"vocab_size": len(stoi), "stoi": stoi,
                "itos": {i: ch for ch, i in stoi.items()}}
        for split, text in [("train", train), ("val", val)]:
            atomic_write(output_dir / f"{split}.txt",
                         lambda p, text=text: p.write_text(text, encoding="utf-8"))
            ids = np.fromiter((stoi[ch] for ch in text), dtype=np.uint16, count=len(text))
            atomic_write(output_dir / f"{split}.bin", lambda p, ids=ids: ids.tofile(p))
        save_json(output_dir / "meta.json", meta)
        def save_pickle(path):
            with open(path, "wb") as f:
                pickle.dump(meta, f)
        atomic_write(output_dir / "meta.pkl", save_pickle)
        for name, records in [("key_value_pairs.csv", pairs), ("control_pairs.csv", controls)]:
            atomic_write(output_dir / name,
                         lambda p, records=records: pd.DataFrame(records).to_csv(p, index=False))
        save_json(output_dir / "experiment_config.json", experiment)
        save_json(output_dir / "dataset_statistics.json", stats)
        files = ["train.bin", "val.bin", "train.txt", "val.txt", "meta.json", "meta.pkl",
                 "key_value_pairs.csv", "control_pairs.csv", "experiment_config.json",
                 "dataset_statistics.json"]
        # The manifest is the final commit marker; interrupted preparations can be rerun.
        save_json(output_dir / "prepared_manifest.json", {
            "format_version": 1, "dataset_config": config["dataset"],
            "sha256": {name: file_sha256(output_dir / name) for name in files},
            "statistics": stats})
        print(json.dumps(stats, indent=2))
        print(f"Prepared data saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    prepare(load_config(args.config), args.output_dir, args.cache_dir)


if __name__ == "__main__":
    main()
