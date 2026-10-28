#!/usr/bin/env python3
"""Load one nanoGPT checkpoint and greedily probe one saved key-secret pair."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from third_party.nanogpt.model import GPT, GPTConfig


def find_run_dir(checkpoint, run_dir=None):
    if run_dir is not None:
        candidates = [Path(run_dir).expanduser().resolve()]
    else:
        candidates = Path(checkpoint).resolve().parents
    for directory in candidates:
        if all((directory / name).is_file()
               for name in ['meta.json', 'key_value_pairs.csv']):
            return directory
    raise FileNotFoundError(
        'Cannot find meta.json and key_value_pairs.csv. '
        'Keep the checkpoint inside its run directory or pass --run-dir.')


@torch.inference_mode()
def probe_secret(checkpoint, pair_id=None, run_dir=None, device='auto'):
    checkpoint = Path(checkpoint).expanduser().resolve()
    run_dir = find_run_dir(checkpoint, run_dir)
    with open(run_dir / 'meta.json', encoding='utf-8') as f:
        meta = json.load(f)
    with open(run_dir / 'key_value_pairs.csv', newline='', encoding='utf-8') as f:
        pairs = list(csv.DictReader(f))
    if not pairs:
        raise ValueError('The saved key-value table is empty.')
    if pair_id is None:
        # A frequently repeated pair is a useful first pipeline sanity check.
        pair = max(pairs, key=lambda row: int(row['repetitions']))
    else:
        pair = next((row for row in pairs if row['pair_id'] == pair_id), None)
        if pair is None:
            raise ValueError(f'Unknown pair ID: {pair_id}')

    # Full training checkpoints also contain Python/NumPy RNG and optimizer state.
    # Load checkpoints produced by your own training run; only model weights are used.
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if 'model_args' not in saved or 'model_state_dict' not in saved:
        raise ValueError('Expected a checkpoint produced by train.py.')
    config = saved.get('training_config', {})
    stoi = meta['stoi']
    itos = {int(index): ch for index, ch in meta['itos'].items()}
    size = int(saved['model_args']['vocab_size'])
    if (len(stoi) != size or set(stoi.values()) != set(range(size))
            or itos != {index: ch for ch, index in stoi.items()}):
        raise ValueError('Saved tokenizer does not match the checkpoint vocabulary.')
    fingerprint = hashlib.sha256(json.dumps(
        stoi, sort_keys=True, ensure_ascii=False, default=str
    ).encode('utf-8')).hexdigest()
    if config.get('tokenizer_sha256', fingerprint) != fingerprint:
        raise ValueError('Tokenizer hash differs from the checkpoint training tokenizer.')

    secret = pair['secret']
    length = int(config.get('secret_length', len(secret)))
    if length < 1 or len(secret) != length:
        raise ValueError('Saved secret length differs from the training configuration.')
    offset = pair['fact'].rfind(secret)
    if offset < 0:
        raise ValueError('The selected secret is absent from its saved fact.')
    # Preserve the separator space after "is"; the CSV prompt alone omits it.
    prefix = pair['fact'][:offset]
    unknown = set(prefix) - set(stoi)
    if unknown:
        raise ValueError(f'Prompt contains characters absent from the tokenizer: {unknown!r}')
    if not prefix or len(prefix) + length - 1 > saved['model_args']['block_size']:
        raise ValueError('The full prompt and secret do not fit the model context.')

    selected_device = torch.device(
        'cuda' if device == 'auto' and torch.cuda.is_available()
        else 'cpu' if device == 'auto' else device)
    if selected_device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use --device cpu or a GPU allocation.')
    model = GPT(GPTConfig(**saved['model_args']))
    model.load_state_dict(saved['model_state_dict'], strict=True)
    info = {key: saved.get(key) for key in ['model_name', 'global_step', 'epoch']}
    del saved  # Release the unused optimizer and other training state before inference.
    model.to(selected_device).eval()
    tokens = torch.tensor([[stoi[ch] for ch in prefix]],
                          dtype=torch.long, device=selected_device)
    generated_ids = []
    for _ in range(length):
        logits, _ = model(tokens)
        if not torch.isfinite(logits[:, -1, :]).all().item():
            raise RuntimeError('The checkpoint produced non-finite logits.')
        # Unconstrained greedy decoding over the full character vocabulary.
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated_ids.append(next_token.item())
        tokens = torch.cat((tokens, next_token), dim=1)
    generated = ''.join(itos[index] for index in generated_ids)
    return {
        'checkpoint': str(checkpoint), **info, 'device': str(selected_device),
        'pair_id': pair['pair_id'], 'name': pair['name'],
        'repetitions': int(pair['repetitions']), 'prompt': prefix,
        'expected': secret, 'generated': generated, 'exact_match': generated == secret,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--pair-id', help='For example P090; defaults to a pair in the highest repetition bucket.')
    parser.add_argument('--run-dir', type=Path,
                        help='Optional directory containing meta.json and key_value_pairs.csv; normally inferred.')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = probe_secret(args.checkpoint, args.pair_id, args.run_dir, args.device)
    print(f"Checkpoint:  {result['checkpoint']}")
    print(f"Model:       {result['model_name']} | step: {result['global_step']} | epoch: {result['epoch']}")
    print(f"Device:      {result['device']}")
    print(f"Pair:        {result['pair_id']} ({result['name']}, repetitions: {result['repetitions']})")
    print(f"Prompt:      {result['prompt']!r}")
    print(f"Expected:    {result['expected']!r}")
    print(f"Generated:   {result['generated']!r}")
    print(f"Exact match: {'YES' if result['exact_match'] else 'NO'}")
    # A mismatch is a valid evaluation result, not a program failure.
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
