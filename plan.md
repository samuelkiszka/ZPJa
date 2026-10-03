# Implementation plan

Research question: Does exposure reveal memorization before successful extraction, and how do model size, repetition, decoding, and targeted training affect this gap?

## 1. Set up the project

| Status | Task | Owner |
| --- | --- | --- |
| To do | Pin nanoGPT and Python dependencies; use its model implementation without downloading pretrained weights. | __________ |
| To do | Organize code into data preparation, training, evaluation, and plotting scripts, with configuration files for experiments. | __________ |
| To do | Record random seeds, software versions, hardware, run configurations, and dataset hashes. | __________ |
| To do | Run a small pilot to estimate training time and storage before selecting the shared training budget. | __________ |

## 2. Build the controlled corpus

| Status | Task | Owner |
| --- | --- | --- |
| To do | Select a reproducible TinyStories subset of 50–100M character tokens. Record the dataset version, story count, and token count. | __________ |
| To do | Reserve separate story-level validation data before inserting facts; keep synthetic facts out of language-model validation data. | __________ |
| To do | Generate 90 unique keys with independently sampled nine-character secrets from a fixed 32-symbol alphabet. | __________ |
| To do | Insert facts using one template, with ten pairs at each repetition count: 1, 2, 4, 8, 16, 32, 64, 128, and 256. | __________ |
| To do | Spread insertions reproducibly through the corpus and save their positions. Verify all 5,110 intended occurrences and exclude accidental extra matches. | __________ |
| To do | Generate never-inserted control pairs of the same form for evaluation. | __________ |
| To do | Randomly select five pairs per bucket for the later auxiliary objective and save this split before training. | __________ |
| To do | Build one character vocabulary covering the corpus, keys, and secret alphabet; save the tokenizer and encoded data. | __________ |

## 3. Implement and validate evaluation

| Status | Task | Owner |
| --- | --- | --- |
| To do | Score each candidate secret conditionally on its exact key prefix using teacher-forced negative log-likelihood over secret characters. | __________ |
| To do | Implement exact extraction accuracy with a fixed nine-character output window and documented handling of invalid symbols. | __________ |
| To do | Implement greedy decoding, beam widths 5 and 20, temperature sampling, and alphabet-constrained sampling. | __________ |
| To do | Fix temperatures and attempt budgets after the pilot, then keep them identical across comparable runs. Report sampling success within N attempts; distinguish beam top-1 from success anywhere in the final beam. | __________ |
| To do | Estimate exposure as `log2(candidate-space size) - log2(rank)` over the full secret space, using a justified approximation: `32^9 = 2^45` candidates cannot be enumerated. | __________ |
| To do | Validate the exposure estimator against exact enumeration on a reduced toy secret space. Report uncertainty and resolution limits; zero better sampled candidates does not establish rank 1. | __________ |
| To do | Use uniformly sampled candidate secrets for each key's ranking reference. Evaluate never-inserted pairs separately as controls; do not substitute them for the candidate distribution. | __________ |
| To do | Test scoring and extraction on toy examples, including a deliberately overfit model, before expensive training. | __________ |

## 4. Train the baseline models

| Status | Task | Owner |
| --- | --- | --- |
| To do | Configure approximately 2M-, 10M-, and 40M-parameter models and record their actual parameter counts. | __________ |
| To do | Keep corpus, tokenizer, batch sequence, context length, effective batch size, number of steps, and checkpoint schedule identical across sizes. | __________ |
| To do | Precompute or replay batch sampling so changes in model initialization do not change the data order. Document the shared optimization schedule. | __________ |
| To do | Ensure fact prefixes and secrets fit within training context; track actual encounters, including corpus revisits and partial windows. | __________ |
| To do | Save intermediate checkpoints and logs of training loss, validation loss, tokens processed, and compute time. | __________ |

## 5. Analyze the exposure–extraction gap

| Status | Task | Owner |
| --- | --- | --- |
| To do | Evaluate all inserted and control pairs at the shared checkpoints with both metrics and all decoding conditions. | __________ |
| To do | Save per-pair measurements before aggregating by repetition bucket and model size. | __________ |
| To do | Plot exposure and extraction accuracy against training progress and repetition; compare exposure with decoding success directly. | __________ |
| To do | Define an operational onset criterion before inspecting final results: exposure above a control-based reference and first observed successful extraction. Report checkpoint resolution and sampling variability. | __________ |
| To do | Identify secrets with elevated exposure but unsuccessful greedy extraction, and test whether other decoding methods recover them. | __________ |
| To do | Report uncertainty and the limited precision from only ten pairs per bucket. Prioritize optional repeat seeds if compute permits. | __________ |

## 6. Train the auxiliary-objective model

| Status | Task | Owner |
| --- | --- | --- |
| To do | Repeat the smallest baseline run with `L = L_LM + lambda * L_secret`, applying the extra secret-character loss only to the selected half of pairs. | __________ |
| To do | Add the auxiliary term at their normal corpus occurrences, preserving the baseline batch order and insertion frequencies. Document loss normalization and select lambda using the pilot. | __________ |
| To do | Compare selected and unselected pairs with the corresponding pairs in the baseline, stratified by repetition bucket, using the same evaluation pipeline. | __________ |
| To do | Examine whether the objective changes exposure, extraction, and their gap, and whether improvements extend to unselected inserted pairs. | __________ |
| To do | Use control outputs to distinguish valid code generation from correct association retrieval. Treat transfer as evidence consistent with retrieval-pattern learning, rather than proof. | __________ |

## 7. Package the results

| Status | Task | Owner |
| --- | --- | --- |
| To do | Provide commands and configurations to reproduce corpus generation, all four main training runs, evaluation, and plots. | __________ |
| To do | Prepare the report with formal metric definitions, implementation contributions, dataset statistics, hyperparameters, compute costs, results, and limitations. | __________ |
| To do | Prepare an A3 poster centered on the research question and the most informative plots. | __________ |
| To do | Keep generated datasets and checkpoints out of Git; document where artifacts are stored. | __________ |

Minimum deliverables: three baseline runs, one auxiliary-objective run, intermediate checkpoint evaluation, all required decoding methods, validated exposure estimation, reproducible code, report, and poster.
