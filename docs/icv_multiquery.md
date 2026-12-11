# 100-query paired ICV evaluation

Entry point: `python -m experiments.run_icv_multiquery`.
This extends the [single-query pilot](icv_augmentation.md) without changing its
TopK+CoNE, vector extraction, fixed-slot paired generation or classification rule.
The original single-query commands remain supported.

## Protocol

Defaults: SST-5, 100 distinct labeled **training** queries, construction seeds
`42 123 456 789 2026`, 200 candidates per query/seed, raw-text Top30 retrieval,
CoNE selection of **five total demos**, and target 10-shot.

1. Before loading models, validate the training pool, deduplicate normalized
   texts, reject conflicting labels, and sample 100 unique normalized texts
   uniformly without replacement using `default_rng([query_seed, 0])`.
   Freeze the annotations, loader-returned train indices, full-pool SHA256,
   query text files, exclusions and candidate pools. No label stratification,
   prediction-based choice, replacement of failed queries or label correction.
2. Exclude **all 100 queries**, including normalized duplicate training rows,
   from **every** candidate pool and accepted synthetic output. Query gold is
   only passed to evaluation; selection/generation receive query text only.
3. Each query/seed independently samples its candidate pool without replacement
   using `default_rng([construction_seed, 1, query_train_pool_index])`.
   This stream intentionally differs from the older single-query runner's
   `[seed, 1]` stream. Full-pool mode can give identical selections across seeds;
   overlaps are not artificially forbidden.
4. Reuse the same causal model and CPU MiniLM for all sequential stages. For
   each query/seed, select its own five demos and extract its own vector.
   Paired alpha0/alpha0.01 generation keeps labels, references, prompts and
   per-slot sampling seeds fixed, with five attempts per condition. No retry
   filling. Hooks are temporary and removed before classification; model
   weights are never updated. The existing selection stage also saves an
   extraction artifact; paired generation extracts once for its two alphas.
5. Classify each query once at 0-shot, and once per seed for each demo method:

   | Condition | Shots | Default total predictions |
   |---|---:|---:|
   | zero_shot | 0 | 100 |
   | topk_cone | 5 | 500 |
   | alpha0 | 10 | 500 |
   | alpha001 | 10 | 500 |
   | Total | | **1600** |

Classification uses the same sum-token label log likelihood and plain prompt
as the pilot, scoring batch size 1 and no intervention. `--use-chat-template`
changes classification serialization explicitly. Token overflow fails instead
of truncating. Synthetic labels remain **requested/unverified**.

## Start on AutoDL

Keep the working environment and local `./minilm-local`; do not reinstall the
old dependency lock. Set the mirror/token as needed. From the project root:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

Choose and retain an output path. The two commands below run in the same shell:

```bash
OUT="results/icv/sst5_100q_$(date +%Y%m%d_%H%M%S)"
```

```bash
python -m experiments.run_icv_multiquery --dataset sst5 --num-queries 100 --query-seed 42 --candidate-limit 200 --retrieve-k 30 --seeds 42 123 456 789 2026 --target-shots 10 --embedding-model "./minilm-local" --device cuda --torch-dtype bfloat16 --output-dir "$OUT"
```

Default model: `meta-llama/Llama-3.1-8B-Instruct`. Supply `--model "/path/to/llama"`
for a standalone local checkpoint. No extra causal model is loaded for CoNE.

To freeze inputs and inspect the query list **without loading either model**,
add `--prepare-only`. Later use the **same arguments/path**, remove
`--prepare-only`, and add `--resume`. Query sampling is not repeated on resume.

## Resume and failures

Use the same command/configuration with a literal existing output directory and
`--resume` (do **not** create a fresh timestamp):

```bash
python -m experiments.run_icv_multiquery --dataset sst5 --num-queries 100 --query-seed 42 --candidate-limit 200 --retrieve-k 30 --seeds 42 123 456 789 2026 --target-shots 10 --embedding-model "./minilm-local" --device cuda --torch-dtype bfloat16 --output-dir "results/icv/sst5_100q_REPLACE_WITH_ACTUAL_TIMESTAMP" --resume
```

- Resume verifies the frozen configuration, all input hashes and every completed
  stage's artifact tree **before** loading models. Working query/candidate files
  and study settings must also match frozen inputs. Changed/corrupt successful
  outputs cause an error, not silent reuse or overwriting.
- A successful checkpoint is at **stage** granularity: selection, paired
  generation or evaluation. An interrupted stage is recomputed from its start;
  prior partial files are preserved as `STAGE.incomplete_UNIQUEID` siblings.
  Completed earlier stages are not recomputed. A completed batch resume loads
  no models.
- A completed but unsuccessful stage (e.g. return code 2 from rejected fixed
  generation slots) is recorded as failed. Other frozen queries continue;
  failures are not silently retried on ordinary resume. `--resume --retry-failed`
  retries failed stages using the **same** configuration/seeds and preserves
  their previous outputs. Deterministic mechanical rejections will probably
  recur; do not change the experiment settings mid-batch to obtain completion.
- Device/runtime/OOM errors abort the process, avoiding reuse of potentially
  poisoned CUDA state. Restart in a fresh process with `--resume` after fixing
  the environment, without changing the frozen protocol.
- Exit 0 means all planned query evaluations completed. Exit 2 means the batch
  was processed but remains incomplete. Inspect `checkpoints.json` and per-query
  generation manifests. A partial available-case summary is clearly marked
  **INCOMPLETE / PROVISIONAL**, reports completed/failed counts, and is **not**
  the planned 100-query accuracy. No query replacement or hidden denominator
  change. Only fully completed, matched queries enter partial comparisons.
- Run only one writer/process against a given output directory. Model/library
  versions and GPU hardware should stay fixed; equal seeds do not promise
  bitwise equality across environments. Large-model CUDA memory and real 8B
  quality still need verification on the actual machine.

## Outputs

```text
batch_manifest.json             # frozen config/query IDs, expected rows, input SHA256
checkpoints.json                # per-stage status, commands, hashes, errors, complete
inputs/
  queries.json                  # all 100 dataset gold annotations + provenance
  excluded_texts.json            # all query texts ONLY; no gold in generation input
  query_0000/
    query.json
    query.txt
    candidates_42.json           # also 123/456/789/2026
    study_template.json
query_0000/                     # repeated for all frozen queries
  query.json
  query.txt
  study_manifest.json
  seed_42/
    candidates.json
    selection/                  # selected seeds, extraction, provenance
    paired/                     # vector, plans/traces, both alpha pools, blind review
  evaluation/                   # same 16-row pilot outputs
aggregate/
  aggregate.json                # complete/partial status, counts, summary
  report.md
  per_query.csv                 # default 1600 prediction records + query IDs
  per_seed.csv                  # 1 baseline + 3 methods x 5 seed-level accuracies
  summary.csv                   # four methods; Mean/sample Std across seeds
  paired_deltas.csv             # 4 comparisons x 100 queries x 5 seeds (derived)
  paired_per_seed.csv            # differences averaged over queries within each seed
  paired_summary.csv             # Mean/sample Std of those seed-level differences
```

The original pilot evaluator can also read any completed `query_XXXX/` study.
Per-query paired outputs include all generation attempts and blind-review CSVs.
These need independent quality/label review; mechanical acceptance is not a
semantic validation score.

## Statistics and interpretation

For each demo method, calculate the accuracy over the same 100 queries for each
construction seed, then report the mean and **sample** Std (`ddof=1`) of those
five accuracies. The merged correct-count denominator is 500; its accuracy equals
the seed-accuracy mean when every query is complete. The 500 predictions are
**not 500 independent queries**. Zero-shot has 100 distinct query predictions,
one accuracy, and seed Std **N/A**, not an artificial zero.

Other metrics (P(gold), margin, entropy, JS, similarity, token counts) follow the
same two-level averaging. Paired deltas reuse each query's one zero-shot result,
average query-level differences within a seed, and then summarize across seeds.
The seed Std measures construction variability, **not** query-sampling
uncertainty or a confidence interval. No significance/benefit claim follows
from a small positive mean; any future bootstrap must resample whole queries
with their conditions/seeds kept paired.

This is a larger **training-pool query experiment** with the whole evaluation
batch removed from the demo pool. It is not official held-out SST-5 test
accuracy. Preserve dataset gold even for semantically questionable examples,
flag concerns separately, and use an independent validation/test set to confirm
settings chosen here. The 5-shot vs 10-shot comparisons still confound demo
count, token length and label budget; only the two alpha conditions match their
nominal demo/label budgets. The following supplement adds real-example controls.

## Add real TopK+CoNE-10 and Random-10 controls

Entry point: `python -m experiments.evaluate_icv_real_baselines`. It reads the
**original batch root** (with `batch_manifest.json`, `checkpoints.json`, `inputs/`
and per-query studies). A copied `aggregate.json` and `report.md` alone cannot
recover query/candidate/demo identities or add a paired experiment.

The supplement never changes the source or regenerates synthetic examples:

- `topk_cone10`: the ten lowest-NLL candidates from the same similarity-retrieved
  shortlist and the same per-query/per-seed candidate pool. Successful original
  selections save the **whole** shortlist's NLLs, so its Top10 is recovered
  exactly, with `(NLL, candidate position)` tie-breaking; its first five must
  reproduce the old five demos. A missing/failed selection is recomputed from
  the same frozen candidates, with the original model and CoNE settings.
- `random10`: ten distinct candidates, sampled uniformly without replacement
  from that same saved candidate pool (normally 200), in sampled order. No
  label balancing. RNG: `numpy.default_rng([construction_seed, 2,
  query_train_pool_index])`; it does not alter the candidate-sampling stream.
- Both controls use ten **real training examples**, unchanged dataset labels,
  the same batch-wide query exclusions, and the original classification scoring
  configuration. No task-vector hooks or synthetic text are used.

Stop the original batch writer before starting the supplement. Source config,
query/candidate hashes, successful selection hashes and original evaluation
provenance are checked before model loading. Checkpoint and source signatures
are frozen in the supplementary manifest; do not update/retry the source while
resuming this output. One shared Llama and CPU MiniLM serve all supplement
queries. Completed original zero-shot scores are reused; incomplete source
queries get a fresh zero-shot score under the same protocol.

For the existing AutoDL batch, after synchronizing this code:

```bash
python -m experiments.evaluate_icv_real_baselines --source-dir "results/icv/sst5_100q_20261211_192251" --output-dir "results/icv/sst5_100q_real10_controls" --prepare-only
```

Then run, keeping the same output directory:

```bash
python -m experiments.evaluate_icv_real_baselines --source-dir "results/icv/sst5_100q_20261211_192251" --output-dir "results/icv/sst5_100q_real10_controls" --resume
```

The first command loads no models. For another source, use its actual directory;
for another study, use a fresh output directory. The source must have
`target_shots=10` and `retrieve_k>=10`. Model/embedding paths and scoring settings
come from the source config. `--device` may change execution device; it is then
frozen for supplement resume. Cross-hardware bitwise identity is not promised.
After interruption use the same command with `--resume`; completed queries
are hash-checked and skipped. A running query is recomputed as a whole, preserving
its partial directory as `.incomplete_*`. Explicitly failed queries require
`--resume --retry-failed`. Runtime/device errors stop the process; resume in a
fresh process after resolving the device issue. A completed resume loads no
models. Original four-method runners retain their protocol and output format.

Outputs distinguish two denominators:

- `real_only/`: zero-shot, TopK+CoNE-10 and Random-10 on all successfully completed
  supplementary queries, including queries whose original synthetic generation
  failed. A complete default supplement has 100 queries and 1100 evaluation
  rows (100 zero-shot records, many reused, plus 1000 new real-demo records).
- `matched_six/`: the original four conditions plus the two new controls,
  restricted to exactly the same queries complete under **all six methods**.
  With 98 original successes this is 98 queries and 2548 rows, still
  **PROVISIONAL**, even if all 100 real-baseline queries finish. If every
  original and supplemental query succeeds, it is 100 queries and 2600 rows.

Each directory contains `per_query.csv`, `per_seed.csv`, `summary.csv`,
`paired_deltas.csv`, `paired_per_seed.csv` and `paired_summary.csv`. Root
`aggregate.json` / `report.md` explicitly distinguish `baseline_complete` from
`six_method_complete`, and list matched/unmatched query IDs. Per-query
`evaluation.json` saves demo identities, random order, recovered/recomputed
ranking provenance, exact scoring prompts and label scores. The exit code is 0
when real baselines finish for all queries (even if six-method results remain
incomplete), or 2 if real baselines remain incomplete.

Paired contrasts include alpha0/alpha001 minus each real 10-shot control,
TopK+CoNE-10 minus TopK+CoNE-5, TopK+CoNE-10 minus Random-10, and alpha001 minus
alpha0. Average within each seed first, then report mean and sample Std across
seeds. Use `matched_six/` when comparing synthesis to real examples; do not
compare a 100-query real-only accuracy to a 98-query synthetic accuracy.
Equal shot counts do not match token lengths, label counts or compute budgets.

## Research interpretation: discovering axes versus useful demo generation

The current activation extraction is an ICV-inspired adaptation, not evidence
that a direction isolates pure task information. [ICV (Liu et al., 2024)](https://arxiv.org/abs/2311.06668)
uses demonstration-derived activation shifts for safety, style, role-playing
and formatting. [Sampling Reveals Style (Mallavarapu and Gu, 2026)](https://arxiv.org/abs/2609.19150)
samples completions of one prompt, pools their activations and uses PCA to
identify prompt-conditional stylistic axes. Its discovery objective differs
from generating demonstrations that improve classification. The current code
does not implement that sampling-cloud procedure.

A large principal component identifies variance, not necessarily label fidelity
or downstream utility. With only five activation differences, centered PCA has
rank at most four; mixing labels can entangle sentiment strength, wording,
content and formatting. Our current source/target prompts also change several
instruction properties together. Text changes under alpha are not causal proof
of better demonstrations.

A possible **future hypothesis**, not implemented or established here, is to
extract label-discriminative, query-conditioned generation directions: compare
correct-label and matched incorrect-label conditioning on the same real text,
keep templates/positions controlled, aggregate by label, and weight by relevance
to the unlabeled query. Training-demo labels may define these contrasts; query
gold must remain excluded. Test label fidelity, novelty, relevance and downstream
paired utility separately. Choose layers, strength and weighting on independent
development data, then freeze them for a new evaluation. Retain an alpha0
control, random directions with matched strength, and real 10-shot baselines.
This is a research proposal, not a demonstrated novel method or a claim that
label-contrast directions will necessarily transfer to generation.
