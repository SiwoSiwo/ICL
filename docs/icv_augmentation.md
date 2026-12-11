# ICV-guided demonstration augmentation (experimental method)

## Scope

Pipeline:

1. Select **five total seeds** with TopK+CoNE for an explicit unlabeled query,
   or accept an already selected labeled seed pool with `--seed-examples`.
2. Extract a generation-oriented contrast vector from those seeds.
3. Steer the frozen language model while generating candidate demonstration texts.
4. Merge accepted candidates with the original seeds to reach a target demo count.

Entry point: `experiments/run_icv_augmentation.py`.
Implementation: `src/augmentation/icv.py`.

Automatic selection uses the existing `src/selection/topk_cone.py` selector.
There is no downstream query evaluation or automatic semantic label verification.
The existing scaling experiment is unchanged and does **not** automatically
consume the generated pool.

Reference: [In-context Vectors (ICV)](https://github.com/shengliu66/ICV),
Liu et al., ICML 2024, [paper](https://arxiv.org/abs/2311.06668).
Relevant upstream code: `tasks/base.py::obtain_icv`, `utils/pca.py`, and
`utils/llm_layers.py::ICVLayer`. Attribution/license: `LICENSES/ICV.txt`.

This is an **ICV-inspired adaptation for example generation**, not an exact
reproduction of ICV's style-transfer tasks, and not a claim that the extracted
vector has been established to encode only task information.

For **100 distinct labeled training queries**, shared-model execution, stage
checkpoints and seed-level aggregate accuracy, use the separate
[100-query batch entry point](icv_multiquery.md). Its default is 1600 prediction
records; it excludes the whole query batch from all candidate/generated pools.

## Automatic seed selection: TopK + CoNE

TopK+CoNE is query-specific, not a global ranking of training examples. Supply
`--selection-query "unlabeled input"` or `--selection-query-file query.txt`.
The file is UTF-8 plain text containing one query, not JSON and not a gold label.

Candidate source:

- Default: `load_train_without_holdout` for this task, optionally limited with
  `--candidate-limit`. This can require a dataset download and reserves the
  task's carved validation split where applicable.
- `--candidate-examples pool.json`: a local labeled pool in the JSON format
  below, avoiding automatic dataset download. No train/test provenance can be
  inferred from a user file; provide training data only.

Selection procedure:

1. Exclude normalized exact matches of the query and `--exclude-texts`; dedupe
   training candidates and reject conflicting labels. At least five distinct
   eligible candidates must remain. File inputs use the strict JSON validator,
   which rejects duplicate input rows before filtering.
2. Embed raw input texts with the direct-transformers MiniLM helper. Default
   `--embedding-device cpu` avoids loading another GPU-resident model. Use
   `--embedding-model ./minilm-local` for your existing offline model.
3. Retrieve the most similar `--retrieve-k 30` inputs by cosine similarity.
4. Re-rank those candidates with the project's CoNE continuation NLL:
   `-log p(formatted_unlabeled_query | formatted_labeled_demo + separator)`.
   Lower is better; return `--num-seed-examples 5`. These are **five total
   examples**, not five per class. This operational score is not a proof of
   high downstream effectiveness and is not label-distribution Shannon entropy.
5. Save `selected_seeds.json`, then extract the vector from those selected seeds.

Retrieval uses raw input embeddings, while CoNE uses task-formatted labeled
demos and the formatted query without its answer. Candidate contexts do not
include chat wrapping or the global task instruction, following the existing
selector's plain continuation scoring interface. CoNE reuses the loaded Llama
with `--cone-batch-size 1`, not the selector's default auxiliary GPT-2 model.
The default `--cone-max-length 1024` is conservative for GPU memory; oversize
pairs cause an error rather than silently truncating away the demonstration.
Scoring disables the unused KV cache and computes continuation-token losses in
chunks of 64 positions, avoiding full-sequence float32 log-softmax copies.
MiniLM loads before the 8B model so invalid local embedding paths fail early.

`selected_seeds.json` records query, source indices, similarity, NLL, shortlist,
model settings, exclusions, and an eligible-pool digest. Original-file indices
refer to the unfiltered input order (training-pool indices refer to the loaded
pool order). The query is also excluded from accepted synthetic outputs.
Changing queries changes the selected seeds, vector, and synthetic pool: run
one new output directory per query. This is a query-aware generation protocol,
not a task-wide pool reusable without checking the evaluation design.

Only represented seed labels are expanded. Five Banking77 seeds can cover at
most five of 77 labels; do not interpret the resulting pool as class-balanced
coverage of the entire task. All models and hyperparameters must be selected
without final query gold labels.

## Optional input: externally selected examples

`--seed-examples seeds.json` bypasses selection and cannot be combined with a
selection query or a candidate file. It retains the original manual workflow.

JSON may be a list or an object with an `examples` list:

```json
{
  "examples": [
    {"id": "train-123", "text": "An enjoyable movie.", "label": "positive"},
    {"id": "train-456", "text": "An awful movie.", "label": "very negative"}
  ]
}
```

Extra fields such as selection scores and source indices are preserved on the
original examples. Input texts must be nonempty and unique after conservative
case/whitespace/Unicode normalization. Labels must match the task registry.

Supported text-generation templates:

- `sst5`: `very negative`, `negative`, `neutral`, `positive`, `very positive`.
- `banking77`: string numeric IDs `"0"` through `"76"`, **not intent names**,
  matching this project's task registry. The generation prompt maps each ID to
  its intent in `src/datasets/banking77.py`.
- `agnews`: `World`, `Sports`, `Business`, `Technology`.

`examples/icv/selected_sst5.json` is a small handwritten **format/smoke example**,
not a selected high-effectiveness pool and not valid evidence for effectiveness.

Do not include evaluation queries in the seed pool. Optionally use
`--exclude-texts queries.json`, accepting a JSON list of strings or
`{"examples": [{"text": "..."}]}`. Seed overlap causes an error; exact-text
matches among generated candidates are rejected. This is not semantic leakage
or near-duplicate detection. Use disjoint provenance and audit generated data.

## How the vector is defined

For each seed `(x_i, y_i)`, the default constructs two completed generation
conversations with **the same assistant text** `x_i`:

- Source: generic request to write an input text -> `x_i`.
- Target: request to write a text for this task and label `y_i` -> `x_i`.

For SST-5, for example, the target asks for a movie review of the requested
sentiment. Banking77 uses the particular intent meaning, not the full classifier
instruction that asks the model to output a numeric answer.

The tokenizer's chat template is used by default. Pass `--plain-prompts` only
when deliberately using plain-text prompts. In chat mode, the last token may be
an end-of-turn marker; it is still conditioned on the complete seed response.
The exact serialized pairs are saved in `extraction_pairs.json`.

At each selected decoder block, capture the last-token output (before the final
backbone norm for the last block). Concatenate selected layers and compute:

```text
delta_i = H(target_i) - H(source_i)
```

Supported aggregations:

- `--aggregation icv` (default): `mean(delta) + first_PC(centered_deltas)`.
  This follows the rank-one mean-plus-PC construction in upstream `obtain_icv`.
  Unlike upstream's SVD pivot sign convention, the PC is oriented toward the
  average target-minus-source delta, with a deterministic tie break.
- `--aggregation mean`: average delta, useful as a simpler ablation.
- `--aggregation pca`: first centered PC, oriented as above.

Single-example or zero-variance PCA groups fall back to the mean. Zero/nonfinite
aggregate directions cause an error rather than random-vector substitution.
PCA across all selected layers runs on CPU float32. The direction is reshaped to
`[selected_layers, hidden_size]`.

Vector scope:

- `--vector-scope global`: one direction pooled across selected seeds.
- `--vector-scope label`: a separate direction for each represented label.

The default contrast may capture task, label, instruction/style, and prompt
length differences. Its usefulness is a hypothesis to test, not guaranteed.
For custom contrasts, each seed can supply both `source` and `target` strings.
They replace the default pair **verbatim**, without chat wrapping. Save the full
serialized conversations yourself if desired. Directions always use
`H(target) - H(source)`; include an intentional shared readout position.

## Activation intervention

The model remains frozen. Temporary hooks transform the output of each selected
block's `mlp` using the ICV-style norm-preserving update:

```text
u = normalize(h)
v = normalize(vector_for_this_layer)
factor = 1 + max(0, cosine(h, -v))
h_new = norm(h) * normalize(u + alpha * factor * v)
```

The intervention covers **all positions during prompt prefill and subsequent
cached decoding**, following the upstream implementation's behavior. It does
not steer only response positions. Float32 intermediates are cast back to the
original activation dtype, including bfloat16. Hooks are removed on success or
exception; model parameters are not updated.

`--layers all` selects all blocks; `--layers 12,13,14,15` selects a subset using
zero-based indices. Only explicit Llama-like HF architectures with
`model.layers[*].mlp` are supported; there is no unsafe ModuleList guessing.

`--alpha 0` bypasses intervention exactly and is the key generation baseline.
Extraction still runs so extraction setup and artifacts remain comparable.

## Paired generation stability: alpha=0 versus 0.01

Entry point: `experiments/run_icv_paired_generation.py`. This freezes **exactly
five already selected seeds**, loads Llama once, extracts the vector once, and
runs both alphas over generation seeds 42–46. It needs neither MiniLM nor a new
training-pool selection. No new runtime dependency is required.

Observed on one real 8B pilot: all-layer `alpha=0.1` caused severe repetitive
output; `0` and `0.01` produced fluent short outputs. This is not evidence that
0.01 improves label fidelity or downstream classification. The original CLI's
0.1 default is unchanged and should not be interpreted as a validated setting.

After syncing the new code to AutoDL, run this single-line command from the
project root, using the **original** selected seed file (not combined.json):

```bash
python -m experiments.run_icv_paired_generation --dataset sst5 --seed-examples "results/icv/sst5_check_20261210_181732/selected_seeds.json" --generation-seeds 42 43 44 45 46 --alphas 0 0.01 --target-shots 10 --torch-dtype bfloat16 --device cuda --output-dir "results/icv/sst5_paired_$(date +%Y%m%d_%H%M%S)"
```

For only three generation seeds, use `--generation-seeds 42 43 44`. Use
`--model /path/to/llama` if your checkpoint is in an independent local directory.
Do not reinstall the working AutoDL environment.

### Pairing protocol

- Each condition proposes five new texts: 5 generation seeds × 2 alphas × 5
  slots = **50 candidate texts**, plus the same five originals in each pool.
- The labels cycle deterministically over represented classes. For this seed
  pool: neutral, positive, very positive, neutral, positive. Both alphas share
  the same per-slot prompt, reference rotation, and sampling seed.
- A per-slot seed is derived from generation-seed and slot by a recorded SHA256
  mapping. Resetting RNG at each slot prevents different output lengths from
  shifting later random streams. It does **not** guarantee cross-device or
  cross-version bitwise reproducibility.
- There are **no replacement attempts** after rejection. A failed slot stays
  failed, so both conditions get the same attempt budget. This differs from
  the original CLI's adaptive fill-to-count protocol and RNG schedule; do not
  expect the new seed-42 outputs to reproduce the earlier pilot verbatim.
- `target-shots=10` means five seeds plus five proposed slots, not a guarantee
  of ten accepted examples. Each condition retains `combined.complete=false`
  if any of its proposed texts fail. Root `manifest.execution_complete=true`
  means the planned study finished; `all_pools_complete` separately records
  whether all pools reached ten accepted examples. Exit code 2 indicates at
  least one incomplete pool, not necessarily a crashed study.
- Exact duplicate rejection is within each condition against seeds, earlier
  accepted texts, and exclusions. The same output across conditions is allowed.
  The original query is automatically excluded if present as `query` in the
  selected-seeds snapshot. Otherwise provide all held-out queries through
  `--exclude-texts`; the script cannot infer omitted provenance.

### Outputs and review

At the root of the new output directory:

- `manifest.json`: configuration, trial plans, execution/error status.
- `selected_seeds.json`, `vectors.pt`, `extraction_pairs.json`: shared frozen inputs.
- `summary.csv`: one row per generation seed/alpha, including acceptance,
  truncation, duplicate/exclusion and empty counts/rates.
- `aggregate.csv`: rate means and sample standard deviations over generation
  seeds. `paired_deltas.csv`: intervention minus alpha=0 for each generation seed.
- `report.md`: mechanical summary and annotation instructions.
- `review_blind.csv`: all attempts, **including rejected texts**, in shuffled
  order without alpha/seed. `review_key.csv`: hidden mapping back to conditions.
- `seed_*_condition_*`: each condition's attempt trace and generated/combined
  outputs. Condition indices follow the alpha order in the command.

Wait for `execution_complete=true` before filling the review CSV: incremental
exports during the run may reorder review IDs. Give only `review_blind.csv` to
reviewers; keep `review_key.csv` hidden until annotation finishes. Suggested fields:

| Field | Values |
|---|---|
| `fluency_0_1_2` | 0=broken/repetitive, 1=noticeably awkward, 2=fluent |
| `on_task_0_1` | 0=not a suitable task input, 1=suitable |
| `label_matches_0_1_u` | 0=mismatch, 1=matches requested label, u=uncertain |
| `inferred_label` | Most plausible SST-5 label, if assessable |
| `notes` | Intensity ambiguity, copying, near-duplicate text, etc. |

The requested label is visible, so this is condition-blind label checking,
not an independent label-blind gold annotation. If practical, have another
reviewer assign sentiment labels without seeing the requested label.
The repeated-trigram fraction is only a descriptive repetition proxy; it is
not a fluency score or near-duplicate detector. Exact-copy filters also do not
establish label correctness. Report label uncertainty separately rather than
counting it as correct. Do not score only accepted survivors.

This is an exploratory study of generation randomness for **one query-specific
seed pool**, not generalization across queries or seed pools. Seed 42 was
already used in debugging. Five seeds × five texts is small: do not infer a
significant task-level benefit or claim downstream accuracy gains from this test.

## Restart correctly with a labeled training query (recommended pilot)

The earlier `examples/icv/query_sst5.txt` query was handwritten for generation
smoke testing, not a labeled SST-5 row. Training-sourced demonstrations have
labels, but do not supply a gold label for that separate query. Keep the old
results as generation-debugging evidence, not labeled classification evidence.

Use `experiments/run_icv_labeled_query_pilot.py` to start a fresh study with a
**dataset-labeled training query**, as distinct from the earlier hand-written
query. One command runs all stages after the new code is synced to AutoDL:

```bash
python -m experiments.run_icv_labeled_query_pilot --dataset sst5 --query-seed 42 --candidate-limit 200 --retrieve-k 30 --seeds 42 123 456 789 2026 --target-shots 10 --embedding-model "./minilm-local" --device cuda --torch-dtype bfloat16 --output-dir "results/icv/sst5_labeled_$(date +%Y%m%d_%H%M%S)"
```

Protocol:

1. Load the **full** task train split and sample **one query only once**, using
   `--query-seed 42` (separate from construction seeds), without conditioning on
   its label or scores. `--query-index N` optionally fixes an index into the
   loader-returned pool, not necessarily a raw Hub row number. Save text, gold
   label, split, index semantics and pool hash in `query.json`; put **text only**
   in `query.txt`. This query and its gold label remain fixed throughout.
2. Exclude **all normalized exact matches** of that query from the full training
   candidate pool, deduplicate, and fail on conflicting labels.
3. For **each** construction seed (defaults: **42, 123, 456, 789, 2026**), sample
   up to 200 eligible candidates using a separate RNG stream. Save candidates
   with their original `train_pool_index` in `seed_SEED/candidates.json`.
   Run TopK+CoNE for that seed, selecting five demos and saving
   `seed_SEED/selection/selected_seeds.json`. The selection CLI has target-shots=5,
   so it generates no synthetic texts in this stage.
4. For that same seed, extract from **its** selected five demos, then generate
   paired alpha=0/0.01 pools under `seed_SEED/paired/`. Each augmented pool is
   those same five originals followed by its own five generated demos. Within
   the seed, both alphas share vectors, labels, references, prompts and per-slot
   sampling seeds; only alpha changes. Do not use another seed's originals.
5. Evaluate 0-shot **once**, and each of TopK+CoNE, alpha0 and alpha0.01 **once
   per seed**: **1 + 3 x 5 = 16 evaluation rows**, not 20 or 100. Gold is passed
   through `--query-example query.json` **only to evaluation**. Record predicted
   label, gold label and `correct` (0/1) for every row. Summarize each demo method
   over its five seeds: metric Mean ± sample Std, `n_correct` and
   `accuracy=n_correct/5`. 0-shot has one hit/miss, with sample Std N/A.

Outputs:

```text
query.json, query.txt        # one fixed query; only JSON contains gold
study_manifest.json         # construction protocol, seeds, expected 16 rows
pipeline.json               # commands, return codes and final execution status
seed_42/                    # likewise seed_123, seed_456, seed_789, seed_2026
  candidates.json
  selection/selected_seeds.json
  paired/                   # vectors, matched alpha pools, per-seed blind review
 evaluation/                # report.md, per_seed.csv (16 rows), summary.csv, etc.
```

Different seeds may select overlapping or even identical demos; do not force
artificial diversity. `--candidate-limit 0` uses all candidates and deterministic
TopK+CoNE will generally not vary across seeds; generation can still vary. The
pipeline warns when the full eligible pool is used. `--seed` remains an alias
for `--query-seed`; `--generation-seeds` is an alias for `--seeds` in this runner,
where a seed controls candidate construction **and** paired generation.

Model stages run as sequential subprocesses, so weights from one stage are
released before the next stage. Runtime dependencies and the 4090-oriented
bf16/batch-size-1 scoring setup are unchanged. MiniLM uses CPU. A local Llama
checkpoint can be provided with `--model /path/to/llama`.

`pipeline.json` records stage commands, return codes, completion and errors.
`study_manifest.construction_complete` means all per-seed selection/generation
stages returned successfully, not that evaluation has finished.
A nonzero stage stops the pipeline and preserves its partial outputs; there is
no overwrite/resume. If generation returns 2 because a pool is incomplete,
evaluation does not proceed silently on fewer demos. `--prepare-only` saves the
query, candidates and planned commands without running any model stages.

The gold label is **not** used to select demos, extract vectors, generate texts,
or build the classification query prompt. The evaluation checks annotation
text/dataset against the saved construction query before loading a model.
Exclusion is conservative exact-text normalization, not semantic deduplication.

This is still one training query excluded from its demonstrations, **not an
independent held-out dataset test**. Repeating construction seeds measures
candidate-selection/generation variability for this query, not variation over
independent test queries. The correctness mean is its hit rate across five
seed-specific pools; it can only be 0%, 20%, 40%, 60%, 80%, or 100%.
Use validation/test queries for subsequent confirmation after choosing settings.
Do not reuse old handwritten-query pools by merely replacing their query field.

## Evaluate the paired pools on their construction query

Entry point: `experiments/evaluate_icv_paired_pools.py`. This scores saved pools
without generating new texts, reselecting seeds, shuffling demos, or applying
activation intervention to classification. `--paired-dir` accepts the new
multiseed pilot root or an older frozen-demo paired-generation directory.
The new protocol compares:

| Condition | Demos | Evaluation rows | Variation across seeds |
|---|---:|---:|---|
| `zero_shot` | 0 | 1 | None; fixed query |
| `topk_cone` | 5 originals in selection order | 5 | Seed-specific candidate sampling/selection |
| `alpha0` | That seed's 5 originals + 5 alpha=0 texts | 5 | Selection and generation |
| `alpha001` | That seed's 5 originals + 5 alpha=0.01 texts | 5 | Selection and generation |

Older studies still use their original shared five demos for all seeds: the
evaluator does not retroactively turn them into seed-specific selections.

Run from the AutoDL project root **after syncing the new evaluation code**:

```bash
python -m experiments.evaluate_icv_paired_pools --paired-dir "results/icv/sst5_paired_20261210_194249" --embedding-model "./minilm-local" --device cuda --torch-dtype bfloat16 --scoring-batch-size 1 --output-dir "results/icv/sst5_eval_$(date +%Y%m%d_%H%M%S)"
```

This uses the causal model ID in the generation manifest; an independent local
checkpoint can be passed with `--model /path/to/llama`. MiniLM uses CPU by default.
`--skip-similarity` avoids MiniLM and leaves similarity metrics missing.
No datasets or external query labels are downloaded.

The handwritten construction query has **no supplied gold label**:

> The performances are convincing, although the story loses momentum near the end.

By default, gold-dependent metrics are missing rather than guessed. Supply
`--query-label "YOUR_INDEPENDENT_LABEL"` only after independently annotating it
with a valid task label. Do not choose this label from the model's prediction.
The supplied label is used only after scoring and never enters the query prompt.
Alternatively, `--query-example query.json` accepts a saved object with
`dataset`, `text`, `label`, and optional provenance. It verifies exact query text
and dataset matching, preserves the annotation in the evaluation JSON, and
cannot be combined with `--query-label`. The labeled-query pipeline uses this
option automatically.
For this one query, `correct_mean` is the hit rate across generated pools, **not
an estimate of SST-5 dataset accuracy**. Zero label uncertainty is not assumed.

Classification matches `run_figure_disturb_scale.py` by default: task instruction,
blank-line-separated formatted demonstrations and query, **plain** prompting,
and sum-token conditional log-likelihood of each label string. Optional
`--use-chat-template` wraps this whole classification prompt in one user message;
this is a different protocol and is recorded. Softmax is normalized only over
candidate label strings, not calibrated semantic class probabilities.

The script validates all pools as complete, original demos/order as equal
**within each seed**, and paired generation prompts/RNG seeds as matched. For
new multiseed studies it also checks the fixed query across every child study,
selection source hashes, selected-demo membership in each saved candidate pool,
candidate seed provenance, and absence of the query from candidates/demos. It fails instead of silently truncating a scoring prompt.
Use `--max-length` to explicitly adjust the context budget (default 2048).

Outputs in a new/empty directory:

- `report.md`: **Mean ± sample Std (ddof=1)**, full label-probability table and
  prediction counts. Metrics: correct, gold probability, true margin, entropy,
  JS divergence vs 0-shot, average MiniLM similarity; also record prompt length,
  demo count and maximum label probability in CSV.
- `per_seed.csv`: **16 evaluation rows**: one seedless 0-shot row plus five
  rows for each demo method. Includes gold/predicted labels and `correct` (0/1).
- `summary.csv`: four conditions with metric means/stds, `n_evaluations`,
  `n_correct`, `accuracy` and unique-prompt counts. A single observation's sample
  Std is missing (N/A), not an invented zero.
- `paired_deltas.csv`, `paired_summary.csv`: per-seed and Mean ± Std differences
  for TopK+CoNE minus 0-shot, each augmented pool minus TopK+CoNE, and
  alpha=0.01 minus alpha=0. These are **20 derived difference rows**, not 20
  extra model evaluations; the same single 0-shot score is the reference for
  all five TopK+CoNE-vs-0-shot differences.
- `evaluation.json`: unrounded scores, probabilities, exact prompts and demos,
  source artifact SHA256 hashes, configuration and completion/error status.

Identical prompts are scored once and their cached score may be reused. New
multiseed studies have **16 evaluation records**, at most 16 distinct prompts;
older frozen-pool studies normally have 12 distinct prompts but still 16 records.
0-shot occurs only once and has no sample Std. TopK+CoNE Std can be zero if its
selected prompts coincide or its scores coincide across seeds, but it is no
longer a fixed baseline by design in the new protocol. There is no stochastic
label sampling at classification; variation is in demo construction. Five vs ten demos confounds example count/length and
label frequencies. Only the two augmented conditions match nominal demo and
label budgets. This is a descriptive pilot, not a significance/generalization
study or independent confirmation after parameter tuning on this query.

## Commands on AutoDL

This method uses the causal LM for extraction, CoNE, and generation. Automatic
TopK retrieval also uses MiniLM; the `--seed-examples` bypass does not need it.
The default training candidate source can download the dataset; a candidate JSON
file avoids that. Llama needs a local checkpoint/cache or a working Hub
connection and its usual access authorization.

Use the existing AutoDL environment that successfully ran the scaling experiment;
there is no new runtime dependency for this method. Avoid reinstalling the old
`requirements-lock.txt` over that working environment: it pins different Torch,
Transformers, and Hub versions. Keep the previously fixed `Brotli>=1.2.0`.
Check the environment and CUDA from the project root:

```bash
python -m pip check
python -c "import torch, transformers; print('torch:', torch.__version__); print('transformers:', transformers.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
python -m experiments.run_icv_augmentation --help
```

Synchronize all new method files to AutoDL first; `git pull` alone only obtains
committed and pushed files. `--help` verifies that the entry module and imports
are present, but does not load models or validate GPU memory.

Start with an automatic-selection smoke run. Use `--device cuda` to require a
GPU rather than silently falling back to a slow CPU run:

```bash
export HF_ENDPOINT=https://hf-mirror.com
python -m experiments.run_icv_augmentation --dataset sst5 --selection-query-file examples/icv/query_sst5.txt --embedding-model ./minilm-local --candidate-limit 200 --num-seed-examples 5 --retrieve-k 30 --target-shots 10 --alpha 0.1 --torch-dtype bfloat16 --device cuda --cone-batch-size 1 --output-dir results/icv/sst5_topk_cone_smoke
```

The default Llama Hub ID reuses a compatible existing HF cache; a custom local
checkpoint directory must be passed explicitly with `--model /path/to/llama`.
Downloading the gated checkpoint still requires a valid authorized HF token.
A successful smoke run ends with `wrote ...combined.json` and the combined JSON
has `complete: true`, five seeds, and five generated examples. An exhausted
attempt budget produces exit code 2 and `complete: false` with partial results;
this is not a successful complete run. Use a new output directory for each run.

For a full training candidate pool, remove `--candidate-limit 200`. For a local
pool instead, add `--candidate-examples data/sst5_train_pool.json`. To generate
100 combined demos for a query:

```bash
python -m experiments.run_icv_augmentation --dataset sst5 --selection-query-file query.txt --embedding-model ./minilm-local --num-seed-examples 5 --retrieve-k 30 --target-shots 100 --alpha 0.1 --seed 42 --torch-dtype bfloat16 --device cuda --cone-batch-size 1 --output-dir results/icv/sst5_topk_cone_100
```

The following bypasses selection and uses the handwritten format sample:

```bash
export HF_ENDPOINT=https://hf-mirror.com
python -m experiments.run_icv_augmentation --dataset sst5 --seed-examples examples/icv/selected_sst5.json --target-shots 10 --alpha 0.1 --torch-dtype bfloat16 --output-dir results/icv/sst5_smoke_alpha01
```

Replace the sample file with your selected seed pool for real generation:

```bash
python -m experiments.run_icv_augmentation --dataset sst5 --seed-examples data/selected_sst5.json --target-shots 100 --alpha 0.1 --seed 42 --torch-dtype bfloat16 --output-dir results/icv/sst5_100_alpha01
```

For Banking77:

```bash
python -m experiments.run_icv_augmentation --dataset banking77 --seed-examples data/selected_banking77.json --target-shots 100 --alpha 0.1 --seed 42 --torch-dtype bfloat16 --output-dir results/icv/banking77_100_alpha01
```

A seed pool with 10 originals and `--target-shots 100` requests 90 new accepted
texts, not 100 new texts. Originals may not exceed the target. New examples are
allocated approximately equally over **labels present in the seed pool**, not
all task labels; the original imbalance is not corrected. Include coverage of
all labels you intend to augment. Label-wise vectors with only one seed use
that seed's mean delta, not an informative multi-example PCA estimate.

By default generation includes up to two same-label original texts as references.
They rotate across attempts; generated texts are never recycled as seeds.
`--context-per-label 0` removes these textual references (task/label instructions
remain), allowing a vector-only-reference ablation.

Useful parameters:

| Argument | Default | Meaning |
|---|---|---|
| `--alpha` | 0.1 | Intervention strength; 0 is the no-intervention control |
| `--vector-scope` | global | global or label-specific directions |
| `--aggregation` | icv | icv, mean, pca |
| `--layers` | all | Decoder blocks to extract and steer |
| `--context-per-label` | 2 | Original reference texts in generation prompt |
| `--temperature` | 0.8 | 0 for greedy decoding |
| `--top-p` | 0.95 | Sampling nucleus |
| `--max-new-tokens` | 128 | Maximum generated length per attempt |
| `--max-attempts` | 5 x requested new count | Stop if unique usable candidates are insufficient |
| `--max-extraction-tokens` | 1024 | Reject longer contrast inputs; no silent truncation |
| `--max-input-tokens` | 2048 | Reject longer generation prompts; reduce reference count if needed |
| `--model` | meta-llama/Llama-3.1-8B-Instruct | Hub ID or existing local directory |

Use a new/empty output directory for each run. This version does not resume a
partially generated run. Short generation and one-at-a-time extraction keep
memory lower than long many-shot scoring. A bf16 8B model's weights alone take
about 15 GiB; MiniLM defaults to CPU. On a 24GB 4090 use batch size 1 and keep
these short input limits; generating 100 demos runs one at a time rather than
allocating a single 100-demo context. Actual CUDA peak memory and compatibility
with the AutoDL machine must still be verified there.

Local verification used Python 3.11, CPU Torch 2.15.0, Transformers 5.24.0,
Datasets 5.2.0, Sentence Transformers 6.3.0, and Hub 2.4.0. The offline suite
passed 148 tests (one optional matplotlib test skipped). Two independent-process
checks loaded saved tiny Llama/BERT checkpoints without model mocks and ran
TopK+CoNE, chat-template extraction, bfloat16 steering, cached generation, and
output writing for SST-5 and Banking77. This verifies the code path, not 8B
semantic quality, network downloads, or the 4090's actual memory usage.

## Outputs and validity

- `selected_seeds.json`: the selected seed pool, scores, and selection provenance;
  in manual mode, a snapshot of supplied seeds. Its SHA-256 is recorded as
  `seed_file_sha256` in the combined output.
- `vectors.pt`: CPU float32 vectors, selected layer IDs, config, reference.
  Load your own artifact with `torch.load(path, weights_only=True)`.
- `extraction_pairs.json`: exact source/target prompts per seed.
- `attempts.jsonl`: prompt, decoded text, requested label, acceptance/rejection.
- `generated.json`: accepted synthetic candidates with provenance and counts.
- `combined.json`: original seeds followed by accepted synthetic candidates.
- `combined_prompt.txt`: classification instruction and formatted combined demos,
  without any query. No activation steering is needed to use these texts later.

Accepted means nonempty, not an exact duplicate/excluded text, and not stopped
by the output token budget before an EOS/end-of-turn token. It does **not** mean
semantically valid, on-task, label-correct, or free of near duplicates.
Generated labels have `label_status: requested_unverified`. The model can ignore
the prompt, produce explanations, or generate the wrong class. Inspect and/or
add an independent validation stage before treating the pool as labeled data.

If the attempt budget is exhausted, partial outputs have `complete: false` and
the process returns exit code 2. Generation exceptions save partial summaries
with the error and are re-raised. Extraction errors fail before generation.
There is no synthetic/random-embedding fallback and no repetition padding to
pretend the target was reached.

For fair evaluation, keep query sets, seed pools, prompts, generation budgets,
reference count, and random seeds fixed across alpha settings. Compare at least:

1. Original seed pool only.
2. Repeated original seeds at the same demo count (and report token counts).
3. Ordinary generation (`alpha=0`).
4. ICV-guided generation (`alpha>0`).

The strongest claim requires downstream query accuracy/margins and label-quality
checks, not just successful generation. Do not tune alpha using the final test
query labels. Cross-alpha sample sets will diverge under sampling even with the
same seed, so report multiple generation seeds for substantive conclusions.

## Offline implementation checks

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest tests/test_icv_augmentation.py -q
```

Tests use a real tiny random Llama, not 8B weights, to check five-seed TopK+CoNE
selection with query exclusion and real LM scoring, extraction without
LM-head allocation, aggregation, cached decoding, bf16-preserving intervention,
exact alpha-zero identity, hook cleanup, exclusion/deduplication, and complete /
partial artifacts. They establish implementation behavior, not research efficacy.
