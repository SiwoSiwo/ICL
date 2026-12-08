# Figure-disturbance scaling experiment on AutoDL

The default embedding model is the Hub ID `sentence-transformers/all-MiniLM-L6-v2`.
To use a downloaded model, pass `--embedding-model ./minilm-local` explicitly.
Placing the model in the project directory alone does not change the default.

Run the commands below from the ICL project root. If `huggingface-hub` was
previously downgraded to 0.23.5, restore a version compatible with the reported
`transformers==5.27.0` environment first:

```bash
python -m pip install --upgrade 'huggingface-hub>=2.4.0,<3.0'
python -m pip check
git pull --ff-only
export HF_ENDPOINT=https://hf-mirror.com
```

Download MiniLM from Hugging Face (or its mirror), not GitHub. This step
requires network access and Git LFS. Run the clone command only if the target
directory does not already exist. Download only the safetensors weights to
avoid fetching other model export formats:

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://hf-mirror.com/sentence-transformers/all-MiniLM-L6-v2 minilm-local
git -C minilm-local lfs pull --include='model.safetensors'
```

The directory must contain real model weights, configuration and tokenizer
files, including `model.safetensors`, `config.json`, and `vocab.txt`. A Git LFS
pointer file is not a downloaded checkpoint. If the directory was cloned
earlier with LFS downloads skipped, the `git lfs pull` command above completes
the weights download.

Optionally check local embedding loading on CPU before loading Llama:

```bash
python -c "from experiments.run_figure_disturb_scale import MiniLMEmbedder; e = MiniLMEmbedder('./minilm-local', device='cpu'); v = e.encode(['hello world']); print(v.shape)"
```

For the real MiniLM checkpoint, this prints `(1, 384)`. Local directories are
resolved before short Hub aliases and loaded with `local_files_only=True`.
Loading failures stop the experiment; random embeddings are never substituted.

Run the smoke test, preserving its outputs separately from the full run:

```bash
python experiments/run_figure_disturb_scale.py \
  --datasets sst5 --num-experiments 2 \
  --embedding-model ./minilm-local \
  --torch-dtype bfloat16 --scoring-batch-size 1 \
  --output-dir results/smoke
```

The log should show `local_files_only=True` for MiniLM. Successful completion
logs `finished experiment 2/2` and the CSV/JSON output paths. The CSV has 2 rows
and 45 columns with the default six shot counts.

The local path only makes MiniLM loading offline. Llama and the datasets still
need cached files or network access, and Llama needs its usual access token.
The experiment loads MiniLM before Llama so missing embedding files fail early.
The bfloat16 and scoring batch size settings reduce memory use; actual GPU
memory requirements still depend on prompt lengths.

After the smoke test succeeds, run both datasets:

```bash
python experiments/run_figure_disturb_scale.py \
  --datasets sst5 banking77 --num-experiments 100 \
  --embedding-model ./minilm-local \
  --torch-dtype bfloat16 --scoring-batch-size 1
```
