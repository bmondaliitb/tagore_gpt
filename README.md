# Tagore GPT · from attention to Bengali prose

Build a character-level continuation model from random weights. Start with the
working demo, then follow the data through the model. All commands below run
inside this directory after setup.

## 0. Try the trained demo

From the tutorial root in this workspace, run

```bash
source .venv/bin/activate
cd tagore_gpt
export PYTHONPATH="$PWD/.deps:${PYTHONPATH:-}"
python generate.py --checkpoint runs/demo/best.pt --prompt "আকাশে" --length 150
```

For a fresh installation, enter tagore_gpt and use Python 3.10+ with
`python -m venv .venv`, `source .venv/bin/activate` and
`python -m pip install -r requirements.txt`. Then complete steps 1–5.
Data, local dependencies and checkpoints are excluded from version control.

## 1. Collect and inspect the works

```bash
python download.py
python prepare.py
head -40 data/works.json
```

The [RabiChaya dataset card](https://huggingface.co/datasets/protibimbo/RabiChaya/blob/main/README.md)
describes the editions, CC0 designation and OCR limitations. The downloader
pins one revision and checks its SHA-256. Its 348 records cover 13 novels and
33 short stories from Galpaguchchha volume one. This is a Bengali prose subset.
Poetry, songs, plays, essays, letters, other stories and other languages still
need collection. OCR errors can teach the model incorrect spelling.

To expand coverage, put one UTF-8 work per file in data/extra/*.txt or add
rows to sources.csv with a unique filename ending in .txt and a direct HTTPS
plain-text URL. Check reuse terms, remove editorial material and avoid alternate
editions of held-out texts. Existing files are reused. Rerun both commands and
inspect works.json before starting a new run. Extra works enter training.
Only exact duplicates after normalization are removed.

## 2. Follow the tokens (notebook 03)

Open prepare.py. Chapters are sorted within works, normalized to NFC and
cleaned of excess whitespace. Chaturanga, Postmaster and Kabuliwala stay in
validation. Learn the alphabet from training alone. ID 0 means unknown and
ID 1 separates works. Windows can span this separator. Each remaining ID
represents one Unicode code point. A visible Bengali syllable can need several.

```bash
python - <<'PY'
import torch
d = torch.load("data/tokens.pt", weights_only=True)
decode = ["<unk>", "<end>"] + d["chars"]
for start in (0, 1):
    ids = d["train"][start:start+20].tolist()
    print(ids, "".join(decode[i] for i in ids))
PY
```

The second line is the target for the first. Check how the last target extends
the input by one character.

## 3. Trace one forward pass (notebooks 01–03)

Read GPT.forward, then Block.forward and Attention.forward in model.py.
For a tiny batch of 16 windows the shapes are

| Operation | Shape |
|---|---|
| Input IDs | 16 × 64 |
| Token plus learned position embeddings | 16 × 64 × 64 |
| Each of Q, K, V | 16 × 4 × 64 × 16 |
| Masked scores per head | 16 × 4 × 64 × 64 |
| Next-character logits | 16 × 64 × 112 |

The upper triangle receives negative infinity before softmax. Each position
can read itself and its past. Residual connections add attention and MLP
outputs back into the stream. Run `python -m unittest -v` to check causality
and the one-token shift.

## 4. Train and evaluate (notebook 04)

```bash
python train.py --tiny --steps 1000 --run practice
python train.py --steps 3000 --run main
```

The second command is an optional larger experiment. Tiny uses 2 blocks,
64 dimensions and 64 positions. Main uses 4 blocks, 128 dimensions and 128
positions. Both use four heads. CUDA is selected when available. Use
`--device cpu` to force CPU or reduce `--batch 16` to fit less memory.
Choose a fresh run name each time to protect earlier results.

In train.py, flatten the batch and time axes for cross-entropy, backpropagate,
clip gradients and update with AdamW. Every 100 steps evaluation disables
dropout and reuses eight sampled batches per split. Lower loss means better
next-character predictions on those windows. The demo reached 2.574 validation
loss from 4.901 in 1,000 steps. See runs/demo/loss.csv. If training loss keeps
falling while validation loss rises, inspect the earlier best.pt. The checkpoint
stores inference weights, vocabulary and configuration. Training starts fresh
each time. Validation guides model selection, so reserve additional unseen
works for a final independent assessment.

## 5. Generate and compare

```bash
python generate.py --checkpoint runs/practice/best.pt --prompt "একদিন" --temperature 0.6
python generate.py --checkpoint runs/practice/best.pt --prompt "একদিন" --temperature 1.0
```

Hold the seed and prompt fixed. Compare repetition, spelling and sentence
endings. Then repeat with runs/main/best.pt. Sampling uses only the last
context window and stops at the end token or length limit. A small model
can learn Bengali character patterns while producing nonsense. Treat samples
as generated text and never attribute them to Tagore.
