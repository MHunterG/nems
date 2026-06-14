# Running AlphaZero on a rented GPU

Tested against fast pipeline (`experiments/alphazero_loop_fast.py`).
Estimated 5-6h wall, ~$2 on a $0.34/hr RTX 4090.

## 1. Prep instance (vast.ai SSH session)

```bash
# Python deps
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch numpy sympy

# Verify CUDA
.venv/bin/python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. Sync project + corpus

From your local machine (Mac):

```bash
# Upload code (zip first to avoid scp glob mess)
cd /path/to/nems
tar -czf nems.tar.gz eml/ policy/ search/ experiments/ tests/ pyproject.toml
scp nems.tar.gz user@<vast-host>:~/

# Upload corpus (~354 MB)
scp /tmp/corpus_a2_k15_inf.jsonl user@<vast-host>:/tmp/

# Upload starting ckpt (~3 MB)
scp /tmp/transformer_v4.pt user@<vast-host>:/tmp/
```

On the instance:

```bash
tar -xzf nems.tar.gz
cd nems  # or wherever it extracted
```

## 3. Quick smoke (~1 min)

Verify everything's wired:

```bash
.venv/bin/python -u experiments/alphazero_loop_fast.py \
    --iterations 1 --targets-per-iter 10 --sims 50 --mcts-batch 32 \
    --epochs 1 --k-max 11 \
    --out /tmp/smoke.pt
```

Expect: ~10-15s wall, `# device=cuda`, some `found=N/10` line.

## 4. Full training run (~5h, ~$2)

```bash
nohup .venv/bin/python -u experiments/alphazero_loop_fast.py \
    --iterations 30 \
    --targets-per-iter 1000 \
    --sims 800 \
    --mcts-batch 64 \
    --epochs 2 \
    --batch-size 256 \
    --k-min 5 --k-max 15 \
    --fp16 --compile \
    --out /tmp/transformer_v5_full.pt \
    > /tmp/alphazero.log 2>&1 &
echo $! > /tmp/alphazero.pid
tail -f /tmp/alphazero.log
```

Notes:
* `--fp16` enables CUDA autocast (skip if it crashes — older drivers may have bf16 issues)
* `--compile` runs `torch.compile()` — first call slow (~30s), subsequent fast
* `nohup ... &` survives SSH disconnect
* `--targets-per-iter 1000` is the key knob: more positives per iter → better
  signal. Drop to 500 if budget tight.
* `--sims 800` is AlphaZero-standard. 400 also workable (~2× faster, slightly
  weaker policy refinement).

Per-iter wall on 4090:
* sims=800, batch=64, 1000 targets ≈ **10-12 min**
* 30 iterations ≈ **5-6 hours**

Each iter snapshots to `/tmp/transformer_v5_full_iter{N}.pt`. Restart on crash:

```bash
.venv/bin/python -u experiments/alphazero_loop_fast.py \
    --init /tmp/transformer_v5_full_iter15.pt \
    --iterations 15 \
    ...
```

## 5. Eval after run

Either modify `experiments/eval_v5.py` to point at `/tmp/transformer_v5_full.pt`
or pass via env:

```bash
.venv/bin/python -u experiments/eval_v5.py \
    | tee /tmp/v5_full_eval.log
```

To attempt paper-timeout targets (Hypot, Avg, sqrt(2)):

```bash
TRANSFORMER_CKPT=/tmp/transformer_v5_full.pt \
.venv/bin/python -u experiments/hunt_timeout_targets.py \
    | tee /tmp/v5_full_timeouts.log
```

## 6. Sync results back

```bash
# From your local machine
scp user@<vast-host>:/tmp/transformer_v5_full.pt /tmp/
scp user@<vast-host>:/tmp/alphazero.log /tmp/
scp user@<vast-host>:/tmp/v5_full_*.log /tmp/
```

Then destroy the instance to stop billing.

## Tuning knobs (if first run underperforms)

* **Lower `--sims` to 400** — half the per-iter time, see if iter-count
  compensates with more total iterations.
* **Higher `--mcts-batch` (128, 256)** — only useful if avg-batch ≪ batch
  in logs (means many leaves are terminal).
* **`--temperature` in alphazero_loop_fast** — currently fixed at 1.0; lower
  (0.5) would make MCTS more decisive.
* **`--k-max 15` vs 13** — corpus targets up to K=15 (denser positives) but
  longer-horizon games. Try both.

## What "working" looks like

Logs at iter N should show found-rate trending UP, not down:

```
iter 1:  found=200/1000  (random init signal)
iter 5:  found=350/1000
iter 10: found=500/1000
iter 20: found=700/1000
iter 30: found=850/1000  ← convergence
```

If found-rate plateaus or regresses for 3+ iters → terminate, tune knobs.
If iter 1 already <50/1000 → init checkpoint may be bad; investigate.
