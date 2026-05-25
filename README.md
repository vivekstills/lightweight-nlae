# NLAE

Natural Language Autoencoder in a single PyTorch file. Hooks a transformer block, squeezes its hidden state $h$ through a discrete sequence of $L$ vocab tokens, and projects back to $\hat h$. Trained against MSE($h, \hat h$) the bottleneck text becomes a readable description of the residual stream.

ST-Gumbel during training (gradients survive the one-hot), `argmax` at eval (commits to real tokens).

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch transformers
python nlae.py
```

First call pulls GPT-2 into `~/.cache/huggingface`. The shipped script is verification-only — it intercepts, decodes, and prints. No training loop wired in:

```
  prompt    : 'The capital of France is'
  explicit  : ' the capital of the French Republic, and the capital of...'
  bottleneck: ' ".01 [*half vulnerabilities speedablishedsolid'
```

`explicit` is GPT-2's greedy completion. `bottleneck` is what tokens the NLAE picks for the last-layer hidden state — gibberish until you fit it.

## Train

```python
nlae = LightweightNLAE(base.config.n_embd, base.config.vocab_size, L=8).train()
opt  = torch.optim.AdamW(nlae.parameters(), lr=3e-4)

with ActivationHook(base.transformer.h[-1]) as hook:
    for batch in loader:
        loss = train_step(base, nlae, hook, batch, opt)
```

Base model stays frozen; only the NLAE learns.

## Gotchas

- Embedding table is intentionally not tied to `wte` — tying gives the encoder a near-identity shortcut and the bottleneck collapses.
- `model.generate()` fires the hook every step; drop the stale activation before any clean forward pass.
- Lower `L` = more interpretable, worse reconstruction. Mid layers tend to read more cleanly than the last.
