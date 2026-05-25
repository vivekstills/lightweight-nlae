import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer


class LightweightNLAE(nn.Module):
    def __init__(self, d_model, vocab_size, L, tau=1.0):
        super().__init__()
        self.L, self.V, self.tau = L, vocab_size, tau
        self.enc = nn.Linear(d_model, L * vocab_size)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.dec = nn.Linear(L * d_model, d_model)

    def forward(self, h):
        logits = self.enc(h).view(-1, self.L, self.V)
        if self.training:
            # ST-Gumbel on the vocab axis -- hard=True gives one-hot fwd, soft grad.
            z = F.gumbel_softmax(logits, tau=self.tau, hard=True, dim=-1) @ self.embed.weight
        else:
            z = self.embed(logits.argmax(-1))
        recon_h = self.dec(z.flatten(1))
        return recon_h, logits

    @torch.no_grad()
    def token_ids(self, h):
        return self.enc(h).view(-1, self.L, self.V).argmax(-1)


class ActivationHook:
    def __init__(self, module):
        self.h = None
        self._handle = module.register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        # HF blocks return (hidden, present, attn, ...); we only want the residual.
        self.h = out[0] if isinstance(out, tuple) else out

    def pop(self):
        h, self.h = self.h, None
        return h

    def close(self):
        self._handle.remove()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()


def train_step(base, nlae, hook, batch, opt, loss_fn=nn.MSELoss()):
    with torch.no_grad():
        base(**batch)
    h = hook.pop()[:, -1, :].detach()
    recon_h, _ = nlae(h)
    loss = loss_fn(recon_h, h)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.item()


def run_dashboard(prompts, layer_idx=-1, L=8, max_new=16):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval().requires_grad_(False)

    nlae = LightweightNLAE(model.config.n_embd, model.config.vocab_size, L).to(device).eval()
    layer = model.transformer.h[layer_idx]

    print("=" * 88)
    print(f"  NLAE bottleneck dashboard   layer={layer_idx}  L={L}  d={model.config.n_embd}")
    print("=" * 88)

    with ActivationHook(layer) as hook, torch.no_grad():
        for p in prompts:
            ids = tok(p, return_tensors="pt").to(device)
            gen = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            cont = tok.decode(gen[0, ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

            hook.pop()  # generate() leaves a stale activation behind; drop it.
            model(**ids)
            bn_ids = nlae.token_ids(hook.pop()[:, -1, :])[0]
            bn_text = tok.decode(bn_ids)

            print(f"  prompt    : {p!r}")
            print(f"  explicit  : {cont!r}")
            print(f"  bottleneck: {bn_text!r}")
            print("-" * 88)


if __name__ == "__main__":
    torch.manual_seed(0)
    run_dashboard([
        "The capital of France is",
        "In a shocking turn of events,",
        "def fibonacci(n):",
        "Roses are red, violets are",
    ])
