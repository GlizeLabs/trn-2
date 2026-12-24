"""Baseline Transformer en GPU (PyTorch) para el duelo de Tiny Shakespeare.

Misma división y misma métrica que `src/bin/lm.rs` y `examples/lmmix.rs`:
  train = [0, int(n*0.855)), val = [int(n*0.855), int(n*0.9)), test = [int(n*0.9), n)
  bits por carácter, puntuando TODOS los caracteres del tramo con contexto ≥ block/2
  (ventanas de `block` que avanzan block/2; se puntúa la segunda mitad de cada ventana).
Selección del punto de parada solo por val; test se evalúa una vez, con el mejor checkpoint.

Configuración por defecto = "baby GPT" de nanoGPT (6 capas, 6 cabezas, d=384, contexto 256,
dropout 0.2, AdamW lr 1e-3→1e-4 coseno, β2=0.99, wd 0.1, batch 64). Implementación propia.

Uso: python baselines/gpt_torch.py [--budget SEG] [--iters N] [--frac F] [--out results/LM_gpu.md]

`--data enwik8`: split estándar 90 / 5 / 5 MB. El checkpoint se elige con los primeros `--val-chars` de val
y test (5 MB) se evalúa una vez. `--accum k` divide cada lote en k micro-lotes: es el mismo gradiente
con menos memoria de GPU.
"""
import argparse, math, time, json, hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--budget", type=float, default=7200.0, help="segundos de entrenamiento (se ajusta el nº de iteraciones)")
p.add_argument("--iters", type=int, default=5000, help="máximo de iteraciones (nanoGPT: 5000)")
p.add_argument("--frac", type=float, default=1.0)
p.add_argument("--layers", type=int, default=6)
p.add_argument("--heads", type=int, default=6)
p.add_argument("--d", type=int, default=384)
p.add_argument("--block", type=int, default=256)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--dropout", type=float, default=0.2)
p.add_argument("--seed", type=int, default=1337)
p.add_argument("--out", default="results/LM_gpu.md")
p.add_argument("--data", default="tiny", choices=["tiny", "enwik8"])
p.add_argument("--accum", type=int, default=1, help="micro-lotes por lote (mismo gradiente, menos memoria)")
p.add_argument("--ckpt", default="", help="checkpoint: se guarda en cada evaluación y, si existe, se reanuda desde él")
p.add_argument("--val-chars", type=int, default=0, help="si > 0, el checkpoint se elige con los primeros N caracteres de val")
p.add_argument("--nanogpt-protocol", action="store_true", help="CONTROL: entrena con [0, 90 %) y elige el checkpoint sobre el tramo final (= test), como nanoGPT. No es un resultado válido.")
args = p.parse_args()

torch.manual_seed(args.seed)
dev = "cuda"
if args.data == "tiny":
    raw = open("data/tinyshakespeare.txt", "rb").read()
    assert hashlib.sha256(raw).hexdigest().startswith("86c4e6aa"), "dataset distinto"
else:
    raw = open("data/enwik8", "rb").read()
    assert hashlib.sha256(raw).hexdigest().startswith("2b49720e"), "dataset distinto"
alpha = sorted(set(raw))
lut = torch.zeros(256, dtype=torch.uint8)
lut[torch.tensor(alpha)] = torch.arange(len(alpha), dtype=torch.uint8)
# uint8: 1 byte por carácter; conversión por trozos para no crear una copia int64 de todo el texto
raw_t = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
del raw
data = torch.empty(len(raw_t), dtype=torch.uint8)
for i in range(0, len(raw_t), 1 << 22):
    data[i:i + (1 << 22)] = lut[raw_t[i:i + (1 << 22)].long()]
del raw_t
n, V = len(data), len(alpha)
if args.data == "tiny":
    tr_full, va_end = int(n * 0.855), int(n * 0.9)
else:
    tr_full, va_end = 90_000_000, 95_000_000
tr_use = int(tr_full * args.frac)
if args.nanogpt_protocol:
    tr_use = va_end
train = data[:tr_use].to(dev)
data_dev = data.to(dev)


class Block(nn.Module):
    def __init__(s, d, h, drop):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(drop))
        s.h, s.drop = h, drop
        s.rdrop = nn.Dropout(drop)

    def forward(s, x):
        B, T, C = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, s.h, C // s.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=s.drop if s.training else 0.0)
        x = x + s.rdrop(s.proj(y.transpose(1, 2).contiguous().view(B, T, C)))
        return x + s.ff(s.ln2(x))


class GPT(nn.Module):
    def __init__(s):
        super().__init__()
        d = args.d
        s.tok, s.pos = nn.Embedding(V, d), nn.Embedding(args.block, d)
        s.drop = nn.Dropout(args.dropout)
        s.blocks = nn.ModuleList([Block(d, args.heads, args.dropout) for _ in range(args.layers)])
        s.lnf, s.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        s.tok.weight = s.head.weight  # weight tying
        s.apply(s._init)

    def _init(s, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(s, x):
        T = x.shape[1]
        h = s.drop(s.tok(x) + s.pos(torch.arange(T, device=x.device)))
        for b in s.blocks:
            h = b(h)
        return s.head(s.lnf(h))


model = GPT().to(dev)
n_params = sum(p.numel() for p in model.parameters())
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}], lr=1e-3, betas=(0.9, 0.99))


def batch():
    ix = torch.randint(len(train) - args.block - 1, (args.batch,), device=dev)
    off = torch.arange(args.block + 1, device=dev)
    w = train[ix[:, None] + off].long()
    return w[:, :-1], w[:, 1:]


@torch.no_grad()
def evaluate(lo, hi):
    """bpc y exactitud top-1 sobre CADA carácter de [lo, hi), contexto ≥ block/2 (salvo el inicio del texto)."""
    model.eval()
    T, half = args.block, args.block // 2
    starts, s = [], max(0, lo - half - 1)
    while True:
        starts.append(s)
        if s + T + 1 >= hi:
            break
        s = min(s + half, hi - T - 1)
    bits, ok, cnt, scored_to = 0.0, 0, 0, lo  # posiciones < scored_to ya puntuadas
    for i in range(0, len(starts), 64):
        S = torch.tensor(starts[i:i + 64], device=dev)
        off = torch.arange(T + 1, device=dev)
        w = data_dev[S[:, None] + off].long()
        logp = F.log_softmax(model(w[:, :-1]).float(), dim=-1)
        tgt_lp = logp.gather(2, w[:, 1:, None]).squeeze(2)
        am = logp.argmax(-1)
        for r, s in enumerate(starts[i:i + 64]):
            # objetivos de esta ventana: posiciones s+1 .. s+T; se puntúan las que tienen contexto ≥ half
            first = max(scored_to, s + 1 + (half if s > 0 else 0), lo)
            last = min(s + T, hi - 1)
            if last < first:
                continue
            a, b = first - (s + 1), last - (s + 1) + 1
            bits -= tgt_lp[r, a:b].sum().item() / math.log(2)
            ok += (am[r, a:b] == w[r, 1 + a:1 + b]).sum().item()
            cnt += b - a
            scored_to = last + 1
    assert cnt == hi - lo, (cnt, hi - lo)
    model.train()
    return bits / cnt, ok / cnt


# estimar iteraciones que caben en el presupuesto
model.train()
def probe_step():
    x, y = batch()
    for xm, ym in zip(x.chunk(args.accum), y.chunk(args.accum)):
        F.cross_entropy(model(xm).view(-1, V), ym.reshape(-1)).backward()
    opt.zero_grad(set_to_none=True)


for _ in range(3):
    probe_step()
torch.cuda.synchronize()
t0 = time.time()
for _ in range(10):
    probe_step()
torch.cuda.synchronize()
it_s = (time.time() - t0) / 10
iters = min(args.iters, int(args.budget / (it_s * 1.06)))  # 6 % de margen para evaluaciones
warm, min_lr = 100, 1e-4
eval_every = max(50, iters // 20)
log = []
md = []


def say(s=""):
    print(s, flush=True)
    md.append(s)


say(f"# Transformer en GPU (PyTorch) — {'Tiny Shakespeare' if args.data == 'tiny' else 'enwik8'}\n")
say(f"GPU: {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}. `python baselines/gpt_torch.py {' '.join(f'--{k} {v}' for k, v in vars(args).items())}`\n")
say(f"Train usado = [0, {tr_use}), val = [{tr_full}, {va_end}), test = [{va_end}, {n}). Vocabulario {V}.\n")
if args.nanogpt_protocol:
    say("**CONTROL con el protocolo de nanoGPT**: train = [0, 90 %) incluye el tramo de val y el checkpoint se elige SOBRE TEST (la columna \"val bpc\" es test). Solo sirve para validar la implementación frente a la cifra publicada; no es un resultado comparable.\n")
say(f"Modelo: {args.layers} capas, {args.heads} cabezas, d={args.d}, contexto {args.block}, dropout {args.dropout}, {n_params} parámetros. "
    f"AdamW lr 1e-3→1e-4 (coseno, warmup {warm}), β=(0.9, 0.99), wd 0.1, batch {args.batch} ({args.accum} micro-lotes), clip 1.0. "
    f"Checkpoint elegido con val[{tr_full}, {va_end if args.val_chars <= 0 else min(va_end, tr_full + args.val_chars)}). "
    f"{it_s * 1000:.0f} ms/iteración → {iters} iteraciones (presupuesto {args.budget:.0f} s).\n")
say("| iteración | tiempo (s) | loss train (nats, media móvil) | val bpc |")
say("|---|---|---|---|")
best = (float("inf"), None, 0)
ema = None
it0, t_off = 0, 0.0
import os
if args.ckpt and os.path.exists(args.ckpt):
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    it0, iters, eval_every = ck["it"], ck["iters"], ck["eval_every"]
    best, ema, log, t_off = (ck["best_val"], ck["best_state"], ck["best_it"]), ck["ema"], ck["log"], ck["elapsed"]
    md[:] = ck["md"]
    torch.set_rng_state(ck["rng_cpu"])
    torch.cuda.set_rng_state(ck["rng_cuda"])
    print(f"(reanudado desde {args.ckpt}: iteración {it0} de {iters})", flush=True)
    del ck


def save_ckpt(it, el):
    if not args.ckpt:
        return
    ck = {"model": model.state_dict(), "opt": opt.state_dict(), "it": it, "iters": iters, "eval_every": eval_every,
          "best_val": best[0], "best_state": best[1], "best_it": best[2], "ema": ema, "log": log, "elapsed": el, "md": md,
          "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}
    torch.save(ck, args.ckpt + ".tmp")
    os.replace(args.ckpt + ".tmp", args.ckpt)


t_start = time.time() - t_off
for it in range(it0 + 1, iters + 1):
    lr = 1e-3 * it / warm if it <= warm else min_lr + 0.5 * (1e-3 - min_lr) * (1 + math.cos(math.pi * (it - warm) / max(1, iters - warm)))
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = batch()
    opt.zero_grad(set_to_none=True)
    lv = 0.0
    for xm, ym in zip(x.chunk(args.accum), y.chunk(args.accum)):
        loss = F.cross_entropy(model(xm).view(-1, V), ym.reshape(-1)) / args.accum
        loss.backward()
        lv += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    ema = lv if ema is None else 0.98 * ema + 0.02 * lv
    if it % eval_every == 0 or it == iters:
        va_hi = va_end if args.val_chars <= 0 else min(va_end, tr_full + args.val_chars)
        vb, _ = evaluate(va_end, n) if args.nanogpt_protocol else evaluate(tr_full, va_hi)
        el = time.time() - t_start
        say(f"| {it} | {el:.0f} | {ema:.3f} | {vb:.4f} |")
        log.append((it, el, ema, vb))
        if vb < best[0]:
            best = (vb, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, it)
        save_ckpt(it, el)
train_s = time.time() - t_start
model.load_state_dict(best[1])
t1 = time.time()
tb, ta = evaluate(va_end, n)
ev_us = (time.time() - t1) * 1e6 / (n - va_end)
say(f"\nMejor val {best[0]:.4f} en la iteración {best[2]}.")
say(f"**Transformer GPU test: {tb:.4f} bpc, exactitud top-1 {100 * ta:.1f} %**. Entrenamiento {train_s:.0f} s en GPU ({iters} iteraciones), inferencia {ev_us:.1f} µs/carácter (lotes de 64 ventanas).")
# muestra
model.eval()
ctx = torch.tensor([[int(lut[c]) for c in b"ROMEO:\n"]], device=dev)
g = torch.Generator(device=dev).manual_seed(99)
with torch.no_grad():
    for _ in range(400):
        lo = model(ctx[:, -args.block:])[:, -1, :] / 0.8
        nxt = torch.multinomial(F.softmax(lo, -1), 1, generator=g)
        ctx = torch.cat([ctx, nxt], 1)
say("\n**Muestra** (temperatura 0.8)\n\n```\n" + bytes(alpha[i] for i in ctx[0].tolist()).decode(errors="replace") + "\n```")
open(args.out, "w").write("\n".join(md) + "\n")
json.dump({"test_bpc": tb, "test_acc": ta, "best_val": best[0], "best_iter": best[2], "iters": iters, "train_s": train_s, "params": n_params, "curve": log},
          open(args.out.replace(".md", ".json"), "w"))
