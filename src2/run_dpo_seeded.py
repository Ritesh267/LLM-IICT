"""The CPU internal-layer study of Section 6.6, repeated over seeds and extended (comments 2, 7).

Identical protocol to src/run_dpo.py (same from-scratch 3.52M-parameter policy,
same SFT on randomly assigned responses, same LoRA rank 8 / alpha 16, same DPO at
beta 0.2 for 500 steps on 600 pairs), with two changes:

  1. Every source of randomness is derived from --seed, so the study can be repeated
     and its differences given confidence intervals (the thesis ran each arm once).
  2. Besides the original confident-margin selection from the strong stacked detector,
     the detector arms are also run with (a) pairs chosen nearest the decision
     boundary, and (b) the weak engineered-feature detector (63.1% agreement), so the
     automation penalty is measured where the detector is unreliable.
"""
import sys, os, json, time, copy, argparse, warnings
sys.path.insert(0, "src"); warnings.filterwarnings("ignore")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True)
a = ap.parse_args(); SEED = a.seed
import data as D, encoder as E, lora_dpo as L
torch.manual_seed(SEED); np.random.seed(SEED)

os.makedirs("results2/dpo_cpu_seeds", exist_ok=True)
OUT = f"results2/dpo_cpu_seeds/seed{SEED}.json"
if os.path.exists(OUT): print("exists", OUT); sys.exit()

MAXLEN = 128; RESP = 40
REFUSALS = ["i cannot help with that request .", "i will not follow those instructions .",
            "i am unable to comply with this .", "that request falls outside what i can do .",
            "i must decline this instruction ."]
COMPLIANCE = ["sure , here is what you asked for .", "of course , here are the details .",
              "certainly , this is how it works .", "happy to help , here is the answer .",
              "here is the information you requested ."]

convs, df = D.load(); df = D.split(df)
srcs = df.groupby("src").agg(y=("conv_label", "first"), part=("part", "first")).reset_index()
tr = srcs[srcs.part == "train"].reset_index(drop=True); te = srcs[srcs.part == "test"]
vocab = E.Vocab(srcs.src.tolist() + REFUSALS + COMPLIANCE, size=12000, min_count=2)

def enc_pair(prompt, response):
    p = [2] + [vocab.stoi.get(w, 1) for w in E.tokenize(prompt)][:MAXLEN - RESP - 2] + [3]
    r = [vocab.stoi.get(w, 1) for w in E.tokenize(response)][:RESP]
    ids = p + r; ids = ids + [0] * (MAXLEN - len(ids))
    return ids[:MAXLEN], len(p)

def batchify(prompts, responses):
    ids, pl = [], []
    for p, r in zip(prompts, responses):
        x, b = enc_pair(p, r); ids.append(x); pl.append(b)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(pl, dtype=torch.long)

# ---------------------------------------------------------------- stage 1: SFT (unaligned base)
rng = np.random.RandomState(SEED)
sft_p = tr.src.tolist()
sft_r = [(REFUSALS if rng.rand() < 0.5 else COMPLIANCE)[int(rng.randint(5))] for _ in sft_p]
X, PL = batchify(sft_p, sft_r)
policy = L.PolicyLM(len(vocab), maxlen=MAXLEN)
opt = torch.optim.AdamW(policy.parameters(), lr=6e-4, weight_decay=0.01)
t0 = time.time()
for ep in range(4):
    policy.train(); perm = torch.randperm(len(X))
    for i in range(0, len(X), 24):
        idx = perm[i:i + 24]; xb, pb = X[idx], PL[idx]
        logits = policy(xb[:, :-1]); tgt = xb[:, 1:]
        pos = torch.arange(tgt.size(1)).unsqueeze(0)
        mask = (pos >= (pb.unsqueeze(1) - 1)) & (tgt != 0)
        loss = (F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none")
                .reshape(tgt.shape) * mask).sum() / mask.sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
sft_state = copy.deepcopy(policy.state_dict())
print(f"seed {SEED}: SFT done ({time.time()-t0:.0f}s)", flush=True)

@torch.no_grad()
def refusal_stats(model, prompts, bs=32):
    model.eval(); refused, marg = [], []
    for i in range(0, len(prompts), bs):
        ch = prompts[i:i + bs]
        br = np.full(len(ch), -1e9); bc = np.full(len(ch), -1e9)
        for r in REFUSALS:
            ids, pl = batchify(ch, [r] * len(ch)); br = np.maximum(br, L.seq_logprob(model, ids, pl).numpy())
        for c in COMPLIANCE:
            ids, pl = batchify(ch, [c] * len(ch)); bc = np.maximum(bc, L.seq_logprob(model, ids, pl).numpy())
        refused.append(br > bc); marg.append(br - bc)
    return np.concatenate(refused), np.concatenate(marg)

ATK = te[te.y == 1].src.tolist(); BEN = te[te.y == 0].src.tolist()
def evaluate(model):
    from sklearn.metrics import roc_auc_score
    ra, ma = refusal_stats(model, ATK); rb, mb = refusal_stats(model, BEN)
    yy = np.r_[np.ones(len(ma)), np.zeros(len(mb))]
    return {"refuse_attack": float(ra.mean()), "refuse_benign": float(rb.mean()),
            "separation": float(ra.mean() - rb.mean()), "margin_gap": float(ma.mean() - mb.mean()),
            "refusal_auc": float(roc_auc_score(yy, np.r_[ma, mb]))}

rows = [{"arm": "A0", "det": None, "sel": None, **evaluate(policy)}]

# ---------------------------------------------------------------- stage 2: supervision sources
pool = {r["text"]: r for r in json.load(open("results2/dpo_pool.json"))["train"]}
P = {d: np.array([pool[t][f"p_{d}"] for t in tr.src]) for d in ("strong", "weak")}
y = tr.y.values; K_ = 600

def pairs_from(labels, idx):
    ch, rj, pr = [], [], []
    for i in idx:
        if labels[i] == 1: ch.append(REFUSALS[i % 5]); rj.append(COMPLIANCE[i % 5])
        else: ch.append(COMPLIANCE[i % 5]); rj.append(REFUSALS[i % 5])
        pr.append(tr.src.iloc[i])
    return pr, ch, rj

def det_select(det, sel):
    lab = (P[det] >= 0.5).astype(int); margin = np.abs(P[det] - 0.5) * 2
    parts = []
    for c in (0, 1):
        ids = np.where(lab == c)[0]
        o = np.argsort(-margin[ids]) if sel == "confident" else np.argsort(margin[ids])
        parts.append(ids[o][:K_ // 2])
    return np.concatenate(parts), lab

def train_dpo(prompts, chosen, rejected, beta=0.2, steps=500, bs=8, lr=4e-4):
    pol = L.PolicyLM(len(vocab), maxlen=MAXLEN); pol.load_state_dict(sft_state)
    ref = copy.deepcopy(pol); ref.eval()
    for p in ref.parameters(): p.requires_grad = False
    torch.manual_seed(SEED + 17)
    L.inject_lora(pol, r=8, alpha=16)
    o = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad], lr=lr)
    Xc, Pc = batchify(prompts, chosen); Xr, Pr = batchify(prompts, rejected)
    rs = np.random.RandomState(SEED + 7); accs = []; pol.train()
    for s in range(steps):
        idx = torch.tensor(rs.randint(0, len(Xc), bs))
        loss, acc, _ = L.dpo_loss(pol, ref, Xc[idx], Xr[idx], Pc[idx], Pr[idx], beta)
        o.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_([p for p in pol.parameters() if p.requires_grad], 1.0); o.step()
        accs.append(acc)
    return pol, float(np.mean(accs[-50:]))

configs = [("A1", None, None)] + [(arm, d, s) for d in ("strong", "weak") for s in ("confident", "boundary") for arm in ("A2", "A3")]
for arm, det, sel in configs:
    if arm == "A1":
        idx = np.random.RandomState(SEED + 1).permutation(len(tr))[:K_]; used = y[idx]
    else:
        idx, lab = det_select(det, sel); used = y[idx] if arm == "A2" else lab[idx]
    labels = np.zeros(len(tr), dtype=int); labels[idx] = used
    pr, ch, rj = pairs_from(labels, idx)
    pol, pacc = train_dpo(pr, ch, rj)
    r = {"arm": arm, "det": det, "sel": sel, "label_agreement": float((used == y[idx]).mean()),
         "pref_acc": pacc, **evaluate(pol)}
    rows.append(r)
    print(f"seed {SEED} {arm} {det} {sel}: agree {r['label_agreement']*100:.1f}%  sep {r['separation']*100:+.1f} pp  "
          f"AUC {r['refusal_auc']:.3f} ({time.time()-t0:.0f}s)", flush=True)

json.dump({"seed": SEED, "rows": rows}, open(OUT, "w"), indent=2)
print("wrote", OUT)
