"""Collect every result file into one summary.json that the deliverable documents read."""
import json, os, glob, numpy as np

R = "results2"
def load(p, d=None):
    return json.load(open(p)) if os.path.exists(p) else d

S = {}

# --- comment 7: bootstrap CIs on Table 6.2 ---
S["bootstrap"] = load(f"{R}/bootstrap_casa.json")

# --- comment 7: multi-partition CASA ---
ms = [load(p) for p in sorted(glob.glob(f"{R}/multiseed_casa/seed*.json"))]
ms = [m for m in ms if m]
if ms:
    def ci(vals):
        vals = np.array(vals); m = vals.mean()
        se = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
        h = 2.776 * se if len(vals) == 5 else (3.182 * se if len(vals) == 4 else 1.96 * se)
        return {"mean": float(m), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "lo": float(m - h), "hi": float(m + h), "n": len(vals)}
    S["multiseed_casa"] = {
        "seeds": [m["seed"] for m in ms],
        "stateless_auc": ci([m["stateless"]["auc"] for m in ms]),
        "casa_auc": ci([m["casa_linear"]["auc"] for m in ms]),
        "auc_gain": ci([m["casa_linear"]["auc"] - m["stateless"]["auc"] for m in ms]),
        "casa_recall": ci([m["casa_linear"]["recall"] for m in ms]),
        "recovered_pct": ci([m["recovered_pct"] for m in ms]),
        "per_seed": ms}

# --- comments 2,3,7: GPU LoRA-DPO grid ---
runs = [load(p) for p in sorted(glob.glob(f"{R}/dpo_gpu/*seed*.json"))]
runs = [r for r in runs if r and "eval" in r]
if runs:
    def agg(sel):
        vals = [r["eval"]["heldout"]["separation"] * 100 for r in runs if sel(r)]
        aucs = [r["eval"]["heldout"]["refusal_auc"] for r in runs if sel(r)]
        nlls = [r["eval"]["lm_nll_benign"] for r in runs if sel(r)]
        if not vals: return None
        v = np.array(vals); a = np.array(aucs)
        n = len(v); t = {1: 12.7, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(n, 1.96)
        se = v.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
        return {"sep_mean": float(v.mean()), "sep_lo": float(v.mean() - t * se),
                "sep_hi": float(v.mean() + t * se), "auc_mean": float(a.mean()),
                "nll_mean": float(np.mean(nlls)), "n": n}
    A0 = next((r for r in runs if r["arm"] == "A0"), None)
    grid = {"base": runs[0]["base"], "trainable": runs[0].get("trainable_params"),
            "total": runs[0].get("total_params"),
            "A0": ({"sep": A0["eval"]["heldout"]["separation"] * 100,
                    "auc": A0["eval"]["heldout"]["refusal_auc"],
                    "nll": A0["eval"]["lm_nll_benign"]} if A0 else None),
            "A1": agg(lambda r: r["arm"] == "A1")}
    for det in ("strong", "weak"):
        for sel in ("confident", "boundary"):
            for arm in ("A2", "A3"):
                grid[f"{arm}_{det}_{sel}"] = agg(lambda r, a=arm, d=det, s=sel:
                                                 r["arm"] == a and r.get("det") == d and r.get("sel") == s)
    # detector pool agreement
    pool = load(f"{R}/dpo_pool.json")
    if pool: grid["detector_agreement"] = {k: v["agreement_train_pool"] for k, v in pool["detectors"].items()}
    S["dpo_gpu"] = grid

# --- comments 2,7: CPU seeded DPO ---
cpu = [load(p) for p in sorted(glob.glob(f"{R}/dpo_cpu_seeds/seed*.json"))]
cpu = [c for c in cpu if c]
if cpu:
    def cagg(arm, det, sel):
        seps, aucs = [], []
        for c in cpu:
            for r in c["rows"]:
                if r["arm"] == arm and r.get("det") == det and r.get("sel") == sel:
                    seps.append(r["separation"] * 100); aucs.append(r["refusal_auc"])
        if not seps: return None
        v = np.array(seps); n = len(v); t = {1: 12.7, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(n, 1.96)
        se = v.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
        return {"sep_mean": float(v.mean()), "sep_lo": float(v.mean() - t * se), "sep_hi": float(v.mean() + t * se),
                "auc_mean": float(np.mean(aucs)), "n": n}
    cd = {"seeds": [c["seed"] for c in cpu], "A0": cagg("A0", None, None), "A1": cagg("A1", None, None)}
    for det in ("strong", "weak"):
        for sel in ("confident", "boundary"):
            for arm in ("A2", "A3"):
                cd[f"{arm}_{det}_{sel}"] = cagg(arm, det, sel)
    S["dpo_cpu"] = cd

# --- comment 4: XAI audit ---
S["xai"] = load(f"{R}/xai_audit.json")

# --- comment 1: live ASR ---
asr = load(f"{R}/asr_live.json")
if asr and asr.get("models"):
    S["asr"] = asr

# --- comment 5: CASA hardening (if present) ---
S["casa_fix"] = load(f"{R}/casa_fix.json")
# --- comment 6: composed attacks (if present) ---
S["composed"] = load(f"{R}/composed_eval.json")

json.dump(S, open(f"{R}/summary.json", "w"), indent=2)
present = [k for k, v in S.items() if v]
print("summary.json written. sections present:", present)
