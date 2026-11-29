# -*- coding: utf-8 -*-
"""
Independent verification, item 2: recompute the primary estimate from the delivered
event_panel.csv following the model A convention of spec section 4, without looking at
the stmf_main.py implementation, and compare bit-by-bit against summary_numbers.json.

Method (independent implementation):
  - sample: rows with band=DTotal and eligible_main=True (should be 484);
  - severe: within-entity c3 >= Q75 (computed over the eligible DTotal season set) -
    recomputed independently and compared with the delivered severe_main column;
  - outcomes: y26 = nanmean(pct_26..pct_52); y0_13 / y14_25 likewise;
  - within-entity d_e = mean(severe) - mean(nonsevere);
  - weighted pooling D_w = sum(w_e d_e) / sum(w_e) with w_e = entity severe-season count;
  - entity t CI: D_w +/- t(0.975, n-1) * sd(d_e)/sqrt(n);
  - within-entity permutation: severe labels reshuffled randomly 10,000 times per entity
    (seed 777, independent of the delivered seed), two-sided p;
  - comparison with summary_numbers.json main_estimate / lag_bands (tolerance 1e-8;
    the permutation p is a Monte Carlo quantity, tolerance 0.02 with both p reported).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "results" / "stmf"
OUT = MAIN / "verify_indep"
OUT.mkdir(exist_ok=True, parents=True)

TOL = 1e-8
P_TOL = 0.02
MY_SEED = 777
N_PERM = 10_000

summary = json.loads((MAIN / "summary_numbers.json").read_text())
evt = pd.read_csv(MAIN / "event_panel.csv", low_memory=False)

dt = evt[evt["band"] == "DTotal"].copy()
main_s = dt[dt["eligible_main"]].copy()
print(f"DTotal rows {len(dt)}; eligible_main {len(main_s)}; entities {main_s['entity'].nunique()}")

# ---- severe labels recomputed independently ----
q75 = main_s.groupby("hmd_code")["c3"].quantile(0.75)
main_s["sev_my"] = [c >= q75[h] for h, c in zip(main_s["hmd_code"], main_s["c3"])]
mism = int((main_s["sev_my"] != main_s["severe_main"]).sum())
print(f"severe labels recomputed independently vs severe_main: {mism} mismatching rows")
assert mism == 0, "severe labels disagree!"

# ---- outcomes recomputed independently ----
for name, lo, hi in [("y26", 26, 52), ("y0_13", 0, 13), ("y14_25", 14, 25)]:
    cols = [f"pct_{l:02d}" for l in range(lo, hi + 1)]
    W = main_s[cols].to_numpy(float)
    n_avail = np.isfinite(W).sum(axis=1)
    y = np.where(n_avail > 0, np.nanmean(W, axis=1), np.nan)
    main_s[name] = y
    main_s[f"n_{name}"] = n_avail
    if name == "y26":
        na_d = int((main_s["n_y26"] != main_s["n_avail_26_52"]).sum())
        print(f"n_avail_26_52 independent recomputation mismatches: {na_d} rows")
        assert na_d == 0

def my_model_A(df, ycol, seed):
    des, ws, ents, ylist, slist = [], [], [], [], []
    for h, g in df.dropna(subset=[ycol]).groupby("entity"):
        y = g[ycol].to_numpy(float)
        sev = g["sev_my"].to_numpy(bool)
        if sev.all() or not sev.any() or len(g) < 2:
            continue
        des.append(y[sev].mean() - y[~sev].mean())
        ws.append(int(sev.sum()))
        ents.append(h)
        ylist.append(y)
        slist.append(sev)
    des, ws = np.array(des), np.array(ws, float)
    D_w = float((ws * des).sum() / ws.sum())
    n = len(des)
    se = float(des.std(ddof=1) / np.sqrt(n))
    tcrit = float(sps.t.ppf(0.975, n - 1))
    ci = (D_w - tcrit * se, D_w + tcrit * se)
    rng = np.random.default_rng(seed)
    D_perm = np.zeros(N_PERM)
    w_sum = ws.sum()
    for y, sev, w in zip(ylist, slist, ws):
        k, n_s = int(sev.sum()), len(y)
        idx = np.argsort(rng.random((N_PERM, n_s)), axis=1)[:, :k]
        mask = np.zeros((N_PERM, n_s), dtype=bool)
        np.put_along_axis(mask, idx, True, axis=1)
        s_sev = y @ mask.T
        D_perm += w * (s_sev / k - (y.sum() - s_sev) / (n_s - k))
    D_perm /= w_sum
    p = float((np.abs(D_perm) >= abs(D_w)).mean())
    return {"estimate": D_w, "se": se, "ci_lo": ci[0], "ci_hi": ci[1], "perm_p": p,
            "n_entities": n, "n_seasons": int(sum(len(v) for v in ylist)),
            "n_severe": int(ws.sum()), "per_entity": dict(zip(ents, des))}

results = {}
for key, ycol, tgt in [("main_estimate", "y26", summary["main_estimate"]),
                       ("lag_0_13", "y0_13", summary["lag_bands"]["lag_0_13"]),
                       ("lag_14_25", "y14_25", summary["lag_bands"]["lag_14_25"])]:
    r = my_model_A(main_s, ycol, MY_SEED)
    results[key] = r
    if key == "main_estimate":
        tgt_e = tgt["pooled_weighted"]
        tgt_se = tgt["se_entity_t"]
    else:
        tgt_e = tgt["estimate"]
        tgt_se = np.nan
    print(f"\n== {key} (seed {MY_SEED}) ==")
    print(f"  D_w = {r['estimate']:.10f}  delivered = {tgt_e:.10f}  "
          f"|diff| = {abs(r['estimate'] - tgt_e):.2e}")
    if key != "main_estimate":
        print(f"  diff se = {abs(r['se'] - tgt_se):.2e}")
    print(f"  CI  = [{r['ci_lo']:.10f}, {r['ci_hi']:.10f}]")
    print(f"      delivered = [{tgt['ci_lo']:.10f}, {tgt['ci_hi']:.10f}]")
    print(f"  diff ci_lo = {abs(r['ci_lo'] - tgt['ci_lo']):.2e}, diff ci_hi = {abs(r['ci_hi'] - tgt['ci_hi']):.2e}")
    tgt_p = tgt.get("perm_p", tgt.get("perm_p_two_sided"))
    print(f"  perm_p = {r['perm_p']:.4f} (delivered {tgt_p:.4f}, |diff|={abs(r['perm_p'] - tgt_p):.4f})")
    print(f"  n_entities {r['n_entities']} / n_seasons {r['n_seasons']} / n_severe {r['n_severe']}")

# bit-by-bit comparison (deterministic quantities)
main_t = summary["main_estimate"]
ok_e = abs(results["main_estimate"]["estimate"] - main_t["pooled_weighted"]) < TOL
ok_se = abs(results["main_estimate"]["se"] - main_t["se_entity_t"]) < TOL
ok_lo = abs(results["main_estimate"]["ci_lo"] - main_t["ci_lo"]) < TOL
ok_hi = abs(results["main_estimate"]["ci_hi"] - main_t["ci_hi"]) < TOL
print(f"\nDeterministic bit-by-bit comparison (tolerance {TOL:g}): est {ok_e}, se {ok_se}, ci_lo {ok_lo}, ci_hi {ok_hi}")

# per-entity d_e comparison
pe_my = results["main_estimate"]["per_entity"]
pe_dl = main_t["per_entity"]
assert set(pe_my) == set(pe_dl), "entity sets disagree"
maxdev = max(abs(pe_my[k] - v["d_e"]) for k, v in pe_dl.items())
print(f"max d_e deviation across 37 entities = {maxdev:.2e} (<1e-8: {maxdev < TOL})")

# 14-25 band Bonferroni
p1425 = summary["lag_bands"]["lag_14_25"]["perm_p"]
print(f"\nlag 14-25 p = {p1425}; Bonferroni x3 = {min(1.0, 3 * p1425):.4f} (<0.05: {3 * p1425 < 0.05})")

# consistency of the main estimate with the in_next / out_next bands
print("\nin_next band vs main estimate difference =", abs(summary["lag_bands"]["lag_26_52_in_next_window"]["estimate"]
      - summary["lag_bands"]["lag_26_52"]["estimate"]))

# write out
rec = {k: {kk: (float(vv) if isinstance(vv, (int, float, np.floating)) else
                {a: float(b) for a, b in vv.items()} if isinstance(vv, dict) else vv)
           for kk, vv in r.items()} for k, r in results.items()}
rec["_tolerance"] = TOL
rec["_perm_seed"] = MY_SEED
rec["_perm_p_tol"] = P_TOL
(OUT / "recompute_A.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False))
print(f"\nWritten: {OUT/'recompute_A.json'}")
