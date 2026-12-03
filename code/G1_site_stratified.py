"""
G1_site_stratified.py  -  RUN ANYWHERE. CPU, under a minute. No GPU, no images.

Answers the two things reviewer 2b asked for and the paper does not yet have:

  A. Within-site (site-stratified) AUROC, in place of the pooled figure.
  B. Do the network's scores carry site information beyond the label?

Both compute from abide_cnn_oof_probs.csv, which already exists. Nothing is
trained. A GPU runtime confers no benefit.

PART A - WHY STRATIFIED AUROC IS THE RIGHT NUMBER
-------------------------------------------------
Pooled AUROC counts every positive-negative pair, including pairs drawn from
different sites. Where quality labels are unevenly distributed across sites -
and in ABIDE seven sites contain no failures while STANFORD contains 12 among
13 subjects - a model that knows only each site's base rate orders a large
share of those cross-site pairs correctly without assessing any image.

The stratified AUROC counts only pairs drawn from the SAME site. It is the
probability that, given one failing and one acceptable scan from one scanner,
the model ranks them correctly. A per-site base-rate predictor scores exactly
0.5 on it, by construction, because it assigns every subject at a site the
same value. That is the reviewer's objection stated as a measurement, and it
is why the comparison in Table 2 cannot be read as a decomposition.

Sites are combined by weighting each site's AUROC by its number of within-site
discordant pairs (n_pos x n_neg), which is what makes the result interpretable
as a probability over within-site pairs rather than an average of averages.
The unweighted mean is also printed, since it is the figure most readers will
expect, and the two differ when site sizes differ.

PART B - DO THE SCORES ENCODE SITE?
-----------------------------------
Asking whether scores differ across sites is confounded immediately: labels
differ across sites, and the scores track the labels. So the test is run
WITHIN THE ACCEPTABLE CLASS ONLY. Every subject there carries the same label,
so any remaining site structure in the scores is site information the label
does not explain - which is the shortcut the reviewer is asking about, and
which ref [22] raises for unregistered images.

Three measures, none of which needs scipy:

  epsilon-squared   the share of score variance (on ranks) explained by site,
                    0 to 1. The effect size that matters.
  permutation p     site labels shuffled among acceptable subjects, 10,000
                    times; the fraction of shuffles reaching the observed
                    statistic.
  pairwise AUROC    for each pair of sites, how well the score alone separates
                    one site's acceptable scans from the other's. The median
                    and the worst pair are reported, with the pair named.

A high epsilon-squared with a small p-value means the network's output carries
a scanner signature. That is a finding to report, not a result to suppress:
it is the mechanism behind the leave-one-site-out drop already in Section 3.2.

OUTPUTS
    results/G1_site_stratified_auroc.csv
    results/G1_per_site.csv
    results/G1_pairwise_site_auroc.csv
    results/G1_summary.txt
"""

import os, re, sys, itertools
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------- CONFIG
if os.path.isdir("/content"):
    V4 = "/content/drive/MyDrive/lightweight_V4"
else:
    V4 = r"G:\PhD Dataset\lightweight_V4"

RESULTS = os.path.join(V4, "results")
OOF = os.path.join(RESULTS, "predictions", "abide_cnn_oof_probs.csv")

MIN_PAIR_N = 5        # a site needs this many acceptable scans to enter part B
N_BOOT = 2000
N_PERM = 10000
SEED = 0
SELFTEST = False
# ------------------------------------------------------------------------

V4 = os.environ.get("LW_V4", V4)
if os.environ.get("LW_V4"):
    RESULTS = os.path.join(V4, "results")
    OOF = os.path.join(RESULTS, "predictions", "abide_cnn_oof_probs.csv")
OOF = os.environ.get("LW_OOF", OOF)

rng = np.random.default_rng(SEED)
out = []


def say(s=""):
    print(s)
    out.append(str(s))


def pick(df, cands, what):
    low = {c.lower(): c for c in df.columns}
    for c in cands:
        if c in low:
            return low[c]
    raise SystemExit(f"no {what} column in {list(df.columns)}")


# ------------------------------------------------------------- part A maths

def stratified_auroc(y, p, site):
    """Pair-weighted within-site AUROC, plus the per-site table."""
    rows = []
    num = den = 0.0
    for s in sorted(pd.unique(site)):
        m = site == s
        ys, ps = y[m], p[m]
        npos, nneg = int(ys.sum()), int((ys == 0).sum())
        a = roc_auc_score(ys, ps) if npos and nneg else np.nan
        rows.append({"site": s, "n": int(m.sum()), "positives": npos,
                     "negatives": nneg, "pairs": npos * nneg,
                     "auroc": round(a, 4) if npos and nneg else None})
        if npos and nneg:
            num += npos * nneg * a
            den += npos * nneg
    return (num / den if den else np.nan), pd.DataFrame(rows), den


def boot_stratified(y, p, site, n=N_BOOT):
    """Resample subjects WITHIN each site, keeping the strata fixed."""
    idx_by_site = {s: np.flatnonzero(site == s) for s in pd.unique(site)}
    vals = []
    for _ in range(n):
        take = np.concatenate([rng.choice(v, size=len(v), replace=True)
                               for v in idx_by_site.values()])
        a, _, den = stratified_auroc(y[take], p[take], site[take])
        if den and not np.isnan(a):
            vals.append(a)
    if not vals:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ------------------------------------------------------------- part B maths

def kw_h(values, groups):
    """Kruskal-Wallis H, computed from ranks. No scipy needed."""
    n = len(values)
    r = pd.Series(values).rank().values
    tot = 0.0
    for g in pd.unique(groups):
        m = groups == g
        tot += (r[m].sum() ** 2) / m.sum()
    return 12.0 / (n * (n + 1)) * tot - 3 * (n + 1)


def epsilon_squared(h, n):
    """Share of rank variance explained by group. 0 to 1."""
    return h / (n - 1) if n > 1 else np.nan


# ---------------------------------------------------------------- selftest
if SELFTEST:
    print("SELFTEST - synthetic scores, nothing read or written\n")
    r = np.random.default_rng(1)
    sites = np.repeat([f"S{i}" for i in range(6)], 60)
    n = len(sites)

    # 1. a per-site BASE-RATE predictor: constant score within each site
    base = {f"S{i}": 0.1 * i for i in range(6)}
    y_rate = np.concatenate([(r.random(60) < 0.05 + 0.15 * i).astype(int)
                             for i in range(6)])
    p_rate = np.array([base[s] for s in sites])
    a_strat, _, _ = stratified_auroc(y_rate, p_rate, sites)
    a_pool = roc_auc_score(y_rate, p_rate)

    # 2. a score that separates classes within every site
    y_sep = (r.random(n) < 0.3).astype(int)
    p_sep = y_sep + r.normal(0, 0.05, n)
    a_sep, _, _ = stratified_auroc(y_sep, p_sep, sites)

    # 3. site structure among negatives
    neg = y_sep == 0
    shift = np.array([0.3 * int(s[1]) for s in sites])
    h_shift = kw_h((p_sep + shift)[neg], sites[neg])
    h_flat = kw_h(r.normal(0, 1, neg.sum()), sites[neg])

    checks = [
        ("a per-site base-rate predictor scores ~0.5 stratified",
         abs(a_strat - 0.5) < 0.02),
        ("...while its POOLED AUROC is much higher", a_pool > 0.65),
        ("a genuinely discriminative score scores ~1.0 stratified",
         a_sep > 0.99),
        ("epsilon-squared is near 0 with no site structure",
         epsilon_squared(h_flat, neg.sum()) < 0.05),
        ("epsilon-squared is large with site structure",
         epsilon_squared(h_shift, neg.sum()) > 0.5),
        ("H is non-negative", h_flat >= -1e-9 and h_shift >= 0),
    ]
    for lbl, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {lbl}")
    print(f"\n  base-rate predictor: pooled {a_pool:.3f}  stratified {a_strat:.3f}")
    print("  That contrast is the whole of Part A.")
    sys.exit(0)

say("=" * 78)
say("G1: site-stratified AUROC, and whether the scores encode site")
say("=" * 78)

# Colab: mount Drive only if the project folder is not already reachable.
# Testing for V4 itself rather than for /content/drive/MyDrive avoids trying
# to mount over a mountpoint that is already in use, which raises
# "Mountpoint must not already contain files".
if os.path.isdir("/content") and not os.path.isdir(V4):
    try:
        from google.colab import drive
        print("project folder not reachable; mounting Google Drive ...")
        drive.mount("/content/drive")
    except Exception as e:
        print(f"[!] could not mount Drive: {e}")
        print("    If that says the mountpoint already contains files, Drive")
        print("    is already mounted or half-mounted. Either run")
        print("        from google.colab import drive")
        print("        drive.mount('/content/drive', force_remount=True)")
        print("    or restart the runtime (Runtime > Restart session), mount")
        print("    once, then run this script. Continuing in case the files")
        print("    are reachable anyway.")


def locate(root, name):
    """Walk the project tree for a file, so a moved file reports usefully."""
    hits = []
    if os.path.isdir(root):
        for dp, _, fn in os.walk(root):
            if name in fn:
                hits.append(os.path.join(dp, name))
    return hits


if not os.path.exists(OOF):
    want = os.path.basename(OOF)
    found = locate(V4, want)
    if len(found) == 1:
        OOF = found[0]
        say(f"[note] not at the expected path; using {OOF}")
    else:
        say(f"not found: {OOF}")
        if len(found) > 1:
            say("several candidates - set OOF in CONFIG to the right one:")
            for f in found:
                say(f"    {f}")
        else:
            say(f"and no file named {want} anywhere under {V4}")
            if not os.path.isdir(V4):
                say(f"\n{V4} does not exist. If this is Colab, check that")
                say("Drive mounted and that the folder name is right.")
            else:
                pd_dir = os.path.join(RESULTS, "predictions")
                for d_ in (RESULTS, pd_dir):
                    if os.path.isdir(d_):
                        say(f"\nCSV files in {d_}:")
                        for f in sorted(os.listdir(d_)):
                            if f.lower().endswith(".csv"):
                                say(f"    {f}")
                say("\nSet OOF in CONFIG to the subject-level out-of-fold")
                say("probabilities for the CNN, then re-run.")
        sys.exit(1)

os.makedirs(RESULTS, exist_ok=True)
d = pd.read_csv(OOF)
idc = pick(d, ["subject", "scan_id", "subject_id"], "subject-id")
yc = pick(d, ["y", "y_true", "label"], "label")
pc = pick(d, ["p", "prob", "p_mean", "score"], "probability")

if "site" in {c.lower() for c in d.columns}:
    sc = pick(d, ["site"], "site")
    site = d[sc].astype(str).values
else:
    m = d[idc].astype(str).str.extract(r"^([A-Za-z_]+?)_\d+$")[0]
    if m.isna().any():
        sys.exit("could not parse site from the subject id; expected "
                 "SITE_12345. Add a 'site' column and re-run.")
    site = m.values

y = d[yc].values.astype(int)
p = d[pc].values.astype(float)
say(f"file     : {os.path.basename(OOF)}")
say(f"subjects : {len(d)}   positives: {int(y.sum())}   "
    f"prevalence: {y.mean():.4f}")
say(f"sites    : {len(pd.unique(site))}")

# ------------------------------------------------------------- PART A
say()
say("=" * 78)
say("PART A - within-site (stratified) AUROC")
say("=" * 78)
pooled = roc_auc_score(y, p)
strat, per_site, pairs = stratified_auroc(y, p, site)
lo, hi = boot_stratified(y, p, site)

per_site.to_csv(os.path.join(RESULTS, "G1_per_site.csv"), index=False)
say(per_site.to_string(index=False))
ev = per_site.dropna(subset=["auroc"])
say()
say(f"pooled AUROC                       : {pooled:.4f}")
say(f"stratified AUROC (pair-weighted)   : {strat:.4f}  [{lo:.4f}, {hi:.4f}]")
say(f"stratified AUROC (unweighted mean) : {ev.auroc.mean():.4f}  "
    f"across {len(ev)} sites with both classes")
say(f"within-site discordant pairs       : {int(pairs):,}")
say(f"difference, pooled minus stratified: {pooled - strat:+.4f}")
say()
say("A per-site base-rate predictor scores exactly 0.5 here by construction,")
say("since it assigns every subject at a site the same value and therefore")
say("orders no within-site pair. The site-only baseline of Table 2 is such a")
say("predictor, so its pooled 0.8478 and its stratified 0.5 are the same")
say("model measured two ways.")

pd.DataFrame([{"metric": "pooled_auroc", "value": round(pooled, 4)},
              {"metric": "stratified_auroc_pairweighted", "value": round(strat, 4),
               "lo95": round(lo, 4), "hi95": round(hi, 4)},
              {"metric": "stratified_auroc_unweighted", "value": round(ev.auroc.mean(), 4)},
              {"metric": "site_only_stratified_analytic", "value": 0.5},
              {"metric": "within_site_pairs", "value": int(pairs)}]
             ).to_csv(os.path.join(RESULTS, "G1_site_stratified_auroc.csv"),
                      index=False)

# ------------------------------------------------------------- PART B
say()
say("=" * 78)
say("PART B - do the scores carry site information beyond the label?")
say("=" * 78)
neg = y == 0
sn, pn = site[neg], p[neg]
say(f"restricted to the {neg.sum()} acceptable subjects, all one label, "
    f"across {len(pd.unique(sn))} sites")

h = kw_h(pn, sn)
e2 = epsilon_squared(h, len(pn))
cnt = 0
for _ in range(N_PERM):
    if kw_h(pn, rng.permutation(sn)) >= h:
        cnt += 1
pval = (cnt + 1) / (N_PERM + 1)
say()
say(f"Kruskal-Wallis H        : {h:.2f}")
say(f"epsilon-squared         : {e2:.4f}   "
    f"(share of rank variance explained by site)")
say(f"permutation p           : {pval:.4f}   ({N_PERM:,} shuffles)")

say()
say("per-site mean score among acceptable subjects:")
ms = (pd.DataFrame({"site": sn, "p": pn}).groupby("site")
      .agg(n=("p", "size"), mean_score=("p", "mean"),
           median_score=("p", "median")).round(4)
      .sort_values("mean_score", ascending=False))
say(ms.to_string())

rows = []
big = [s for s in pd.unique(sn) if (sn == s).sum() >= MIN_PAIR_N]
for a, b in itertools.combinations(sorted(big), 2):
    m = np.isin(sn, [a, b])
    lab = (sn[m] == b).astype(int)
    auc = roc_auc_score(lab, pn[m])
    rows.append({"site_a": a, "site_b": b,
                 "n_a": int((sn == a).sum()), "n_b": int((sn == b).sum()),
                 "auroc": round(max(auc, 1 - auc), 4)})
pw = pd.DataFrame(rows).sort_values("auroc", ascending=False)
pw.to_csv(os.path.join(RESULTS, "G1_pairwise_site_auroc.csv"), index=False)
say()
say(f"pairwise site separation from the score alone, acceptable scans only, "
    f"{len(pw)} site pairs:")
say(f"  median {pw.auroc.median():.4f}   "
    f"90th pct {pw.auroc.quantile(0.9):.4f}   max {pw.auroc.max():.4f}")
say(f"  most separable pair: {pw.iloc[0].site_a} vs {pw.iloc[0].site_b} "
    f"at {pw.iloc[0].auroc:.4f}")
say()
say("top 8 pairs:")
say(pw.head(8).to_string(index=False))

# ------------------------------------------------------------- what to write
say()
say("=" * 78)
say("WHAT TO WRITE")
say("=" * 78)
say(f"Section 3.2, replacing the reserved paragraph:")
say()
say(f"  Within-site AUROC, which counts only pairs drawn from the same")
say(f"  scanner, was {strat:.3f} (95% CI {lo:.3f}-{hi:.3f}), against {pooled:.3f}")
say(f"  pooled. A per-site base-rate predictor scores 0.5 on this measure by")
say(f"  construction, so the site-only model of Table 2 contributes nothing")
say(f"  to within-site discrimination despite reaching 0.848 pooled.")
say()
if pval < 0.05:
    say(f"  Among the {neg.sum()} acceptable subjects, for whom the label is")
    say(f"  constant, the network's scores still differed by site (permutation")
    say(f"  p = {pval:.4f}; epsilon-squared {e2:.3f}), and the score alone")
    say(f"  separated the acceptable scans of the most distinguishable site")
    say(f"  pair at AUROC {pw.auroc.max():.2f}. The output therefore carries a")
    say(f"  scanner signature not explained by the quality label, which is")
    say(f"  consistent with the leave-one-site-out degradation reported above.")
    say()
    say("Report this. It is the mechanism behind a result you already have,")
    say("and it answers the unregistered-image shortcut raised in concern 4.")
else:
    say(f"  Among the {neg.sum()} acceptable subjects the scores did not differ")
    say(f"  detectably by site (permutation p = {pval:.3f}, epsilon-squared")
    say(f"  {e2:.3f}), giving no evidence that the output encodes scanner")
    say(f"  identity beyond what the quality label explains.")
    say()
    say("That is the more favourable outcome, but state the effect size as")
    say("well as the p-value: absence of evidence at n = "
        f"{neg.sum()} is not evidence of absence.")

say()
for f in ("G1_site_stratified_auroc.csv", "G1_per_site.csv",
          "G1_pairwise_site_auroc.csv"):
    say(f"wrote {os.path.join(RESULTS, f)}")
with open(os.path.join(RESULTS, "G1_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
print(f"wrote {os.path.join(RESULTS, 'G1_summary.txt')}")
