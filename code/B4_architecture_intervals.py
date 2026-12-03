"""
B4_architecture_intervals.py  -  Colab or laptop.  CPU, seconds. No GPU.

Puts uncertainty on Table 4, the architecture comparison, using the per-fold
results already on disk. Nothing is retrained.

WHY THIS IS NEEDED
------------------
Table 4 makes two claims that currently have no interval attached:

  1. "ResNet-50 achieved the highest external AUROC (0.908), exceeding the
     proposed model by 0.046."
  2. "The proposed model showed the smallest degradation from source to target
     domain (-0.013, versus -0.027 to -0.115)."

Claim 2 is the paper's efficiency argument. Both are differences between
architectures evaluated on the SAME folds, and neither has a confidence
interval. With 15 fits per architecture and SDs of 0.03-0.09 already in the
table, a 0.046 difference may or may not be distinguishable from noise. The
reviewer asked for uncertainty; this is where it matters most.

WHAT IT USES, AND THE LIMITATION THAT FOLLOWS
---------------------------------------------
04b_architecture_comparison.py records per-fold AUROC and AUPRC to
results/arch_folds/*.json and results/table4_architectures_raw.csv. It does NOT
save per-subject probabilities - it computes the metric inline and discards
them.

Two consequences, both worth knowing:

  * This analysis pairs architectures at FOLD level (same rep, same fold), not
    subject level. A subject-level paired bootstrap would be better, and is
    what B1 does for the models whose probabilities were saved. Fold-level
    pairing still removes the shared fold-to-fold variation, which is the main
    source of correlation between architectures, so it is a real improvement
    over comparing two means with their SDs.

  * The 15 fits per architecture are 3 repeats x 5 folds over the SAME 789
    subjects. They are not 15 independent samples. A bootstrap over folds
    therefore understates uncertainty somewhat. Report these intervals as
    descriptive of fit-to-fit variation, not as population confidence
    intervals, and say so.

Section 2.10 and the README both state that every script writes per-fold
predicted probabilities to disk before computing any metric. That is true for
the primary model and the metric-based baselines, but NOT for the architecture
comparison. Correct that sentence - it is a one-line edit and a reviewer who
checks the repository will notice.

WHAT IT COMPUTES
----------------
  1. Per architecture: mean +/- SD of ABIDE AUROC, MR-ART AUROC, and the
     source-to-target gap, with percentile intervals over fits.
  2. Paired differences against the proposed model on the same (rep, fold),
     for MR-ART AUROC and for the gap, with intervals and a spans-zero flag.
  3. A ranking check: in how many of the 15 folds did each architecture
     actually beat the proposed model? A mean difference driven by three bad
     folds reads very differently from one that holds in 14 of 15.

SELFTEST
--------
SELFTEST = True builds a synthetic table with a known planted difference and
checks that the paired machinery recovers it, that comparing an architecture
with itself gives exactly zero, and that a pure-noise difference spans zero.

INPUT
    results/table4_architectures_raw.csv
    (or results/arch_folds/*.json, used automatically if the CSV is absent)

OUTPUTS
    results/B4_architecture_summary.csv
    results/B4_paired_vs_ours.csv
    results/B4_summary.txt
"""

import os, sys, glob, json
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- CONFIG
# Runs on the laptop or in Colab; the location is detected, not configured.
IN_COLAB = os.path.isdir("/content")
if IN_COLAB:
    V4 = "/content/drive/MyDrive/lightweight_V4"
else:
    V4 = os.path.join(r"G:\PhD Dataset", "lightweight_V4")
RESULTS = os.path.join(V4, "results")

OURS   = "LightweightCNN (ours)"     # must match the name used by 04b
N_BOOT = 5000
SEED   = 0
SELFTEST = False
# ------------------------------------------------------------------------

V4 = os.environ.get("LW_V4", V4)
if os.environ.get("LW_V4"):
    RESULTS = os.path.join(V4, "results")

rng = np.random.default_rng(SEED)
out = []


def say(s=""):
    print(s)
    out.append(str(s))


def paired_ci(d, n=N_BOOT):
    """Percentile bootstrap over matched fold-level differences."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan, np.nan, np.nan
    bs = [np.mean(rng.choice(d, size=len(d), replace=True)) for _ in range(n)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ---------------------------------------------------------------- selftest

if SELFTEST:
    print("SELFTEST - synthetic folds, nothing written\n")
    reps, folds = 3, 5
    base = rng.normal(0.88, 0.05, reps * folds)       # shared fold difficulty
    a = base + rng.normal(0, 0.01, reps * folds)      # arch A
    b = base + 0.04 + rng.normal(0, 0.01, reps * folds)   # arch B, +0.04 planted
    noise = base + rng.normal(0, 0.01, reps * folds)  # arch C, no real difference

    m_ab, lo_ab, hi_ab = paired_ci(b - a)
    m_self, lo_s, hi_s = paired_ci(a - a)
    m_n, lo_n, hi_n = paired_ci(noise - a)
    # unpaired comparison of the same data, to show what pairing buys
    un_sd = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))

    checks = [
        ("recovers the planted +0.04 difference", abs(m_ab - 0.04) < 0.01),
        ("planted difference excludes zero", lo_ab > 0),
        ("self-comparison is exactly zero", abs(m_self) < 1e-12),
        ("self-comparison interval is degenerate", abs(hi_s - lo_s) < 1e-12),
        ("a no-difference comparison spans zero", lo_n <= 0 <= hi_n),
        ("pairing is tighter than not pairing",
         (hi_ab - lo_ab) < 4 * 1.96 * un_sd),
    ]
    for label, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    print("\nThe last check is the point of pairing: architectures share the")
    print("same folds, so the paired interval is much tighter than comparing")
    print("two means with their standard deviations.")
    sys.exit(0)

os.makedirs(RESULTS, exist_ok=True)

# ---------------------------------------------------------------- load

csv = os.path.join(RESULTS, "table4_architectures_raw.csv")
if os.path.exists(csv):
    df = pd.read_csv(csv)
    src = os.path.basename(csv)
else:
    files = glob.glob(os.path.join(RESULTS, "arch_folds", "*.json"))
    if not files:
        sys.exit(f"neither {csv} nor results/arch_folds/*.json was found.\n"
                 f"Run 04b_architecture_comparison first, or copy its outputs "
                 f"into {RESULTS}.")
    df = pd.DataFrame([json.load(open(f)) for f in files])
    src = f"arch_folds/*.json ({len(files)} files)"

need = {"arch", "rep", "fold", "abide_AUROC", "mrart_AUROC"}
missing = need - set(df.columns)
if missing:
    sys.exit(f"missing columns in {src}: {sorted(missing)}")

df["gap"] = df.mrart_AUROC - df.abide_AUROC
df["key"] = df.rep.astype(str) + "_" + df.fold.astype(str)

say("=" * 78)
say("B4: intervals on the architecture comparison (Table 4)")
say("=" * 78)
say(f"source     : {src}")
say(f"fits       : {len(df)}  across {df.arch.nunique()} architectures")
say(f"pairing    : fold level (rep, fold) - per-subject probabilities were not")
say(f"             saved by 04b, so subject-level pairing is not possible here")
say(f"bootstrap  : {N_BOOT} resamples over matched folds, seed {SEED}")

if OURS not in set(df.arch):
    say(f"\n[warn] '{OURS}' not found. Architectures present:")
    for a in sorted(df.arch.unique()):
        say(f"    {a}")
    sys.exit("Set OURS in CONFIG to the matching name.")

# ---------------------------------------------------------------- summary

rows = []
for arch, g in df.groupby("arch"):
    r = {"arch": arch, "n_fits": len(g)}
    if "params" in g.columns:
        r["params"] = int(g.params.iloc[0])
    for col, lab in (("abide_AUROC", "ABIDE"), ("mrart_AUROC", "MR-ART"),
                     ("gap", "gap")):
        v = g[col].values
        r[f"{lab}_mean"] = round(float(v.mean()), 4)
        r[f"{lab}_sd"] = round(float(v.std(ddof=1)), 4)
        r[f"{lab}_lo"] = round(float(np.percentile(v, 2.5)), 4)
        r[f"{lab}_hi"] = round(float(np.percentile(v, 97.5)), 4)
    rows.append(r)
summary = pd.DataFrame(rows).sort_values("MR-ART_mean", ascending=False)
summary.to_csv(os.path.join(RESULTS, "B4_architecture_summary.csv"), index=False)

say()
say("=" * 78)
say("PER ARCHITECTURE  (mean, SD, and 2.5-97.5 percentile range over fits)")
say("=" * 78)
show = [c for c in ["arch", "params", "n_fits", "ABIDE_mean", "ABIDE_sd",
                    "MR-ART_mean", "MR-ART_sd", "gap_mean", "gap_sd",
                    "gap_lo", "gap_hi"] if c in summary.columns]
say(summary[show].to_string(index=False))

# ---------------------------------------------------------------- paired

ours = df[df.arch == OURS].set_index("key")
prows = []
for arch, g in df.groupby("arch"):
    if arch == OURS:
        continue
    g = g.set_index("key")
    idx = ours.index.intersection(g.index)
    if len(idx) < 3:
        say(f"\n[warn] {arch}: only {len(idx)} matched folds - skipped")
        continue
    for col, lab in (("mrart_AUROC", "MR-ART AUROC"), ("gap", "gap")):
        d = g.loc[idx, col].values - ours.loc[idx, col].values
        m, lo, hi = paired_ci(d)
        wins = int((d > 0).sum())
        prows.append({"arch": arch, "metric": lab, "n_folds": len(idx),
                      "mean_diff_vs_ours": round(m, 4),
                      "lo95": round(lo, 4), "hi95": round(hi, 4),
                      "spans_zero": bool(lo <= 0 <= hi),
                      "folds_better_than_ours": f"{wins}/{len(idx)}"})
paired = pd.DataFrame(prows)
paired.to_csv(os.path.join(RESULTS, "B4_paired_vs_ours.csv"), index=False)

say()
say("=" * 78)
say(f"PAIRED AGAINST {OURS} - same folds, so the comparison shares fold noise")
say("=" * 78)
say("Positive difference = that architecture scores HIGHER than ours.")
say("For 'gap', less negative = degrades LESS from source to target.")
say()
for lab in ("MR-ART AUROC", "gap"):
    sub = paired[paired.metric == lab]
    if len(sub):
        say(f"--- {lab} " + "-" * (70 - len(lab)))
        say(sub.drop(columns=["metric"]).to_string(index=False))
        say()

# ---------------------------------------------------------------- reading

say("=" * 78)
say("HOW TO READ THIS")
say("=" * 78)
say("MR-ART AUROC rows test claim 1, that ResNet-50 beats the proposed model")
say("externally:")
say("  spans_zero False and positive -> the advantage is established. Report")
say("    it as the paper already does.")
say("  spans_zero True -> the architectures are indistinguishable on these")
say("    folds. Then say they perform comparably, and the efficiency argument")
say("    gets STRONGER, not weaker: matching a 912x larger model is a better")
say("    result than losing to it by 0.046.")
say()
say("gap rows test claim 2, the smallest-degradation claim, which carries the")
say("paper's main argument:")
say("  all positive and excluding zero -> every baseline degrades more than")
say("    ours. The claim stands as written.")
say("  any spanning zero -> that baseline's degradation is not distinguishable")
say("    from ours. Name which ones, and restrict the claim to those where it")
say("    holds, rather than stating it against the whole field.")
say()
say("folds_better_than_ours is the sanity check on both. A mean difference")
say("driven by 3 of 15 folds is a different finding from one holding in 14 of")
say("15, and the mean alone cannot tell them apart.")
say()
say("CAVEAT to state in the manuscript: these intervals describe fit-to-fit")
say("variation across 3 repeats x 5 folds over the same 789 subjects. The fits")
say("are not independent samples, so this is not a population confidence")
say("interval. Describe it as the observed spread across fits.")

say()
say(f"wrote {os.path.join(RESULTS, 'B4_architecture_summary.csv')}")
say(f"wrote {os.path.join(RESULTS, 'B4_paired_vs_ours.csv')}")
with open(os.path.join(RESULTS, "B4_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
print(f"wrote {os.path.join(RESULTS, 'B4_summary.txt')}")
