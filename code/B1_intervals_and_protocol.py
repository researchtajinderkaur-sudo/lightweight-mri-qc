"""
B1_intervals_and_protocol.py  -  RUN LOCALLY.  CPU, ~1-2 minutes. No GPU.

Closes three reviewer points at once, because they are the same problem:
numbers reported without their uncertainty, under protocols that do not match.

  B9  Table 1 baselines are point estimates while Table 2 has spreads.
  B8  Table 1 uses 5x10 RepeatedStratifiedKFold; the site-confound table uses
      StratifiedKFold with 5 folds. Two protocols, reported as one.
  B1  No confidence intervals on any comparison, with 41-48 positives.

WHAT IS ACTUALLY WRONG IN TABLE 1
---------------------------------
It is not only missing SDs. The CNN row is mean +/- SD across 50 fits; the four
IQM rows are computed from POOLED out-of-fold probabilities - a single number
with no spread. Pooling averages each subject's prediction over 10 repeats,
which reduces variance, so the pooled estimate is optimistic relative to a
single trained model. Section 2.4 already says this about the CNN. The IQM rows
were not given the same treatment, so the table compares an optimistic estimate
against an honest one.

This script reports both, labelled:
  per-fit mean +/- SD  -> the comparable number, use this in Table 1
  pooled out-of-fold   -> reported separately, as Section 2.4 describes

WHAT IT COMPUTES
----------------
1. Table 1 replacement: all five models under ONE protocol (5x10), per-fit
   mean +/- SD, plus pooled with a bootstrap CI.
2. Table 2 replacement: site-only / IQM / IQM+site under the SAME 5x10
   protocol, so the two tables are finally comparable.
3. MR-ART zero-shot metrics with a SUBJECT-level cluster bootstrap. 100 of 144
   MR-ART subjects contribute scans of both classes, so resampling scans
   independently would understate uncertainty - two scans of one head are not
   two independent observations.
4. Paired bootstrap for model-vs-model differences. Paired because the models
   see the same subjects: an unpaired interval on a difference discards the
   shared noise and is needlessly wide.

WHY PAIRED MATTERS HERE
-----------------------
Table 1 claims the CNN beats the best IQM model by +0.013 AUROC. With 48
positives that may well be noise. The paired interval on the DIFFERENCE is the
only way to say. If it spans zero, the honest statement is that the two are
indistinguishable - which does not weaken the paper, because the efficiency
argument does not depend on winning on accuracy.

SELFTEST
--------
Set SELFTEST = True to run on synthetic data with known structure. It checks
that a known-good separation recovers a high AUROC, that a label-free predictor
lands near 0.5, and that the paired interval on a model compared with itself
contains exactly zero. Run it once so a failure here is distinguishable from a
problem in your data.

INPUTS
    cohort/abide_cohort_extractable.csv
    results/predictions/abide_oof_probs.csv        (scan_id, SITE_ID, y_bad, p_*)
    results/predictions/abide_cnn_oof_probs.csv    (subject, y, p, site)
    results/predictions/mrart_zeroshot_scan_probs.csv  (scan_id, subject_id, y, p)

OUTPUTS
    results/B1_table1_with_ci.csv
    results/B1_table2_site_confound.csv
    results/B1_mrart_intervals.csv
    results/B1_paired_comparisons.csv
    results/B1_summary.txt
"""

import os, sys
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

# ---------------------------------------------------------------- CONFIG
# Runs on the laptop or in Colab; the location is detected, not configured.
IN_COLAB = os.path.isdir("/content")
if IN_COLAB:
    V4 = "/content/drive/MyDrive/lightweight_V4"
else:
    V4 = os.path.join(r"G:\PhD Dataset", "lightweight_V4")
ROOT    = os.path.dirname(V4)
COHORT  = os.path.join(V4, "cohort")
RESULTS = os.path.join(V4, "results")
PREDS   = os.path.join(RESULTS, "predictions")

N_SPLITS, N_REPEATS = 5, 10     # one protocol, used everywhere
N_BOOT = 2000
SEED   = 0
SELFTEST = False                # True -> synthetic check, writes nothing
# ------------------------------------------------------------------------

V4 = os.environ.get("LW_V4", V4)
if os.environ.get("LW_V4"):
    COHORT, RESULTS = os.path.join(V4, "cohort"), os.path.join(V4, "results")
    PREDS = os.path.join(RESULTS, "predictions")

IQM = ["anat_cnr", "anat_efc", "anat_fber", "anat_fwhm", "anat_qi1", "anat_snr"]
rng = np.random.default_rng(SEED)
out = []


def say(s=""):
    print(s)
    out.append(str(s))


# ---------------------------------------------------------------- bootstrap

def cluster_boot(y, p, groups=None, n=N_BOOT, stat="auroc"):
    """Percentile bootstrap. With `groups`, resample GROUPS and take all their
    rows - the cluster bootstrap. Without, rows are already one per subject.

    Resamples containing a single class cannot yield AUROC, so they are skipped
    and counted rather than replaced, which would bias the interval."""
    f = roc_auc_score if stat == "auroc" else average_precision_score
    vals = []
    if groups is None:
        idx = np.arange(len(y))
        for _ in range(n):
            s = rng.choice(idx, size=len(idx), replace=True)
            if len(np.unique(y[s])) < 2:
                continue
            vals.append(f(y[s], p[s]))
    else:
        uniq = np.unique(groups)
        where = {g: np.flatnonzero(groups == g) for g in uniq}
        for _ in range(n):
            picked = rng.choice(uniq, size=len(uniq), replace=True)
            s = np.concatenate([where[g] for g in picked])
            if len(np.unique(y[s])) < 2:
                continue
            vals.append(f(y[s], p[s]))
    if not vals:
        return np.nan, np.nan, 0
    return (float(np.percentile(vals, 2.5)),
            float(np.percentile(vals, 97.5)), len(vals))


def paired_boot(y, pa, pb, groups=None, n=N_BOOT):
    """Bootstrap the DIFFERENCE in AUROC between two models on the same rows."""
    diffs = []
    if groups is None:
        idx = np.arange(len(y))
        draw = lambda: rng.choice(idx, size=len(idx), replace=True)
    else:
        uniq = np.unique(groups)
        where = {g: np.flatnonzero(groups == g) for g in uniq}
        draw = lambda: np.concatenate(
            [where[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
    for _ in range(n):
        s = draw()
        if len(np.unique(y[s])) < 2:
            continue
        diffs.append(roc_auc_score(y[s], pa[s]) - roc_auc_score(y[s], pb[s]))
    if not diffs:
        return np.nan, np.nan, np.nan, 0
    d = np.asarray(diffs)
    return (float(d.mean()), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)), len(d))


# ---------------------------------------------------------------- selftest

if SELFTEST:
    print("SELFTEST - synthetic data, nothing written\n")
    n = 400
    yy = (np.arange(n) % 10 == 0).astype(int)          # 10% prevalence
    good = np.where(yy == 1, 0.8, 0.2) + rng.normal(0, 0.05, n)
    noise = rng.random(n)                              # carries no label info
    a1 = roc_auc_score(yy, good)
    a2 = roc_auc_score(yy, noise)
    lo, hi, k = cluster_boot(yy, good)
    m, dlo, dhi, _ = paired_boot(yy, good, good)       # model vs itself
    g = np.repeat(np.arange(n // 4), 4)                # 4 rows per subject
    clo, chi, _ = cluster_boot(yy, good, groups=g)
    checks = [
        ("separated predictor gives high AUROC", a1 > 0.95),
        ("label-free predictor lands near 0.5", abs(a2 - 0.5) < 0.12),
        ("CI brackets the point estimate", lo <= a1 <= hi),
        ("self-comparison difference is exactly 0", abs(m) < 1e-9),
        ("self-comparison interval is degenerate", abs(dhi - dlo) < 1e-9),
        ("cluster CI is wider than the naive CI", (chi - clo) >= (hi - lo)),
        ("bootstrap used most resamples", k > 0.8 * N_BOOT),
    ]
    for label, passed in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {label}")
    print("\nAll PASS means the machinery is sound. Set SELFTEST = False and "
          "run on your data.")
    sys.exit(0)

os.makedirs(RESULTS, exist_ok=True)

# ---------------------------------------------------------------- load

def need(p, what):
    if not os.path.exists(p):
        sys.exit(f"{what} not found:\n  {p}\nFix the CONFIG block above.")
    return p


d = pd.read_csv(need(os.path.join(COHORT, "abide_cohort_extractable.csv"),
                     "cohort")).dropna(subset=IQM).reset_index(drop=True)
X = d[IQM].values
y = (d.quality == 0).astype(int).values
site = d.SITE_ID.values
prev = y.mean()

say("=" * 78)
say("B1: one protocol, per-fit spreads, and intervals on every comparison")
say("=" * 78)
say(f"cohort      : n={len(d)}  positives={int(y.sum())}  prevalence={prev:.4f}")
say(f"protocol    : {N_SPLITS}-fold stratified CV x {N_REPEATS} repeats "
    f"= {N_SPLITS*N_REPEATS} fits, applied to EVERY model below")
say(f"bootstrap   : {N_BOOT} resamples, seed {SEED}")


def models():
    return {
        "Random forest (IQM)": RandomForestClassifier(
            300, class_weight="balanced", random_state=42),
        "Decision tree (IQM)": DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=42),
        "SVM (IQM)": SVC(kernel="rbf", class_weight="balanced",
                         probability=True, random_state=42),
        "k-NN (IQM)": KNeighborsClassifier(n_neighbors=5),
    }


def run_cv(Xin, yin, names=None):
    """Return per-fit metrics AND pooled out-of-fold probabilities.

    Per-fit is the comparable number. Pooled is reported separately because
    averaging repeats per subject reduces variance and flatters the estimate.
    """
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                 random_state=SEED)
    per_fit = {k: [] for k in (names or models())}
    acc = {k: np.zeros(len(yin)) for k in per_fit}
    cnt = np.zeros(len(yin))
    for tr, te in cv.split(Xin, yin):
        sc = StandardScaler().fit(Xin[tr])
        Xtr, Xte = sc.transform(Xin[tr]), sc.transform(Xin[te])
        for name, m in models().items():
            if name not in per_fit:
                continue
            m.fit(Xtr, yin[tr])
            pr = m.predict_proba(Xte)[:, 1]
            if len(np.unique(yin[te])) > 1:
                per_fit[name].append((roc_auc_score(yin[te], pr),
                                      average_precision_score(yin[te], pr)))
            acc[name][te] += pr
        cnt[te] += 1
    pooled = {k: v / np.maximum(cnt, 1) for k, v in acc.items()}
    return per_fit, pooled


say("\nfitting IQM baselines under the single protocol...")
per_fit, pooled = run_cv(X, y)

# ---- CNN row, from saved out-of-fold probabilities
cnn = None
f_cnn = os.path.join(PREDS, "abide_cnn_oof_probs.csv")
if os.path.exists(f_cnn):
    c = pd.read_csv(f_cnn)
    idc = "subject" if "subject" in c.columns else c.columns[0]
    pc = "p" if "p" in c.columns else [x for x in c.columns if x.startswith("p")][0]
    s = pd.Series(c[pc].values, index=c[idc].astype(str))
    common = pd.Index(d.scan_id.astype(str)).intersection(s.index)
    if len(common) > 20:
        cnn = (s.loc[common].values.astype(float),
               pd.Series(y, index=d.scan_id.astype(str)).loc[common].values)
        say(f"CNN out-of-fold: {len(common)} subjects matched")
else:
    say(f"[warn] {os.path.basename(f_cnn)} absent - CNN row omitted. It is on "
        f"Drive; copy it into results/predictions/.")

# ---------------------------------------------------------------- Table 1

rows = []
for name, vals in per_fit.items():
    a = np.array(vals)
    pl = pooled[name]
    lo, hi, nb = cluster_boot(y, pl)
    rows.append({
        "model": name, "n_fits": len(a),
        "AUROC_perfit_mean": round(a[:, 0].mean(), 4),
        "AUROC_perfit_sd": round(a[:, 0].std(ddof=1), 4),
        "AUPRC_perfit_mean": round(a[:, 1].mean(), 4),
        "AUPRC_perfit_sd": round(a[:, 1].std(ddof=1), 4),
        "AUPRC_lift_perfit": round(a[:, 1].mean() / prev, 2),
        "AUROC_pooled": round(roc_auc_score(y, pl), 4),
        "AUROC_pooled_lo95": round(lo, 4),
        "AUROC_pooled_hi95": round(hi, 4),
        "AUPRC_pooled": round(average_precision_score(y, pl), 4),
    })

if cnn is not None:
    pc_, yc_ = cnn
    lo, hi, _ = cluster_boot(yc_, pc_)
    rows.append({
        "model": "Lightweight CNN (ours)", "n_fits": np.nan,
        "AUROC_perfit_mean": np.nan, "AUROC_perfit_sd": np.nan,
        "AUPRC_perfit_mean": np.nan, "AUPRC_perfit_sd": np.nan,
        "AUPRC_lift_perfit": np.nan,
        "AUROC_pooled": round(roc_auc_score(yc_, pc_), 4),
        "AUROC_pooled_lo95": round(lo, 4), "AUROC_pooled_hi95": round(hi, 4),
        "AUPRC_pooled": round(average_precision_score(yc_, pc_), 4),
    })

t1 = pd.DataFrame(rows)
t1.to_csv(os.path.join(RESULTS, "B1_table1_with_ci.csv"), index=False)

say()
say("=" * 78)
say("TABLE 1 REPLACEMENT")
say("=" * 78)
say(t1.to_string(index=False))
say()
say("  Use the per-fit mean +/- SD columns in the manuscript. They are what")
say("  the CNN row already reports, so the models become comparable.")
say("  Report the pooled columns separately and say they are pooled, as")
say("  Section 2.4 already does for the CNN.")
if cnn is not None:
    say()
    say("  The CNN row has no per-fit columns here because this script reads")
    say("  its saved out-of-fold probabilities rather than refitting it. Take")
    say("  the CNN per-fit mean +/- SD from the training run's own per-fold CSV.")

# ---------------------------------------------------------------- Table 2

say()
say("=" * 78)
say("TABLE 2 REPLACEMENT - site confounding, same protocol as Table 1")
say("=" * 78)
S = OneHotEncoder(sparse_output=False, handle_unknown="ignore"
                  ).fit_transform(d[["SITE_ID"]])
rows2 = []
for label, mat in [("Site identity alone (no image data)", S),
                   ("Image quality metrics", X),
                   ("Metrics + site", np.hstack([X, S]))]:
    pf, pooled2 = run_cv(mat, y, names={"Random forest (IQM)": None})
    a = np.array(pf["Random forest (IQM)"])
    pl = pooled2["Random forest (IQM)"]
    lo, hi, _ = cluster_boot(y, pl)
    rows2.append({"feature_set": label,
                  "AUROC_perfit_mean": round(a[:, 0].mean(), 4),
                  "AUROC_perfit_sd": round(a[:, 0].std(ddof=1), 4),
                  "AUPRC_perfit_mean": round(a[:, 1].mean(), 4),
                  "AUPRC_perfit_sd": round(a[:, 1].std(ddof=1), 4),
                  "AUROC_pooled": round(roc_auc_score(y, pl), 4),
                  "AUROC_pooled_lo95": round(lo, 4),
                  "AUROC_pooled_hi95": round(hi, 4),
                  "AUPRC_pooled": round(average_precision_score(y, pl), 4)})
t2 = pd.DataFrame(rows2)
t2.to_csv(os.path.join(RESULTS, "B1_table2_site_confound.csv"), index=False)
say(t2.to_string(index=False))
say()
say("  These numbers will differ from the submitted Table 2, which used")
say("  5-fold StratifiedKFold rather than 5x10. That is the point of B8 -")
say("  one protocol, stated once in Section 2.4.")

# ---------------------------------------------------------------- MR-ART

say()
say("=" * 78)
say("MR-ART ZERO-SHOT, SUBJECT-LEVEL CLUSTER BOOTSTRAP")
say("=" * 78)
f_mr = os.path.join(PREDS, "mrart_zeroshot_scan_probs.csv")
if os.path.exists(f_mr):
    m = pd.read_csv(f_mr)
    ycol = "y" if "y" in m.columns else "y_true"
    gcol = "subject_id" if "subject_id" in m.columns else None
    ym, pm = m[ycol].values.astype(int), m["p"].values.astype(float)
    say(f"  scans={len(m)}  positives={int(ym.sum())}  "
        f"prevalence={ym.mean():.4f}")
    rows3 = []
    for stat in ("auroc", "auprc"):
        pt = (roc_auc_score if stat == "auroc" else average_precision_score)(ym, pm)
        lo_n, hi_n, _ = cluster_boot(ym, pm, groups=None, stat=stat)
        if gcol:
            g = m[gcol].astype(str).values
            lo_c, hi_c, nb = cluster_boot(ym, pm, groups=g, stat=stat)
            say(f"  {stat.upper():5s} = {pt:.4f}   "
                f"scan-level CI [{lo_n:.4f}, {hi_n:.4f}]   "
                f"subject-cluster CI [{lo_c:.4f}, {hi_c:.4f}]")
            rows3.append({"metric": stat.upper(), "value": round(pt, 4),
                          "scan_lo95": round(lo_n, 4), "scan_hi95": round(hi_n, 4),
                          "cluster_lo95": round(lo_c, 4),
                          "cluster_hi95": round(hi_c, 4),
                          "n_subjects": int(pd.Series(g).nunique()),
                          "n_scans": len(m)})
        else:
            say(f"  [warn] no subject_id column - only the scan-level CI is "
                f"available, and it is too narrow. Add subject_id to this file.")
            rows3.append({"metric": stat.upper(), "value": round(pt, 4),
                          "scan_lo95": round(lo_n, 4),
                          "scan_hi95": round(hi_n, 4)})
    pd.DataFrame(rows3).to_csv(os.path.join(RESULTS, "B1_mrart_intervals.csv"),
                               index=False)
    say()
    say("  Report the subject-cluster interval. The scan-level one is")
    say("  anticonservative: 100 of 144 subjects contribute scans of both")
    say("  classes, so scans from one head are not independent observations.")
    say("  If the two intervals are close, say so - it means the clustering")
    say("  happened not to matter here, which is worth one sentence.")
else:
    say(f"  [warn] {os.path.basename(f_mr)} not found in {PREDS}")

# ---------------------------------------------------------------- paired

say()
say("=" * 78)
say("PAIRED COMPARISONS - intervals on DIFFERENCES, same subjects both models")
say("=" * 78)
pairs, ys = {}, pd.Series(y, index=d.scan_id.astype(str))
for name in per_fit:
    pairs[name] = pd.Series(pooled[name], index=d.scan_id.astype(str))
if cnn is not None:
    pc_, yc_ = cnn
    f_cnn_s = pd.read_csv(f_cnn)
    idc = "subject" if "subject" in f_cnn_s.columns else f_cnn_s.columns[0]
    pcl = "p" if "p" in f_cnn_s.columns else [x for x in f_cnn_s.columns
                                              if x.startswith("p")][0]
    pairs["Lightweight CNN (ours)"] = pd.Series(
        f_cnn_s[pcl].values, index=f_cnn_s[idc].astype(str))

rows4 = []
names = list(pairs)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = names[i], names[j]
        idx = pairs[a].index.intersection(pairs[b].index).intersection(ys.index)
        if len(idx) < 50:
            continue
        yy = ys.loc[idx].values
        pa = pairs[a].loc[idx].values.astype(float)
        pb = pairs[b].loc[idx].values.astype(float)
        md, lo, hi, nb = paired_boot(yy, pa, pb)
        spans0 = lo <= 0 <= hi
        rows4.append({"model_A": a, "model_B": b, "n": len(idx),
                      "AUROC_A": round(roc_auc_score(yy, pa), 4),
                      "AUROC_B": round(roc_auc_score(yy, pb), 4),
                      "delta_mean": round(md, 4),
                      "delta_lo95": round(lo, 4), "delta_hi95": round(hi, 4),
                      "spans_zero": spans0})
pc_df = pd.DataFrame(rows4)
if len(pc_df):
    pc_df.to_csv(os.path.join(RESULTS, "B1_paired_comparisons.csv"), index=False)
    say(pc_df.to_string(index=False))
    say()
    say("  spans_zero = True means the two models are indistinguishable on")
    say("  this cohort. Where that applies to the CNN vs the random forest,")
    say("  the +0.013 AUROC in Table 1 cannot be claimed as an improvement.")
    say()
    say("  That is not a problem for the paper. The contribution is that a")
    say("  25,857-parameter model MATCHES the metric-based baselines while")
    say("  reading images directly and needing no prior metric computation.")
    say("  'Matches, at 1/900th the size' is a cleaner claim than a 0.013")
    say("  win that the data cannot support - and a reviewer who checks will")
    say("  trust the rest of the paper more for it.")
else:
    say("  no comparable pairs found")

# ------------------------------------------------- Table 4, paired by fold

say()
say("=" * 78)
say("TABLE 4 - ARCHITECTURE COMPARISON, PAIRED ACROSS FOLDS")
say("=" * 78)

f_arch = os.path.join(RESULTS, "table4_architectures_raw.csv")
if not os.path.exists(f_arch):
    say(f"  [skip] {os.path.basename(f_arch)} not found in {RESULTS}")
    say("  Table 4 keeps its point estimates and no interval can be given.")
else:
    a = pd.read_csv(f_arch)
    need_cols = {"arch", "rep", "fold"}
    if not need_cols.issubset(a.columns):
        say(f"  [skip] expected columns {sorted(need_cols)}; found "
            f"{list(a.columns)}")
    else:
        a["foldkey"] = a.rep.astype(str) + "_" + a.fold.astype(str)
        say(f"  {a.arch.nunique()} architectures x "
            f"{a.foldkey.nunique()} folds")
        say()
        say("  04b saved per-fold METRICS but discarded the per-fold")
        say("  probabilities, so a subject-level bootstrap is impossible here.")
        say("  Pairing across folds is what the stored data supports: each")
        say("  architecture saw the same split, so the fold is the natural")
        say("  pairing unit and the shared split-to-split variation cancels.")
        say("  It is a weaker interval than Table 1's, and should be")
        say("  described as across-fold rather than across-subject.")

        arows = []
        for metric in [c for c in ("abide_AUROC", "mrart_AUROC") if c in a.columns]:
            piv = a.pivot_table(index="foldkey", columns="arch", values=metric)
            piv = piv.dropna()
            if len(piv) < 3:
                continue
            say()
            say(f"  --- {metric}, {len(piv)} complete folds " + "-" * 32)
            means = piv.mean().sort_values(ascending=False)
            for k, v in means.items():
                say(f"      {k:26s} {v:.4f} +/- {piv[k].std(ddof=1):.4f}")
            ours = next((c for c in piv.columns
                         if "our" in c.lower() or "light" in c.lower()
                         or "propos" in c.lower()), None)
            if ours is None:
                say("      [warn] could not identify the proposed model by name;"
                    " pairing every architecture against the best instead")
                ours = means.index[0]
            for other in piv.columns:
                if other == ours:
                    continue
                d = (piv[other] - piv[ours]).values      # other minus ours
                md = float(d.mean())
                # percentile bootstrap over folds, the available unit
                bs = [float(np.mean(rng.choice(d, size=len(d), replace=True)))
                      for _ in range(N_BOOT)]
                lo, hi = (float(np.percentile(bs, 2.5)),
                          float(np.percentile(bs, 97.5)))
                spans0 = lo <= 0 <= hi
                arows.append({"metric": metric, "reference": ours,
                              "architecture": other, "n_folds": len(d),
                              "delta_mean": round(md, 4),
                              "delta_lo95": round(lo, 4),
                              "delta_hi95": round(hi, 4),
                              "spans_zero": spans0})
                say(f"      {other:26s} vs {ours}: {md:+.4f}  "
                    f"[{lo:+.4f}, {hi:+.4f}]  "
                    f"{'spans zero' if spans0 else 'EXCLUDES zero'}")
        # --- the transfer-gap test that Section 4.2 actually rests on
        if {"abide_AUROC", "mrart_AUROC"}.issubset(a.columns):
            say()
            say("  --- source-to-target DEGRADATION, paired by fold " + "-" * 21)
            say("  Section 4.2 argues that limited capacity constrains how much")
            say("  dataset-specific variation a network absorbs, evidenced by")
            say("  the smallest degradation. That is a claim about the")
            say("  DIFFERENCE of differences, so it needs its own test: per")
            say("  fold, gap = MR-ART AUROC - ABIDE AUROC, then the paired")
            say("  difference in gap between each architecture and ours.")
            say()
            a["gap"] = a.mrart_AUROC - a.abide_AUROC
            gp = a.pivot_table(index="foldkey", columns="arch",
                               values="gap").dropna()
            if len(gp) >= 3:
                for k, v in gp.mean().sort_values(ascending=False).items():
                    say(f"      {k:26s} gap {v:+.4f} +/- {gp[k].std(ddof=1):.4f}")
                ours_g = next((c for c in gp.columns
                               if "our" in c.lower() or "light" in c.lower()
                               or "propos" in c.lower()), gp.mean().idxmax())
                say()
                for other in gp.columns:
                    if other == ours_g:
                        continue
                    d = (gp[other] - gp[ours_g]).values
                    md = float(d.mean())
                    bs = [float(np.mean(rng.choice(d, size=len(d), replace=True)))
                          for _ in range(N_BOOT)]
                    lo, hi = (float(np.percentile(bs, 2.5)),
                              float(np.percentile(bs, 97.5)))
                    spans0 = lo <= 0 <= hi
                    arows.append({"metric": "degradation_gap",
                                  "reference": ours_g, "architecture": other,
                                  "n_folds": len(d), "delta_mean": round(md, 4),
                                  "delta_lo95": round(lo, 4),
                                  "delta_hi95": round(hi, 4),
                                  "spans_zero": spans0})
                    say(f"      {other:26s} vs {ours_g}: {md:+.4f}  "
                        f"[{lo:+.4f}, {hi:+.4f}]  "
                        f"{'spans zero' if spans0 else 'EXCLUDES zero'}")
                say()
                say("  A NEGATIVE delta means that architecture degrades MORE")
                say("  than ours, i.e. it supports the Section 4.2 argument.")
                say("  Where the interval excludes zero, the transfer-stability")
                say("  claim holds against that architecture and can be stated.")
                say("  Where it spans zero, it cannot - and since this is the")
                say("  paper's central mechanistic argument, say precisely which")
                say("  architectures it holds against rather than asserting it")
                say("  in general.")

        if arows:
            pd.DataFrame(arows).to_csv(
                os.path.join(RESULTS, "B1_architecture_paired.csv"), index=False)
            say()
            say("  Read this the same way as Table 1's comparisons. Where an")
            say("  interval spans zero, the two architectures are")
            say("  indistinguishable on this data and the manuscript should")
            say("  not state a winner. Where it excludes zero, the difference")
            say("  is real and the efficiency argument carries it: report both")
            say("  the gap and the parameter ratio in the same sentence.")

say()
say("=" * 78)
say("A REPRODUCIBILITY NOTE WORTH ACTING ON")
say("=" * 78)
say("02, 03 and 05 all write per-fold probabilities before computing any")
say("metric, which is what the README claims for the whole pipeline. 04b does")
say("not - it stores only summary metrics per fold. So every number in the")
say("paper is recomputable from stored predictions EXCEPT Table 4.")
say()
say("Two honest options:")
say("  * rerun 04b with probability saving added (about 3.5 h on Pro+), which")
say("    also enables the full subject-level analysis for those four")
say("    architectures - but expect Table 4 to shift slightly, since GPU")
say("    training is not bit-deterministic; or")
say("  * leave it and narrow the README and Section 2.10 claim to the")
say("    analyses it actually covers.")
say()
say("Do NOT leave the broad claim standing while Table 4 cannot meet it.")

say()
say(f"wrote {os.path.join(RESULTS, 'B1_table1_with_ci.csv')}")
say(f"wrote {os.path.join(RESULTS, 'B1_table2_site_confound.csv')}")
say(f"wrote {os.path.join(RESULTS, 'B1_mrart_intervals.csv')}")
say(f"wrote {os.path.join(RESULTS, 'B1_paired_comparisons.csv')}")
with open(os.path.join(RESULTS, "B1_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
print(f"wrote {os.path.join(RESULTS, 'B1_summary.txt')}")
