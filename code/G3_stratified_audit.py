"""
G3_stratified_audit.py  -  RUN ANYWHERE. CPU, ~3 minutes. No GPU.

Three jobs, all of which G1 and G2 left undone.

1. AN AUDITABLE STRATUM MANIFEST
   G2 reported "within_site_pairs: 1596" and nothing else. A reviewer has to
   take that on trust. This writes out, site by site, how many subjects and
   positives each contributed, how many within-site discordant pairs it
   supplies, and whether it entered the stratified average at all - together
   with the totals, so the inclusion rule is visible rather than asserted.

2. A PER-SITE x PER-MODEL AUROC MATRIX
   Proves every model was evaluated on the identical strata. Goes in the
   supplementary material; it is the evidence behind the stratified column.

3. THE PAIRED TEST
   G2's stratified intervals overlap - CNN [0.698, 0.909] against the IQM
   forest [0.559, 0.807] - so the difference is unresolved by those intervals.
   They are independent bootstraps. This resamples subjects WITHIN SITE once
   per replicate and scores both models on that same resample, which is the
   test the rest of this revision applies to every other comparison.

   Sign convention: delta = CNN minus baseline. Positive favours the CNN.

4. AN ARTIFACT CHECK THAT ACTUALLY WORKS
   G2's single-fit-versus-pooled diagnostic was not informative: a 300-tree
   forest on six features memorises its training data, so the gap it showed
   was overfitting, not the pooling artifact. The honest check is to compute
   within-site AUROC PER FIT - each subject scored by one model, no averaging
   across repeats - which the artifact cannot touch. That is done here for the
   metric-based models, and for the CNN if its per-fold prediction files can
   be found.

WHY THE ARTIFACT MATTERS
------------------------
Pooling out-of-fold predictions sent the site-only model to 0.06, far below
its true 0.5, because holding out a positive lowers that site's learned base
rate and so lowers the held-out positive's own score. The IQM features carry
scanner signatures, so those models may hold a partial base-rate component and
be depressed the same way - which would overstate the CNN's advantage. Until
the per-fit figures agree with the pooled ones, the size of that advantage is
not safe to report.

OUTPUTS
    results/G3_stratum_manifest.csv
    results/G3_per_site_per_model.csv
    results/G3_paired_stratified.csv
    results/G3_perfit_stratified.csv
    results/G3_summary.txt
"""

import os, sys, glob, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", category=FutureWarning)
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------- CONFIG
if os.path.isdir("/content"):
    V4 = "/content/drive/MyDrive/lightweight_V4"
else:
    V4 = os.path.join(r"G:\PhD Dataset", "lightweight_V4")

COHORT = os.path.join(V4, "cohort")
RESULTS = os.path.join(V4, "results")
PREDS = os.path.join(RESULTS, "predictions")

IQM = ["anat_cnr", "anat_efc", "anat_fber", "anat_fwhm", "anat_qi1", "anat_snr"]
N_SPLITS, N_REPEATS = 5, 10
N_BOOT = 4000
SEED = 0
DO_PERFIT = True          # set False to skip the refit and run in seconds
SELFTEST = False
# ------------------------------------------------------------------------

V4 = os.environ.get("LW_V4", V4)
if os.environ.get("LW_V4"):
    COHORT = os.path.join(V4, "cohort")
    RESULTS = os.path.join(V4, "results")
    PREDS = os.path.join(RESULTS, "predictions")

if os.path.isdir("/content") and not os.path.isdir(V4):
    try:
        from google.colab import drive
        print("mounting Google Drive ...")
        drive.mount("/content/drive")
    except Exception as e:
        print(f"[!] could not mount Drive: {e}")

rng = np.random.default_rng(SEED)
out = []


def say(s=""):
    print(s)
    out.append(str(s))


def strat_auroc(y, p, site):
    num = den = 0.0
    for s in pd.unique(site):
        m = site == s
        a, b = int(y[m].sum()), int((y[m] == 0).sum())
        if a and b:
            num += a * b * roc_auc_score(y[m], p[m])
            den += a * b
    return (num / den if den else np.nan), den


def paired_strat(y, pa, pb, site, n=N_BOOT):
    """Resample subjects within site once per replicate; score both models."""
    a0, _ = strat_auroc(y, pa, site)
    b0, _ = strat_auroc(y, pb, site)
    idx = {s: np.flatnonzero(site == s) for s in pd.unique(site)}
    d = []
    for _ in range(n):
        take = np.concatenate([rng.choice(v, size=len(v), replace=True)
                               for v in idx.values()])
        xa, den = strat_auroc(y[take], pa[take], site[take])
        xb, _ = strat_auroc(y[take], pb[take], site[take])
        if den and not (np.isnan(xa) or np.isnan(xb)):
            d.append(xb - xa)
    d = np.asarray(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return a0, b0, b0 - a0, float(lo), float(hi), float(min(p, 1.0))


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


# ---------------------------------------------------------------- selftest
if SELFTEST:
    print("SELFTEST - synthetic, nothing read or written\n")
    r = np.random.default_rng(3)
    sites = np.repeat([f"S{i}" for i in range(6)], 70)
    n = len(sites)
    y = np.concatenate([(r.random(70) < (0.0 if i < 2 else 0.2)).astype(int)
                        for i in range(6)])
    good = y + r.normal(0, 0.4, n)
    same = good.copy()
    worse = 0.3 * y + r.normal(0, 0.4, n)
    a, _ = strat_auroc(y, good, sites)
    _, _, d0, lo0, hi0, _ = paired_strat(y, good, same, sites, n=400)
    _, _, d1, lo1, hi1, _ = paired_strat(y, good, worse, sites, n=400)
    _, den = strat_auroc(y, good, sites)
    empty = [s for s in pd.unique(sites) if y[sites == s].sum() == 0]
    checks = [
        ("zero-positive sites contribute no pairs",
         den == sum(int(y[sites == s].sum()) * int((y[sites == s] == 0).sum())
                    for s in pd.unique(sites))),
        ("and are identifiable as such", len(empty) == 2),
        ("identical models give a paired delta of exactly 0", abs(d0) < 1e-12),
        ("with a zero-width interval", abs(lo0) < 1e-9 and abs(hi0) < 1e-9),
        ("a worse model gives a negative delta", d1 < 0),
        ("stratified AUROC is in range", 0.0 <= a <= 1.0),
    ]
    for lbl, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {lbl}")
    sys.exit(0)

say("=" * 78)
say("G3: auditable stratification, paired tests, and a real artifact check")
say("=" * 78)

f_iqm = os.path.join(PREDS, "iqm_oof_probs.csv")
f_cnn = os.path.join(PREDS, "abide_cnn_oof_probs.csv")
for f in (f_iqm, f_cnn):
    if not os.path.exists(f):
        sys.exit(f"not found: {f}\nRun G2 first (it writes iqm_oof_probs.csv).")

q = pd.read_csv(f_iqm)
c = pd.read_csv(f_cnn)
mcols = [x for x in q.columns if x not in ("scan_id", "SITE_ID", "y")]
cp = [x for x in ("p", "prob", "p_mean") if x in c.columns][0]
cid = [x for x in ("subject", "scan_id", "subject_id") if x in c.columns][0]
q["_id"] = q["scan_id"].astype(str)
c["_id"] = c[cid].astype(str)

j = q.merge(c[["_id", "y", cp]], on="_id", suffixes=("", "_cnn"))
say(f"IQM predictions : {len(q)} subjects")
say(f"CNN predictions : {len(c)} subjects")
say(f"matched on id   : {len(j)} subjects  "
    f"(the paired tests use exactly these)")
if len(j) < 0.95 * min(len(q), len(c)):
    sys.exit("too few matched - the id columns are not the same format")
ycheck = (j["y"] == j["y_cnn"]).all()
say(f"labels agree between the two files: {ycheck}")
if not ycheck:
    sys.exit("label mismatch between files - stop and reconcile")

y = j["y"].values.astype(int)
site = j["SITE_ID"].astype(str).values
j = j.rename(columns={cp: "Lightweight CNN (ours)"})
ALL = ["Lightweight CNN (ours)"] + mcols

# ------------------------------------------------- 1. stratum manifest
say()
say("=" * 78)
say("1. STRATUM MANIFEST - which sites enter the stratified average")
say("=" * 78)
rows = []
for s in sorted(pd.unique(site)):
    m = site == s
    a, b = int(y[m].sum()), int((y[m] == 0).sum())
    rows.append({"site": s, "n": int(m.sum()), "positives": a, "negatives": b,
                 "within_site_pairs": a * b, "enters_stratified": a * b > 0,
                 "interpretable_3plus_pos": a >= 3})
man = pd.DataFrame(rows).sort_values("within_site_pairs", ascending=False)
man.to_csv(os.path.join(RESULTS, "G3_stratum_manifest.csv"), index=False)
say(man.to_string(index=False))

inc = man[man.enters_stratified]
exc = man[~man.enters_stratified]
tot = int(man.within_site_pairs.sum())
say()
say(f"sites entering the stratified average : {len(inc)} of {len(man)}")
say(f"subjects at those sites              : {int(inc.n.sum())} of "
    f"{int(man.n.sum())}")
say(f"within-site discordant pairs         : {tot:,}")
say(f"sites excluded (no positives)        : {len(exc)} "
    f"({int(exc.n.sum())} subjects)")
say(f"  {', '.join(exc.site)}")
say()
say("A site with no positives supplies n_pos x n_neg = 0 within-site pairs, so")
say("it carries zero weight. The exclusion is arithmetic, not a choice, and it")
say("is identical for every model below. AUROC is undefined at those sites;")
say("specificity is the quantity reported there (Section 3.2).")
top2 = inc.head(2)
say()
say(f"concentration: {', '.join(top2.site)} supply "
    f"{int(top2.within_site_pairs.sum())} of {tot:,} pairs "
    f"({100*top2.within_site_pairs.sum()/tot:.0f}%). State this in the text.")

# ------------------------------------------------- 2. per-site x per-model
say()
say("=" * 78)
say("2. PER-SITE AUROC FOR EVERY MODEL - same strata, side by side")
say("=" * 78)
mat = {"site": [], "n": [], "positives": [], "pairs": []}
for m_ in ALL:
    mat[m_] = []
for s in man.site:
    k = site == s
    a, b = int(y[k].sum()), int((y[k] == 0).sum())
    mat["site"].append(s)
    mat["n"].append(int(k.sum()))
    mat["positives"].append(a)
    mat["pairs"].append(a * b)
    for m_ in ALL:
        mat[m_].append(round(roc_auc_score(y[k], j[m_].values[k]), 4)
                       if a and b else None)
pm = pd.DataFrame(mat)
pm.to_csv(os.path.join(RESULTS, "G3_per_site_per_model.csv"), index=False)
say(pm.to_string(index=False))
say()
say("Every column is computed on the same rows. This table is the evidence")
say("behind the stratified column in Table 2; put it in the supplementary.")

# ------------------------------------------------- 3. paired tests
say()
say("=" * 78)
say("3. PAIRED COMPARISONS - CNN against each baseline, within site")
say("=" * 78)
say("delta = CNN minus baseline; positive favours the CNN.")
say(f"subjects resampled within site, {N_BOOT} replicates, seed {SEED}")
say()
prow = []
for m_ in mcols:
    a, b, d, lo, hi, pv = paired_strat(y, j[m_].values,
                                       j["Lightweight CNN (ours)"].values, site)
    verdict = "EXCLUDES zero" if not (lo <= 0 <= hi) else "spans zero"
    say(f"vs {m_:<36s} {a:.4f} -> {b:.4f}   delta {d:+.4f} "
        f"[{lo:+.4f}, {hi:+.4f}]  p={pv:.4f}  {verdict}")
    prow.append({"baseline": m_, "baseline_stratified": round(a, 4),
                 "cnn_stratified": round(b, 4), "delta": round(d, 4),
                 "lo95": round(lo, 4), "hi95": round(hi, 4),
                 "p": round(pv, 4), "spans_zero": bool(lo <= 0 <= hi)})
pd.DataFrame(prow).to_csv(os.path.join(RESULTS, "G3_paired_stratified.csv"),
                          index=False)

# ------------------------------------------------- 4. per-fit artifact check
if DO_PERFIT:
    say()
    say("=" * 78)
    say("4. PER-FIT WITHIN-SITE AUROC - immune to the pooling artifact")
    say("=" * 78)
    f_cohort = os.path.join(COHORT, "abide_cohort_extractable.csv")
    frows = []
    if os.path.exists(f_cohort):
        d_ = pd.read_csv(f_cohort).dropna(subset=IQM).reset_index(drop=True)
        X = d_[IQM].values
        yy = (d_.quality == 0).astype(int).values
        ss = d_.SITE_ID.astype(str).values
        S = OneHotEncoder(sparse_output=False, handle_unknown="ignore"
                          ).fit_transform(d_[["SITE_ID"]])
        for label, Xin, which in [
                ("Site identity alone (no image data)", S, "Random forest (IQM)"),
                ("Image quality metrics", X, "Random forest (IQM)"),
                ("Metrics + site", np.hstack([X, S]), "Random forest (IQM)"),
                ("Decision tree (IQM)", X, "Decision tree (IQM)"),
                ("SVM (IQM)", X, "SVM (IQM)"),
                ("k-NN (IQM)", X, "k-NN (IQM)")]:
            cv = RepeatedStratifiedKFold(n_splits=N_SPLITS,
                                         n_repeats=N_REPEATS, random_state=SEED)
            vals = []
            for tr, te in cv.split(Xin, yy):
                sc = StandardScaler().fit(Xin[tr])
                mm = models()[which]
                mm.fit(sc.transform(Xin[tr]), yy[tr])
                pr = mm.predict_proba(sc.transform(Xin[te]))[:, 1]
                a_, den_ = strat_auroc(yy[te], pr, ss[te])
                if den_ and not np.isnan(a_):
                    vals.append(a_)
            say(f"  {label:<36s} per-fit {np.mean(vals):.4f} "
                f"+/- {np.std(vals, ddof=1):.4f}  ({len(vals)} fits)")
            frows.append({"model": label, "perfit_mean": round(np.mean(vals), 4),
                          "perfit_sd": round(np.std(vals, ddof=1), 4),
                          "n_fits": len(vals)})
    else:
        say(f"  [skip] cohort not found: {f_cohort}")

    # the CNN, if its per-fold predictions survive
    cands = sorted(glob.glob(os.path.join(V4, "**", "rep*_fold*.csv"),
                             recursive=True))
    cands = [f for f in cands if "m2_motion_folds" not in f
             and "b2_loso" not in f]
    if cands:
        say(f"\n  found {len(cands)} CNN per-fold files, e.g. "
            f"{os.path.relpath(cands[0], V4)}")
        vals = []
        for f in cands:
            t = pd.read_csv(f)
            pcol = [x for x in ("p", "prob") if x in t.columns][0]
            idc = [x for x in ("subject", "scan_id") if x in t.columns][0]
            sfold = t[idc].astype(str).str.extract(r"^([A-Za-z_]+?)_\d+$")[0].values
            a_, den_ = strat_auroc(t["y"].values.astype(int),
                                   t[pcol].values, sfold)
            if den_ and not np.isnan(a_):
                vals.append(a_)
        if vals:
            say(f"  {'Lightweight CNN (ours)':<36s} per-fit "
                f"{np.mean(vals):.4f} +/- {np.std(vals, ddof=1):.4f}  "
                f"({len(vals)} fits)")
            frows.append({"model": "Lightweight CNN (ours)",
                          "perfit_mean": round(np.mean(vals), 4),
                          "perfit_sd": round(np.std(vals, ddof=1), 4),
                          "n_fits": len(vals)})
    else:
        say("\n  [note] no CNN per-fold prediction files found under "
            f"{V4}")
        say("  The CNN's per-fit within-site AUROC cannot be computed, so its")
        say("  pooled value stands with the artifact as a stated caveat.")

    if frows:
        pd.DataFrame(frows).to_csv(
            os.path.join(RESULTS, "G3_perfit_stratified.csv"), index=False)
    say()
    say("Compare each per-fit figure with its pooled counterpart from G2. The")
    say("site-only row is the reference: pooled sent it to ~0.06 against a")
    say("true 0.5, so a large pooled-to-per-fit gap signals the artifact. If")
    say("the metric-based models agree closely between the two, the pooled")
    say("comparison in part 3 stands as reported. If they rise substantially")
    say("per fit, quote the per-fit figures instead and say why.")

say()
say("=" * 78)
say("WHAT TO DO WITH THIS")
say("=" * 78)
say("- Table 2 gains a within-site column, pooled retained beside it.")
say("- The manifest and the per-site matrix go to the supplementary; they are")
say("  what makes the stratification checkable rather than asserted.")
say("- Quote the paired deltas from part 3, not the two overlapping intervals.")
say("- State the concentration: two sites supply most of the pairs.")
say("- If part 4 disagrees with G2, the per-fit figures are the honest ones.")

say()
for f in ("G3_stratum_manifest.csv", "G3_per_site_per_model.csv",
          "G3_paired_stratified.csv"):
    say(f"wrote {os.path.join(RESULTS, f)}")
with open(os.path.join(RESULTS, "G3_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
print(f"wrote {os.path.join(RESULTS, 'G3_summary.txt')}")
