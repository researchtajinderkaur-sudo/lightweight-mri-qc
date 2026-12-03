"""
B3_prevalence_recalibration.py  -  RUN LOCALLY.  CPU, ~1-2 minutes. No GPU.

Tests contribution (4) - "ten labelled subjects suffice to recover the
operating point" - at prevalences other than MR-ART's.

WHY THIS NEEDS CHECKING
-----------------------
MR-ART is 60.6% positive. Real quality control is not: ABIDE is 6.1%, and most
research cohorts fail a small minority of scans. Two things in the submitted
analysis depend on that 60.6%:

1. F1 ignores true negatives. At 60.6% prevalence, "call every scan a failure"
   scores F1 = 0.754, which is why the paper uses it as a reference point. At
   6% prevalence the same trivial rule scores 0.113. A threshold tuned to
   maximise F1 at high prevalence is tuned on a metric that barely penalises
   false positives.
2. A calibration sample drawn at 6% prevalence usually contains no positives at
   all. Ten subjects at 6% yields zero positives about half the time. You
   cannot estimate a threshold from a sample with one class.

So the claim may hold only at MR-ART's prevalence. If so, that is a real
limitation of contribution (4) and far better reported by you than found by a
reviewer in round two.

METHOD, AND WHY THIS ONE
------------------------
The obvious approach - throw away positives until prevalence drops - also
shrinks the sample, so you cannot tell whether a result came from the
prevalence or from the smaller n. This script avoids that.

Sensitivity and specificity do not depend on prevalence. So they are measured
once, from all 327 scans at full precision, and the prevalence-dependent
metrics are then recomputed analytically for any target prevalence pi:

    precision = pi*sens / (pi*sens + (1-pi)*(1-spec))
    F1        = 2*precision*sens / (precision + sens)
    MCC       from the same four implied cell proportions

No data is discarded, so differences across prevalence are caused by
prevalence alone.

Two analyses:

  PART A - the oracle. At each prevalence, which threshold is optimal and what
           does it achieve? Compares the inherited 0.5, the prevalence-optimal
           threshold, and the trivial call-everything-positive rule. Analytic,
           so it is exact rather than simulated.

  PART B - feasibility. If you could label only N subjects, drawn at the
           DEPLOYMENT prevalence, how often is a threshold estimable at all,
           and how good is it? Calibration subjects are sampled to the target
           prevalence, the threshold is fitted on them, and it is then scored
           on held-out subjects using Part A's analytic adjustment. This
           separates threshold-estimation noise from evaluation-set size.

MCC is reported alongside F1 throughout because MCC uses all four cells of the
confusion matrix and so is comparable across prevalences. F1 is not. Where the
two disagree, MCC is the one to trust, and the disagreement is itself the
finding.

SELFTEST
--------
SELFTEST = True checks the analytic adjustment against directly computed
metrics on a synthetic set whose prevalence is known, and verifies the
call-everything-positive identity F1 = 2*pi/(1+pi). Run it once.

INPUT
    results/predictions/mrart_zeroshot_scan_probs.csv  (scan_id, subject_id, y, p)

OUTPUTS
    results/B3_prevalence_oracle.csv
    results/B3_label_budget_by_prevalence.csv
    results/B3_summary.txt
"""

import os, sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- CONFIG
# Runs on the laptop or in Colab; the location is detected, not configured.
IN_COLAB = os.path.isdir("/content")
if IN_COLAB:
    V4 = "/content/drive/MyDrive/lightweight_V4"
else:
    V4 = os.path.join(r"G:\PhD Dataset", "lightweight_V4")
ROOT    = os.path.dirname(V4)
RESULTS = os.path.join(V4, "results")
PREDS   = os.path.join(RESULTS, "predictions")

PREVALENCES = [0.06, 0.10, 0.20, 0.40, 0.606]   # 0.06 = ABIDE, 0.606 = MR-ART
BUDGETS     = [5, 10, 20, 40, 60]               # labelled SUBJECTS
N_DRAWS     = 500
OBJECTIVE   = "both"        # "f1", "mcc" or "both" - what calibration maximises
SEED        = 0
SELFTEST    = False
# ------------------------------------------------------------------------

V4 = os.environ.get("LW_V4", V4)
if os.environ.get("LW_V4"):
    RESULTS = os.path.join(V4, "results")
    PREDS   = os.path.join(RESULTS, "predictions")

rng = np.random.default_rng(SEED)
out = []


def say(s=""):
    print(s)
    out.append(str(s))


# ------------------------------------------------- prevalence-adjusted metrics

def adjust(sens, spec, pi):
    """Metrics at prevalence pi, from prevalence-free sens and spec.

    Works on the implied cell proportions of a population with prevalence pi,
    so nothing depends on the composition of the sample sens/spec came from."""
    tp = pi * sens
    fn = pi * (1.0 - sens)
    fp = (1.0 - pi) * (1.0 - spec)
    tn = (1.0 - pi) * spec
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = sens
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / den) if den > 0 else 0.0
    bal = 0.5 * (sens + spec)
    return {"precision": prec, "recall": rec, "F1": f1, "MCC": mcc,
            "BalAcc": bal, "specificity": spec}


def sens_spec_curve(y, p):
    """sens and spec at every distinct threshold, vectorised."""
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    P, N = ys.sum(), len(ys) - ys.sum()
    keep = np.r_[np.diff(ps) != 0, True]        # last index of each tie group
    thr = ps[keep]
    sens = tp[keep] / P if P else np.zeros(keep.sum())
    spec = 1.0 - (fp[keep] / N if N else np.zeros(keep.sum()))
    return thr, sens, spec


def best_threshold(y, p, pi, metric):
    """Threshold maximising `metric` at prevalence pi. Returns (thr, value).
    Needs both classes present; returns (nan, nan) otherwise."""
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    thr, sens, spec = sens_spec_curve(y, p)
    vals = np.array([adjust(se, sp, pi)[metric] for se, sp in zip(sens, spec)])
    k = int(np.nanargmax(vals))
    return float(thr[k]), float(vals[k])


def score_at(y, p, t, pi, metric):
    """Score an externally chosen threshold t, adjusted to prevalence pi."""
    if len(np.unique(y)) < 2 or not np.isfinite(t):
        return np.nan
    pred = (p >= t).astype(int)
    pos, neg = y == 1, y == 0
    sens = pred[pos].mean() if pos.any() else np.nan
    spec = (1 - pred[neg]).mean() if neg.any() else np.nan
    if not (np.isfinite(sens) and np.isfinite(spec)):
        return np.nan
    return adjust(sens, spec, pi)[metric]


# ---------------------------------------------------------------- selftest

if SELFTEST:
    print("SELFTEST - synthetic data, nothing written\n")
    n = 4000
    yy = (rng.random(n) < 0.30).astype(int)
    pp = np.clip(np.where(yy == 1, 0.70, 0.30) + rng.normal(0, 0.15, n), 0, 1)
    t = 0.5
    pred = (pp >= t).astype(int)
    sens = pred[yy == 1].mean()
    spec = (1 - pred[yy == 0]).mean()
    pi_emp = yy.mean()

    # analytic adjustment at the sample's own prevalence must match direct
    adj = adjust(sens, spec, pi_emp)
    tp = ((pred == 1) & (yy == 1)).sum(); fp = ((pred == 1) & (yy == 0)).sum()
    fn = ((pred == 0) & (yy == 1)).sum(); tn = ((pred == 0) & (yy == 0)).sum()
    f1_direct = 2 * tp / (2 * tp + fp + fn)
    mcc_direct = ((tp * tn - fp * fn) /
                  np.sqrt(float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))))

    checks = [
        ("analytic F1 matches direct F1",  abs(adj["F1"] - f1_direct) < 1e-9),
        ("analytic MCC matches direct MCC", abs(adj["MCC"] - mcc_direct) < 1e-9),
        ("call-all-positive F1 = 2pi/(1+pi)",
         all(abs(adjust(1.0, 0.0, pi)["F1"] - 2*pi/(1+pi)) < 1e-12
             for pi in (0.06, 0.2, 0.606))),
        ("call-all-positive MCC = 0",
         abs(adjust(1.0, 0.0, 0.2)["MCC"]) < 1e-12),
        ("perfect classifier gives MCC 1 at any prevalence",
         all(abs(adjust(1.0, 1.0, pi)["MCC"] - 1.0) < 1e-9
             for pi in (0.06, 0.606))),
        ("sens/spec curve endpoints are sane",
         (lambda r: r[1][-1] > 0.99 and r[2][0] > 0.99)(sens_spec_curve(yy, pp))),
        ("F1 at fixed sens/spec falls as prevalence falls",
         adjust(0.8, 0.9, 0.06)["F1"] < adjust(0.8, 0.9, 0.606)["F1"]),
        ("MCC at fixed sens/spec is stable across prevalence",
         abs(adjust(0.8, 0.9, 0.06)["MCC"] -
             adjust(0.8, 0.9, 0.606)["MCC"]) < 0.25),
    ]
    for label, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    print("\nThe last two checks are the substance of this script: F1 is")
    print("prevalence-dependent, MCC much less so. Set SELFTEST = False.")
    sys.exit(0)

os.makedirs(RESULTS, exist_ok=True)

# ---------------------------------------------------------------- load

f = os.path.join(PREDS, "mrart_zeroshot_scan_probs.csv")
if not os.path.exists(f):
    sys.exit(f"not found:\n  {f}\n"
             f"It is on Google Drive under results/predictions/. Copy it here.")

m = pd.read_csv(f)
ycol = "y" if "y" in m.columns else "y_true"
gcol = "subject_id" if "subject_id" in m.columns else None
if gcol is None:
    sys.exit("this file has no subject_id column; subject-level draws are "
             "required because 100 of 144 MR-ART subjects contribute both "
             "classes. Regenerate it with subject_id included.")

y = m[ycol].values.astype(int)
p = m["p"].values.astype(float)
g = m[gcol].astype(str).values
subs = np.unique(g)

say("=" * 78)
say("B3: does the recalibration claim survive at realistic prevalence?")
say("=" * 78)
say(f"input      : {os.path.basename(f)}")
say(f"scans      : {len(m)}   positives: {int(y.sum())}   "
    f"prevalence: {y.mean():.4f}")
say(f"subjects   : {len(subs)}")
say(f"draws      : {N_DRAWS} per budget per prevalence, seed {SEED}")
say()
say("Sensitivity and specificity are measured once from all scans; the")
say("prevalence-dependent metrics are recomputed analytically. No scan is")
say("discarded, so differences across prevalence come from prevalence alone.")

# ---------------------------------------------------------------- PART A

say()
say("=" * 78)
say("PART A - oracle thresholds by prevalence")
say("=" * 78)

rowsA = []
for pi in PREVALENCES:
    trivial_f1 = 2 * pi / (1 + pi)        # call every scan positive
    for metric in ("F1", "MCC"):
        t_opt, v_opt = best_threshold(y, p, pi, metric)
        v_inherited = score_at(y, p, 0.5, pi, metric)
        rowsA.append({
            "prevalence": pi, "metric": metric,
            "optimal_threshold": round(t_opt, 4),
            "value_at_optimal": round(v_opt, 4),
            "value_at_0.5": round(v_inherited, 4),
            "gain_from_recalibration": round(v_opt - v_inherited, 4),
            "call_all_positive": round(trivial_f1 if metric == "F1" else 0.0, 4),
            "beats_trivial_at_0.5": bool(
                v_inherited > (trivial_f1 if metric == "F1" else 0.0)),
        })
A = pd.DataFrame(rowsA)
A.to_csv(os.path.join(RESULTS, "B3_prevalence_oracle.csv"), index=False)
say(A.to_string(index=False))

say()
say("How to read Part A:")
say("  optimal_threshold - if it moves with prevalence, then the single")
say("    threshold reported in the paper is specific to MR-ART's 60.6% and")
say("    Section 3.3 should say so.")
say("  call_all_positive - the trivial F1 baseline. It is 0.754 at 60.6% but")
say("    collapses as prevalence falls, so 'F1 below the trivial rule' is a")
say("    statement about MR-ART's composition, not about the model.")
say("  MCC gain vs F1 gain - if recalibration gains a lot of F1 but little")
say("    MCC, the gain is mostly in a metric that ignores true negatives.")

# ---------------------------------------------------------------- PART B

say()
say("=" * 78)
say("PART B - label budget at deployment prevalence")
say("=" * 78)
say("N subjects are drawn AT RANDOM - you cannot choose the class of what you")
say("label - and all their scans are labelled. The prevalence-pi optimal")
say("threshold is estimated from them, then scored on held-out subjects,")
say("adjusted to the same prevalence pi.")
say()
say("Earlier versions of this script drew subjects stratified by class to hit")
say("the target prevalence in the labelled sample. That was wrong twice over:")
say("a real labelling effort cannot pick classes, and because 100 of the 144")
say("MR-ART subjects contribute scans of BOTH classes, a subject draw brings")
say("positives along regardless. Random subject draws are the honest")
say("simulation, and the realised calibration prevalence is reported below")
say("rather than assumed.")
say()

all_subs = np.unique(g)
metrics = (["F1", "MCC"] if OBJECTIVE == "both"
           else ["F1"] if OBJECTIVE == "f1" else ["MCC"])

rowsB = []
for pi in PREVALENCES:
    for N in BUDGETS:
        for metric in metrics:
            vals, thrs, n_est = [], [], 0
            inherited, cal_prev = [], []
            for _ in range(N_DRAWS):
                if N > len(all_subs):
                    continue
                cal = set(rng.choice(all_subs, size=N, replace=False).tolist())
                in_cal = np.isin(g, list(cal))
                cal_prev.append(float(y[in_cal].mean()) if in_cal.any() else np.nan)
                held = ~in_cal
                if held.sum() < 30 or len(np.unique(y[held])) < 2:
                    continue
                t, _ = best_threshold(y[in_cal], p[in_cal], pi, metric)
                if not np.isfinite(t):
                    continue            # calibration sample had one class only
                n_est += 1
                vals.append(score_at(y[held], p[held], t, pi, metric))
                thrs.append(t)
                inherited.append(score_at(y[held], p[held], 0.5, pi, metric))
            attempted = N_DRAWS
            v = np.array([x for x in vals if np.isfinite(x)])
            inh = np.array([x for x in inherited if np.isfinite(x)])
            cp = np.array([x for x in cal_prev if np.isfinite(x)])
            rowsB.append({
                "prevalence": pi, "budget_subjects": N, "metric": metric,
                "realised_cal_prevalence": round(float(cp.mean()), 3)
                                           if len(cp) else np.nan,
                "pct_draws_threshold_estimable": round(100 * n_est / attempted, 1),
                "median_threshold": round(float(np.median(thrs)), 4) if thrs else np.nan,
                "recal_mean": round(float(v.mean()), 4) if len(v) else np.nan,
                "recal_sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else np.nan,
                "recal_p10": round(float(np.percentile(v, 10)), 4) if len(v) else np.nan,
                "inherited_0.5_mean": round(float(inh.mean()), 4) if len(inh) else np.nan,
                "gain_over_inherited": round(float(v.mean() - inh.mean()), 4)
                                        if len(v) and len(inh) else np.nan,
            })

B = pd.DataFrame(rowsB)
B.to_csv(os.path.join(RESULTS, "B3_label_budget_by_prevalence.csv"), index=False)

for metric in metrics:
    say(f"--- objective: maximise {metric} " + "-" * 50)
    sub = B[B.metric == metric].drop(columns=["metric"])
    say(sub.to_string(index=False))
    say()

say("How to read Part B:")
say("  realised_cal_prevalence - the labelled sample's OWN positive rate. It")
say("    sits near MR-ART's 0.606 whatever the target, because the labelled")
say("    scans come from this dataset. So this is a test of how well the")
say("    pi-optimal threshold can be ESTIMATED from N labelled subjects, not")
say("    a simulation of labelling at a site whose true prevalence is pi.")
say("    State that limitation when reporting it; a reviewer will ask.")
say("  pct_draws_threshold_estimable - draws where the labelled sample held")
say("    both classes, so a threshold could be fitted at all.")
say("  gain_over_inherited - if negative, recalibrating from a small sample is")
say("    WORSE than keeping 0.5. Small-sample threshold estimates are noisy,")
say("    and a noisy threshold can be worse than a wrong-but-stable one.")
say("  recal_p10 - the bad-draw case. A good mean with a poor 10th percentile")
say("    means the procedure is unreliable, which matters more than the mean")
say("    for something a user would actually deploy.")

say()
say("=" * 78)
say("WHAT TO DO WITH THIS")
say("=" * 78)
say("If the claim holds only near 60.6% prevalence, revise contribution (4)")
say("to state its prevalence range and report this table. A bounded claim you")
say("report yourself is stronger than an unbounded one a reviewer tests.")
say()
say("The rest of the paper does not depend on it. AUROC 0.897 zero-shot, the")
say("site-only baseline, and the accuracy-efficiency comparison all stand")
say("regardless of what this table says.")
say()
say("Also note for Section 3.3: 'F1 below the classify-everything baseline'")
say("is only striking because MR-ART is 60.6% positive. State the prevalence")
say("whenever that comparison appears, or it reads as a stronger claim about")
say("the model than it is.")

say()
say(f"wrote {os.path.join(RESULTS, 'B3_prevalence_oracle.csv')}")
say(f"wrote {os.path.join(RESULTS, 'B3_label_budget_by_prevalence.csv')}")
with open(os.path.join(RESULTS, "B3_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
print(f"wrote {os.path.join(RESULTS, 'B3_summary.txt')}")
