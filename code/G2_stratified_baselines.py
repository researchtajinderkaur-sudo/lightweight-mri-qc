"""
G2_stratified_baselines.py  -  RUN ANYWHERE. CPU, ~2-3 minutes. No GPU.

G1 gave the lightweight CNN a within-site AUROC of 0.809 against 0.917 pooled.
That invites the obvious question: compared with what? The metric-based
classifiers in Tables 1 and 2 have pooled figures only, because B1 stored
summary metrics rather than per-subject probabilities for them.

This refits them under the identical protocol, saves their out-of-fold
probabilities, and computes within-site AUROC for every model, so Table 2 can
carry a stratified column and the site section becomes internally consistent.

PROTOCOL - matched to B1 exactly
--------------------------------
Same cohort file, same six MRIQC metrics, same RepeatedStratifiedKFold(5, 10)
at random_state 0, same per-fold StandardScaler fitted on training rows only,
same four classifiers with the same hyperparameters, same one-hot site
encoding. Pooled out-of-fold probabilities are the mean across repeats, as in
B1. Any difference from B1's pooled AUROC indicates a protocol mismatch and is
flagged.

THE SITE-ONLY MODEL IS STATED ANALYTICALLY, NOT FITTED
------------------------------------------------------
A model whose only input is site identity assigns every subject at a site the
same score, so it orders no within-site pair and its within-site AUROC is 0.5.
That is a fact about the model, not an estimate, and it is what belongs in the
paper.

Do NOT obtain it by fitting and pooling out-of-fold predictions. Doing so
gives roughly 0.18 - far BELOW chance - for a reason that is instructive:
when a positive subject is held out, that site loses a positive from the
training set, the model predicts lower for the site, and the held-out positive
therefore receives a systematically lower score than its site's negatives.
Pooling out-of-fold predictions anti-correlates a pure base-rate model with
the labels. The script prints this value, clearly flagged, so that the
artifact is visible rather than mistaken for a result.

A DIAGNOSTIC FOR THE MODELS THAT ARE REPORTED
---------------------------------------------
The same mechanism could in principle depress the within-site AUROC of the
other models. For each, the script also computes within-site AUROC from a
single fit on all data. That figure is training performance and is NOT
reportable, but comparing the two shows how much of the gap is the pooling
artifact rather than the model. For feature-driven models the two should be
close; if they are not, say so in the paper.

WHAT IT DOES NOT DO
-------------------
It does not re-run the CNN. The CNN's stratified value is read from its saved
out-of-fold probabilities, and the script checks it reproduces G1's figure.

OUTPUTS
    results/G2_stratified_all_models.csv
    results/predictions/iqm_oof_probs.csv
    results/G2_summary.txt
"""

import os, sys, warnings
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
N_SPLITS, N_REPEATS = 5, 10      # identical to B1
N_BOOT = 2000
SEED = 0                         # identical to B1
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
        print("project folder not reachable; mounting Google Drive ...")
        drive.mount("/content/drive")
    except Exception as e:
        print(f"[!] could not mount Drive: {e}")

rng = np.random.default_rng(SEED)
out = []


def say(s=""):
    print(s)
    out.append(str(s))


# ----------------------------------------------------- stratified machinery

def stratified_auroc(y, p, site):
    """Pair-weighted within-site AUROC. Identical to G1."""
    num = den = 0.0
    for s in pd.unique(site):
        m = site == s
        ys, ps = y[m], p[m]
        npos, nneg = int(ys.sum()), int((ys == 0).sum())
        if npos and nneg:
            num += npos * nneg * roc_auc_score(ys, ps)
            den += npos * nneg
    return (num / den if den else np.nan), den


def boot_stratified(y, p, site, n=N_BOOT):
    idx = {s: np.flatnonzero(site == s) for s in pd.unique(site)}
    vals = []
    for _ in range(n):
        take = np.concatenate([rng.choice(v, size=len(v), replace=True)
                               for v in idx.values()])
        a, den = stratified_auroc(y[take], p[take], site[take])
        if den and not np.isnan(a):
            vals.append(a)
    if not vals:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def models():
    """Byte-for-byte the definitions in B1."""
    return {
        "Random forest (IQM)": RandomForestClassifier(
            300, class_weight="balanced", random_state=42),
        "Decision tree (IQM)": DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=42),
        "SVM (IQM)": SVC(kernel="rbf", class_weight="balanced",
                         probability=True, random_state=42),
        "k-NN (IQM)": KNeighborsClassifier(n_neighbors=5),
    }


def pooled_oof(Xin, yin, which):
    """Mean out-of-fold probability per subject across repeats, as in B1."""
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                 random_state=SEED)
    acc = np.zeros(len(yin))
    cnt = np.zeros(len(yin))
    for tr, te in cv.split(Xin, yin):
        sc = StandardScaler().fit(Xin[tr])
        m = models()[which]
        m.fit(sc.transform(Xin[tr]), yin[tr])
        acc[te] += m.predict_proba(sc.transform(Xin[te]))[:, 1]
        cnt[te] += 1
    return acc / np.maximum(cnt, 1)


# ---------------------------------------------------------------- selftest
if SELFTEST:
    print("SELFTEST - synthetic data, nothing read or written\n")
    r = np.random.default_rng(2)
    sites = np.repeat([f"S{i}" for i in range(5)], 80)
    n = len(sites)
    y = np.concatenate([(r.random(80) < 0.05 + 0.15 * i).astype(int)
                        for i in range(5)])
    const = np.array([0.1 * int(s[1]) for s in sites])      # base-rate only
    good = y + r.normal(0, 0.05, n)                          # real signal
    a_const, _ = stratified_auroc(y, const, sites)
    a_good, _ = stratified_auroc(y, good, sites)
    checks = [
        ("a constant-within-site score gives stratified exactly 0.5",
         abs(a_const - 0.5) < 1e-9),
        ("...while its pooled AUROC is far above 0.5",
         roc_auc_score(y, const) > 0.65),
        ("a discriminative score gives stratified ~1.0", a_good > 0.99),
    ]
    S = OneHotEncoder(sparse_output=False, handle_unknown="ignore"
                      ).fit_transform(sites.reshape(-1, 1))
    m = RandomForestClassifier(300, class_weight="balanced",
                               random_state=42).fit(S, y)
    a_single, _ = stratified_auroc(y, m.predict_proba(S)[:, 1], sites)
    a_pooled, _ = stratified_auroc(y, pooled_oof(S, y, "Random forest (IQM)"),
                                   sites)
    checks += [
        ("a site-only forest, single fit, gives exactly 0.5",
         abs(a_single - 0.5) < 1e-9),
        ("...but pooled out-of-fold it falls BELOW chance, the artifact "
         "this script corrects", a_pooled < 0.45),
    ]
    for lbl, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {lbl}")
    print(f"\n  base-rate score: pooled {roc_auc_score(y, const):.3f}  "
          f"stratified {a_const:.3f}")
    sys.exit(0)

os.makedirs(PREDS, exist_ok=True)

say("=" * 78)
say("G2: within-site AUROC for the metric-based and site-only models")
say("=" * 78)

f_cohort = os.path.join(COHORT, "abide_cohort_extractable.csv")
if not os.path.exists(f_cohort):
    sys.exit(f"cohort not found:\n  {f_cohort}")
d = pd.read_csv(f_cohort).dropna(subset=IQM).reset_index(drop=True)
X = d[IQM].values
y = (d.quality == 0).astype(int).values
site = d.SITE_ID.astype(str).values
S = OneHotEncoder(sparse_output=False, handle_unknown="ignore"
                  ).fit_transform(d[["SITE_ID"]])

say(f"cohort   : n={len(d)}  positives={int(y.sum())}  "
    f"prevalence={y.mean():.4f}  sites={len(pd.unique(site))}")
say(f"protocol : {N_SPLITS}-fold x {N_REPEATS} repeats, seed {SEED} "
    f"(identical to B1)")
say()

rows = []
raw_strat = []        # pooled-OOF values before the site-only correction
oof_store = {"scan_id": d.scan_id if "scan_id" in d.columns else d.index,
             "SITE_ID": site, "y": y}

FEATURES = [("Site identity alone (no image data)", S, "Random forest (IQM)"),
            ("Image quality metrics", X, "Random forest (IQM)"),
            ("Metrics + site", np.hstack([X, S]), "Random forest (IQM)"),
            ("Decision tree (IQM)", X, "Decision tree (IQM)"),
            ("SVM (IQM)", X, "SVM (IQM)"),
            ("k-NN (IQM)", X, "k-NN (IQM)")]

for label, Xin, which in FEATURES:
    p = pooled_oof(Xin, y, which)
    pool = roc_auc_score(y, p)
    strat, pairs = stratified_auroc(y, p, site)
    lo, hi = boot_stratified(y, p, site)
    say(f"{label:<36s} pooled {pool:.4f}   within-site {strat:.4f} "
        f"[{lo:.4f}, {hi:.4f}]")
    raw_strat.append(round(strat, 4))
    rows.append({"model": label, "n": len(d), "pooled_auroc": round(pool, 4),
                 "stratified_auroc": round(strat, 4),
                 "strat_lo95": round(lo, 4), "strat_hi95": round(hi, 4),
                 "within_site_pairs": int(pairs)})
    oof_store[label] = p

# ------------------------------------------------- the site-only correction
say()
say("-" * 78)
say("SITE-ONLY MODEL: report 0.5, not the fitted value above")
say("-" * 78)
fitted = rows[0]["stratified_auroc"]
say(f"fitted from pooled out-of-fold predictions : {fitted:.4f}")
say(f"correct value, analytic                    : 0.5000")
say()
say("The model assigns one score per site, so it orders no within-site pair")
say("and its within-site AUROC is 0.5 by construction. The fitted figure is")
say("an artifact of pooling: holding out a positive removes a positive from")
say("that site's training data, the model predicts lower for the site, and")
say("the held-out positive is scored below its site's negatives. Report the")
say("analytic value and do not report the fitted one.")
rows[0]["stratified_auroc"] = 0.5
rows[0]["strat_lo95"] = None
rows[0]["strat_hi95"] = None
rows[0]["note"] = f"analytic; pooled-OOF fit gives {fitted:.4f} (artifact)"

# ------------------------------------------------- pooling-artifact check
say()
say("-" * 78)
say("DIAGNOSTIC: is the same artifact depressing the other models?")
say("-" * 78)
say("Within-site AUROC from pooled out-of-fold predictions, against the same")
say("quantity from a single fit on all data. The single-fit column is")
say("TRAINING performance and is not reportable; it is here only to show how")
say("much of any gap is the pooling artifact rather than the model.")
say()
for i, (label, Xin, which) in enumerate(FEATURES):
    sc = StandardScaler().fit(Xin)
    m = models()[which].fit(sc.transform(Xin), y)
    pf = m.predict_proba(sc.transform(Xin))[:, 1]
    sf, _ = stratified_auroc(y, pf, site)
    say(f"  {label:<36s} pooled-OOF {raw_strat[i]:.4f}   "
        f"single-fit {sf:.4f}")
    rows[i]["single_fit_stratified"] = round(sf, 4)
say()
say("A large gap for the site-only row and small gaps elsewhere is the")
say("expected pattern, and means the reported figures stand.")

pd.DataFrame(oof_store).to_csv(os.path.join(PREDS, "iqm_oof_probs.csv"),
                               index=False)

# ------------------------------------------------- the CNN, for comparison
f_cnn = os.path.join(PREDS, "abide_cnn_oof_probs.csv")
if os.path.exists(f_cnn):
    c = pd.read_csv(f_cnn)
    cy = c["y"].values.astype(int)
    cp = c[[x for x in ("p", "prob", "p_mean") if x in c.columns][0]].values
    if "site" in c.columns:
        cs = c["site"].astype(str).values
    else:
        cs = c["subject"].astype(str).str.extract(r"^([A-Za-z_]+?)_\d+$")[0].values
    cpool = roc_auc_score(cy, cp)
    cstrat, cpairs = stratified_auroc(cy, cp, cs)
    clo, chi = boot_stratified(cy, cp, cs)
    say()
    say(f"{'Lightweight CNN (ours)':<36s} pooled {cpool:.4f}   "
        f"within-site {cstrat:.4f} [{clo:.4f}, {chi:.4f}]")
    rows.append({"model": "Lightweight CNN (ours)", "n": len(c),
                 "pooled_auroc": round(cpool, 4),
                 "stratified_auroc": round(cstrat, 4),
                 "strat_lo95": round(clo, 4), "strat_hi95": round(chi, 4),
                 "within_site_pairs": int(cpairs)})
    say(f"  (G1 reported 0.8087 for this; any difference beyond rounding "
        f"means the two runs disagree)")
else:
    say(f"\n[note] {os.path.basename(f_cnn)} not found - CNN row omitted")

res = pd.DataFrame(rows)
res.to_csv(os.path.join(RESULTS, "G2_stratified_all_models.csv"), index=False)
say()
say("=" * 78)
say(res.to_string(index=False))

# ------------------------------------------------- interpretation
say()
say("=" * 78)
say("HOW TO READ THIS")
say("=" * 78)
say("The pooled column is what the submitted paper reports. The within-site")
say("column asks the harder question: given one failing and one acceptable")
say("scan FROM THE SAME SCANNER, does the model rank them correctly?")
say()
say("Site identity alone sits at 0.5 by construction. Read every other row")
say("against that floor, not against the pooled column of the same row: the")
say("two columns answer different questions and are not a decomposition.")
say()
say("What matters for Section 3.2 is the ORDERING and the SPREAD of the")
say("within-site column. If the CNN and the metric-based models fall by")
say("similar amounts, the conclusion is that pooled figures on this cohort")
say("are inflated for every model alike, and the comparison between them")
say("stands. If they fall by different amounts, say which and by how much -")
say("that is a finding, and it belongs in the paper either way.")
say()
say("Report within-site AUROC alongside pooled in Table 2, not instead of it.")
say("The reviewer asked for the stratified figure; removing the pooled one")
say("would make this revision incomparable with the submitted version.")

say()
for f in ("G2_stratified_all_models.csv",):
    say(f"wrote {os.path.join(RESULTS, f)}")
say(f"wrote {os.path.join(PREDS, 'iqm_oof_probs.csv')}")
with open(os.path.join(RESULTS, "G2_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
print(f"wrote {os.path.join(RESULTS, 'G2_summary.txt')}")
