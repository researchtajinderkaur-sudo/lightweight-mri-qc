"""
B2_leave_one_site_out_cnn.py  -  RUN IN COLAB (GPU).  ~25-40 min on Pro+.

Reviewer's direct request: does the lightweight CNN generalise to a scanner it
never trained on? Section 2.6 reports leave-one-site-out for the IQM baselines
only; the CNN has no equivalent.

Architecture, normalisation, class weighting, early stopping and slice
aggregation are copied from 02_train_cnn.py so the numbers are comparable to
Table 1. Only the partitioning changes: whole sites are held out instead of
stratified subject folds.

COST
----
Table 4 reports 30 s per fold for this network. 17 sites x 3 repeats is about
25 minutes of training, so there is no reason to subset the sites or skip
repeats. Use Colab Pro+ background execution and it survives a closed browser.

WHY ALL 17 SITES, NOT JUST THE 8 WITH POSITIVES
------------------------------------------------
AUROC needs both classes, so only sites containing positives yield one. But a
site with no positives still yields SPECIFICITY - the false-positive rate on
scans from a scanner never seen in training - which is exactly what matters
when deploying to a new site whose scans are mostly fine. Those folds are
cheap, so they are run and reported separately.

WHY THREE REPEATS
-----------------
From L1, TRINITY holds 1 positive and YALE 2. A single fit at such a site is
noise. Three repeats with different seeds (affecting initialisation and the
inner validation split) give a spread, so the per-site numbers can be read
with their uncertainty rather than as point estimates.

WHAT TO EXPECT, AND HOW TO REPORT IT
------------------------------------
Mean AUROC will probably fall relative to pooled CV, as it did for the IQM
baselines (0.885 -> 0.786). That is the finding, not a failure: it quantifies
how much pooled performance depended on having seen every scanner. Report it
plainly.

Three things from L1 that must be reported alongside, or the table misleads:
  * STANFORD is 12 positives in 13 subjects. Holding it out removes a quarter
    of all positives from training AND tests on a 92%-positive set. Expect an
    odd number and explain it.
  * TRINITY has 1 positive, YALE 2. Give per-site positive counts beside
    per-site AUROC and interpret only sites with at least three.
  * The large sites (NYU 165, LEUVEN 60, USM 57) contain no positives at all,
    so they appear only in the specificity table.

LABELS
------
LABEL_SOURCE = "folder" uses the GOOD/BAD folders, i.e. the published qc_any
labels. Point it at a cohort CSV from L1 instead (abide_cohort_motion_either.csv)
to run the same analysis under motion-attributed labels. Subjects absent from
that CSV are dropped, which is how L1's exclusions propagate.

SELFTEST
--------
SELFTEST = True writes synthetic PNGs to a temporary folder and runs the whole
loop over 3 fake sites with 2 epochs. It checks that no subject or site appears
on both sides of a split, that every subject has the expected slice count, that
checkpoints resume rather than recompute, and that probabilities are written
before any metric. About a minute, and it needs no real data. Run it once.

OUTPUTS
    results/b2_loso_folds/<site>_rep<k>.csv    per-fold probabilities, resumable
    results/B2_loso_per_site.csv               per-site metrics with counts
    results/B2_loso_summary.txt
"""

import os, re, glob, gc, sys, shutil, tempfile, zipfile
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- CONFIG
ROOT    = "/content/drive/MyDrive/lightweight_V4"
# Folder OR .zip - on Drive this is slices/ABIDE_v2.zip. A zip is extracted to
# WORKDIR once and reused.
SLICES  = os.path.join(ROOT, "slices", "ABIDE_v2")
# Local scratch, NOT on Drive: Colab reads ~16k small files from /content in
# seconds and from Drive in many minutes.
WORKDIR = "/content/_slices"
COHORT  = os.path.join(ROOT, "cohort")
RESULTS = os.path.join(ROOT, "results")
CKPT    = os.path.join(RESULTS, "b2_loso_folds")

LABEL_SOURCE = "folder"      # "folder", or a filename inside COHORT
N_REPEATS    = 3
IMG, BATCH, EPOCHS, PATIENCE = 128, 64, 40, 10
VAL_FRAC = 0.15
SEED     = 42
MIN_POS_TO_INTERPRET = 3     # advisory flag in the output table
SELFTEST = False
# ------------------------------------------------------------------------

ROOT = os.environ.get("LW_ROOT", ROOT)
if os.environ.get("LW_ROOT"):
    SLICES  = os.path.join(ROOT, "slices", "ABIDE_v2")
    COHORT  = os.path.join(ROOT, "cohort")
    RESULTS = os.path.join(ROOT, "results")
    CKPT    = os.path.join(RESULTS, "b2_loso_folds")

import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

RX = re.compile(r"^(?P<site>[A-Za-z]+)_(?P<sub>\d+)_slice(?P<k>\d+)$")
out_lines = []


def say(s=""):
    print(s)
    out_lines.append(str(s))


# ---------------------------------------------------------------- model

def build():
    """Identical to 02_train_cnn.py build(). 25,857 trainable parameters."""
    tf.keras.backend.clear_session()
    m = tf.keras.Sequential([
        tf.keras.layers.Input((IMG, IMG, 1)),
        tf.keras.layers.Conv2D(16, 3, padding="same"),
        tf.keras.layers.BatchNormalization(), tf.keras.layers.ReLU(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, padding="same"),
        tf.keras.layers.BatchNormalization(), tf.keras.layers.ReLU(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, padding="same"),
        tf.keras.layers.BatchNormalization(), tf.keras.layers.ReLU(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.6),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])
    return m


# ---------------------------------------------------------------- data

def _class_dir(root):
    """Find the directory that directly contains GOOD/ or BAD/. Zips vary in
    whether they wrap their contents in a top-level folder."""
    for dirpath, dirnames, _ in os.walk(root):
        names = {d.upper() for d in dirnames}
        if "GOOD" in names or "BAD" in names:
            return dirpath
    return None


def ensure_slices(spec, workdir=WORKDIR):
    """Accept a folder or a .zip; return a folder containing GOOD/ and BAD/.

    Extraction goes to local disk, never back to Drive, and a marker file
    makes a rerun after a disconnect cost seconds instead of re-extracting."""
    if os.path.isdir(spec):
        d = _class_dir(spec)
        if d:
            return d
    base = spec[:-4] if spec.lower().endswith(".zip") else spec
    zpath = base + ".zip"
    if not os.path.exists(zpath):
        raise FileNotFoundError(
            f"neither a slice folder nor a zip was found:\n"
            f"  folder: {base}\n  zip   : {zpath}\n"
            f"Set SLICES in CONFIG to whichever exists.")
    dest = os.path.join(workdir, os.path.splitext(os.path.basename(zpath))[0])
    marker = os.path.join(dest, ".extracted_ok")
    if os.path.exists(marker):
        print(f"[cached] {os.path.basename(zpath)} already extracted")
    else:
        os.makedirs(dest, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            print(f"extracting {os.path.basename(zpath)} "
                  f"({len(z.namelist()):,} entries) -> {dest} ...")
            z.extractall(dest)
        open(marker, "w").write("ok")
    d = _class_dir(dest)
    if d is None:
        raise FileNotFoundError(
            f"{os.path.basename(zpath)} extracted to {dest} but no GOOD/ or "
            f"BAD/ folder was found inside it.")
    return d


def load_meta(slices_dir, label_source, cohort_dir):
    rows = []
    for cls, lab in (("GOOD", 0), ("BAD", 1)):          # BAD = positive
        for p in sorted(glob.glob(os.path.join(slices_dir, cls, "*.png"))):
            m = RX.match(os.path.splitext(os.path.basename(p))[0])
            if not m:
                raise ValueError(f"unparsed filename: {p}")
            rows.append({"path": p, "y": lab, "site": m["site"],
                         "subject": f"{m['site']}_{m['sub']}"})
    meta = pd.DataFrame(rows)
    if meta.empty:
        sys.exit(f"no PNGs found under {slices_dir}/GOOD and /BAD")

    if label_source != "folder":
        f = os.path.join(cohort_dir, label_source)
        if not os.path.exists(f):
            sys.exit(f"label source not found: {f}")
        c = pd.read_csv(f)
        lab = dict(zip(c.scan_id.astype(str), (c.quality == 0).astype(int)))
        before = meta.subject.nunique()
        meta = meta[meta.subject.isin(lab)].copy()
        meta["y"] = meta.subject.map(lab)
        say(f"labels from {label_source}: {meta.subject.nunique()} subjects "
            f"kept of {before} ({before - meta.subject.nunique()} dropped)")

    counts = meta.groupby("subject").size()
    if counts.nunique() != 1:
        say(f"[warn] slice count varies per subject: "
            f"{counts.min()}-{counts.max()}. Aggregation still averages per "
            f"subject, but note it - a partial extraction shifts that "
            f"subject's score.")
    return meta


def load_pixels(meta):
    X = np.empty((len(meta), IMG, IMG, 1), np.float32)
    for i, p in enumerate(meta.path):
        X[i, :, :, 0] = np.asarray(Image.open(p).convert("L"), np.float32)
        if i % 2000 == 0:
            print(f"  loaded {i}/{len(meta)}", end="\r")
    print()
    return X


# ---------------------------------------------------------------- one fold

def run_fold(X, meta, subj, held_site, rep, ckpt_dir):
    """Train on every site but `held_site`; predict the held-out site.
    Writes probabilities to disk BEFORE any metric is computed."""
    tag = f"{held_site}_rep{rep:02d}"
    out = os.path.join(ckpt_dir, f"{tag}.csv")
    if os.path.exists(out):
        say(f"{tag}: done, skipping")
        return pd.read_csv(out)

    groups = meta.subject.values
    te_s = set(subj.loc[subj.site == held_site, "subject"])
    tr_s = set(subj.loc[subj.site != held_site, "subject"])
    assert not (tr_s & te_s), "subject leak between train and test"
    tr_sites = set(subj.loc[subj.subject.isin(tr_s), "site"])
    assert held_site not in tr_sites, "held-out site leaked into training"

    # inner validation split, subject-disjoint, stratified where possible
    ytr_sub = subj.set_index("subject").loc[sorted(tr_s), "y"].values
    strat = ytr_sub if len(np.unique(ytr_sub)) > 1 else None
    i_tr, i_va = train_test_split(sorted(tr_s), test_size=VAL_FRAC,
                                  random_state=SEED + rep, stratify=strat)
    i_tr, i_va = set(i_tr), set(i_va)

    m_tr = np.isin(groups, list(i_tr))
    m_va = np.isin(groups, list(i_va))
    m_te = np.isin(groups, list(te_s))
    y = meta.y.values

    # class weight from THIS training set: removing a site changes the balance
    n_pos = int(y[m_tr].sum())
    n_neg = int((1 - y[m_tr]).sum())
    if n_pos == 0:
        say(f"{tag}: SKIPPED - no positives left in training after removing "
            f"this site")
        return None
    w = {0: 1.0, 1: float(n_neg / n_pos)}

    mu, sd = X[m_tr].mean(), X[m_tr].std()      # training-fold statistics only
    norm = lambda a: (a - mu) / sd

    model = build()
    model.fit(norm(X[m_tr]), y[m_tr],
              validation_data=(norm(X[m_va]), y[m_va]),
              epochs=EPOCHS, batch_size=BATCH, class_weight=w, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                             "val_loss", patience=PATIENCE,
                             restore_best_weights=True),
                         tf.keras.callbacks.ReduceLROnPlateau(
                             "val_loss", factor=0.5, patience=5)])

    p = model.predict(norm(X[m_te]), batch_size=256, verbose=0).ravel()
    df = pd.DataFrame({"subject": groups[m_te], "y": y[m_te], "p": p})
    agg = df.groupby(["subject", "y"]).p.mean().reset_index()
    agg["site"], agg["rep"] = held_site, rep
    agg["train_pos"], agg["train_neg"] = n_pos, n_neg
    agg["mu"], agg["sd"] = mu, sd
    agg.to_csv(out, index=False)                # probabilities first

    msg = (f"{tag}: n={len(agg)} pos={int(agg.y.sum())} "
           f"train_pos={n_pos} cw={w[1]:.1f}")
    if agg.y.nunique() > 1:
        msg += f" AUROC={roc_auc_score(agg.y, agg.p):.3f}"
    else:
        msg += " AUROC=n/a (one class)"
    say(msg)
    del model
    gc.collect()
    return agg


# ---------------------------------------------------------------- selftest

def selftest():
    global IMG, EPOCHS, N_REPEATS
    print("SELFTEST - synthetic PNGs, nothing real is touched\n")
    IMG, EPOCHS, N_REPEATS = 32, 2, 2
    tmp = tempfile.mkdtemp(prefix="b2_selftest_")
    sl = os.path.join(tmp, "slices", "ABIDE_v2")
    ck = os.path.join(tmp, "results", "ck")
    for d in (os.path.join(sl, "GOOD"), os.path.join(sl, "BAD"), ck):
        os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(0)
    plan = [("AAA", 6, 2), ("BBB", 6, 2), ("CCC", 6, 0)]   # last has no positives
    sub_n = 50000
    for site, n_sub, n_pos in plan:
        for k in range(n_sub):
            sub_n += 1
            bad = k < n_pos
            cls = "BAD" if bad else "GOOD"
            for s in range(20):
                base = 200.0 if bad else 60.0
                a = np.clip(rng.normal(base, 12, (IMG, IMG)), 0, 255)
                Image.fromarray(a.astype(np.uint8)).save(
                    os.path.join(sl, cls, f"{site}_{sub_n}_slice{s:02d}.png"))

    meta = load_meta(sl, "folder", tmp)
    subj = meta.groupby("subject").agg(y=("y", "first"),
                                       site=("site", "first")).reset_index()
    X = load_pixels(meta)

    checks = []
    checks.append(("every subject has 20 slices",
                   meta.groupby("subject").size().eq(20).all()))
    checks.append(("3 sites parsed", subj.site.nunique() == 3))
    checks.append(("site CCC has no positives",
                   subj.loc[subj.site == "CCC", "y"].sum() == 0))

    a1 = run_fold(X, meta, subj, "AAA", 0, ck)
    leak = set(a1.subject) & set(subj.loc[subj.site != "AAA", "subject"])
    checks.append(("held-out fold contains only held-out site's subjects",
                   len(leak) == 0))
    checks.append(("probabilities written to disk",
                   os.path.exists(os.path.join(ck, "AAA_rep00.csv"))))
    checks.append(("one row per held-out subject",
                   len(a1) == (subj.site == "AAA").sum()))
    checks.append(("separable synthetic classes give AUROC 1.0",
                   a1.y.nunique() < 2 or roc_auc_score(a1.y, a1.p) > 0.99))

    mtime = os.path.getmtime(os.path.join(ck, "AAA_rep00.csv"))
    run_fold(X, meta, subj, "AAA", 0, ck)
    checks.append(("rerun resumes from checkpoint instead of retraining",
                   os.path.getmtime(os.path.join(ck, "AAA_rep00.csv")) == mtime))

    a3 = run_fold(X, meta, subj, "CCC", 0, ck)
    checks.append(("no-positive site still produces a fold",
                   a3 is not None and len(a3) > 0))
    checks.append(("no-positive site yields one class only",
                   a3 is None or a3.y.nunique() == 1))

    print()
    for label, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nAll PASS means partitioning, resumption and aggregation are "
          "sound. Set SELFTEST = False and point CONFIG at Drive.")


if SELFTEST:
    selftest()
    sys.exit(0)

# ---------------------------------------------------------------- main

os.makedirs(CKPT, exist_ok=True)
say("=" * 78)
say("B2: leave-one-site-out for the lightweight CNN")
say("=" * 78)
say(f"GPU         : {tf.config.list_physical_devices('GPU')}")
try:
    SLICES = ensure_slices(SLICES)
except FileNotFoundError as e:
    sys.exit(str(e))

say(f"slices      : {SLICES}")
say(f"labels      : {LABEL_SOURCE}")
say(f"repeats     : {N_REPEATS}   seed base: {SEED}")

meta = load_meta(SLICES, LABEL_SOURCE, COHORT)
subj = meta.groupby("subject").agg(y=("y", "first"),
                                   site=("site", "first")).reset_index()
say(f"{len(meta)} slices | {len(subj)} subjects | "
    f"positives {int(subj.y.sum())} | prevalence {subj.y.mean():.4f}")

n_params = build().count_params()
say(f"params      : {n_params:,}  (expect 25,857)")
if n_params != 25857:
    say("[warn] parameter count differs from the manuscript. Check IMG and the "
        "architecture before trusting these numbers.")

site_tab = (subj.groupby("site").agg(n=("y", "size"), pos=("y", "sum"))
            .reset_index().sort_values("pos", ascending=False))
say()
say("sites:")
say(site_tab.to_string(index=False))

X = load_pixels(meta)
say(f"loaded {X.shape}, {X.nbytes/1e9:.2f} GB")

sites = sorted(subj.site.unique())
say(f"\nrunning {len(sites)} sites x {N_REPEATS} repeats = "
    f"{len(sites)*N_REPEATS} fits\n")

for site in sites:
    for rep in range(N_REPEATS):
        run_fold(X, meta, subj, site, rep, CKPT)

# ---------------------------------------------------------------- collect

files = sorted(glob.glob(os.path.join(CKPT, "*_rep*.csv")))
if not files:
    sys.exit("no fold outputs written")
allf = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

rows = []
for (site, rep), g in allf.groupby(["site", "rep"]):
    r = {"site": site, "rep": rep, "n": len(g), "positives": int(g.y.sum()),
         "train_pos": int(g.train_pos.iloc[0])}
    if g.y.nunique() > 1:
        r["AUROC"] = roc_auc_score(g.y, g.p)
        r["AUPRC"] = average_precision_score(g.y, g.p)
    else:
        r["AUROC"] = np.nan
        r["AUPRC"] = np.nan
    # specificity at the inherited threshold: meaningful even with no positives
    neg = g[g.y == 0]
    r["specificity_at_0.5"] = float((neg.p < 0.5).mean()) if len(neg) else np.nan
    rows.append(r)
per_rep = pd.DataFrame(rows)

per_site = (per_rep.groupby("site")
            .agg(n=("n", "first"), positives=("positives", "first"),
                 train_pos=("train_pos", "first"), reps=("rep", "size"),
                 AUROC_mean=("AUROC", "mean"), AUROC_sd=("AUROC", "std"),
                 AUPRC_mean=("AUPRC", "mean"), AUPRC_sd=("AUPRC", "std"),
                 spec_mean=("specificity_at_0.5", "mean"))
            .reset_index())
per_site["evaluable"] = per_site.positives > 0
per_site["interpret"] = per_site.positives >= MIN_POS_TO_INTERPRET
per_site = per_site.sort_values(["evaluable", "positives"], ascending=False)
per_site.to_csv(os.path.join(RESULTS, "B2_loso_per_site.csv"), index=False)

say()
say("=" * 78)
say("PER-SITE RESULTS")
say("=" * 78)
say(per_site.round(4).to_string(index=False))

ev = per_site[per_site.evaluable]
it = per_site[per_site.interpret]
say()
say(f"evaluable sites (>=1 positive)          : {len(ev)}/{len(per_site)}")
say(f"interpretable sites (>={MIN_POS_TO_INTERPRET} positives) : "
    f"{len(it)}/{len(per_site)}")
if len(ev):
    say(f"mean AUROC, evaluable sites             : {ev.AUROC_mean.mean():.4f} "
        f"(sd across sites {ev.AUROC_mean.std():.4f})")
if len(it):
    say(f"mean AUROC, interpretable sites only    : {it.AUROC_mean.mean():.4f} "
        f"(sd across sites {it.AUROC_mean.std():.4f})")
noev = per_site[~per_site.evaluable]
if len(noev):
    say(f"mean specificity at 0.5, no-positive sites: "
        f"{noev.spec_mean.mean():.4f}  across {len(noev)} sites, "
        f"{int(noev.n.sum())} subjects")

say()
say("Reading this table:")
say("  Compare the evaluable-site mean against the pooled cross-validated")
say("  AUROC in Table 1. A drop quantifies how much pooled performance")
say("  depended on having seen every scanner - which is the point of the")
say("  analysis, not a failure of the model.")
say()
say(f"  Report `positives` beside every AUROC. Interpret only the "
    f"{len(it)} sites with at least {MIN_POS_TO_INTERPRET} positives; the")
say("  rest are shown for completeness and should be described that way.")
say()
say("  Where a site is mostly positive, holding it out both strips positives")
say("  from training and leaves a skewed test set. Check `train_pos` against")
say("  the full-cohort positive count to see how much was removed.")
say()
say("  The no-positive sites carry the specificity column: the false-positive")
say("  rate on a scanner never seen in training. That is the deployment")
say("  number for a new site whose scans are mostly acceptable, and it is")
say("  worth a sentence even though those sites have no AUROC.")

say()
say(f"wrote {os.path.join(RESULTS, 'B2_loso_per_site.csv')}")
say(f"per-fold probabilities in {CKPT}")
with open(os.path.join(RESULTS, "B2_loso_summary.txt"), "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(out_lines) + "\n")
print(f"wrote {os.path.join(RESULTS, 'B2_loso_summary.txt')}")
