"""
B5_interrater_kappa.py  -  seconds, CPU. Laptop or Colab.

Reviewer point 1c: inter-rater reliability is claimed but never measured.

It cannot be measured on the analysed cohort. That cohort was built by keeping
only scans where the two raters agreed, so every file derived from it
(abide_cohort_835_full.csv, Bad_Good dataset labels.xlsx, abide_cohort_
extractable.csv) has ZERO disagreements and returns kappa = 1.000 by
construction. Verified on all three.

This script tests a candidate upstream file and, if it holds disagreements,
computes the real figures.

THE ONE THING IT CHECKS FIRST
-----------------------------
Does the file contain rows where rater 2 and rater 3 disagree? If not, it says
so plainly and stops rather than printing a meaningless 1.000.

THE TWO-SCALE PROBLEM, AND WHY TWO KAPPAS ARE REPORTED
------------------------------------------------------
Rater 2 uses a three-level scale (OK / maybe / fail); rater 3 uses two
(OK / fail). Cohen's kappa needs both raters on the same category set, so
"maybe" has to be collapsed - and collapsing it toward OK or toward fail gives
different answers. Choosing one silently would be picking the flattering
number, so both are reported, together with the raw cross-tabulation.

In the manuscript, report both and say the true value lies between them. That
is more honest than one figure, and it costs a single clause.

OUTPUTS
    results/B5_interrater_kappa.csv
    results/B5_crosstab.csv
    results/B5_summary.txt
"""

import os, sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- CONFIG
if os.path.isdir("/content"):                       # Colab
    V4 = "/content/drive/MyDrive/lightweight_V4"
    CANDIDATE = "/content/drive/MyDrive/abide_final/abide_labels.csv"
else:                                               # laptop
    V4 = r"G:\PhD Dataset\lightweight_V4"
    CANDIDATE = r"G:\PhD Dataset\abide_final\abide_labels.csv"

COHORT_835 = os.path.join(V4, "cohort", "abide_cohort_835_full.csv")
RESULTS    = os.path.join(V4, "results")
SELFTEST   = False
# ------------------------------------------------------------------------

V4 = os.environ.get("LW_V4", V4)
CANDIDATE = os.environ.get("LW_CANDIDATE", CANDIDATE)
if os.environ.get("LW_V4"):
    COHORT_835 = os.path.join(V4, "cohort", "abide_cohort_835_full.csv")
    RESULTS = os.path.join(V4, "results")

out = []


def say(s=""):
    print(s)
    out.append(str(s))


def kappa(a, b):
    """Cohen's kappa for two equal-length label vectors over a shared set."""
    cats = sorted(set(a) | set(b))
    idx = {c: i for i, c in enumerate(cats)}
    n = len(a)
    m = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    po = np.trace(m) / n
    pe = float((m.sum(0) * m.sum(1)).sum()) / (n * n)
    return (po - pe) / (1 - pe) if pe != 1 else float("nan"), po


def find_cols(d):
    low = {c.lower(): c for c in d.columns}
    r2 = next((low[c] for c in low if "rater_2" in c or "rater2" in c), None)
    r3 = next((low[c] for c in low if "rater_3" in c or "rater3" in c), None)
    return r2, r3


# ---------------------------------------------------------------- selftest
if SELFTEST:
    print("SELFTEST - synthetic ratings, nothing read or written\n")
    # perfect agreement must give kappa 1; independent labels near 0
    a = ["OK"]*80 + ["fail"]*20
    k1, p1 = kappa(a, a)
    rng = np.random.default_rng(0)
    b = list(rng.choice(["OK", "fail"], size=4000, p=[.8, .2]))
    c = list(rng.choice(["OK", "fail"], size=4000, p=[.8, .2]))
    k2, p2 = kappa(b, c)
    # one systematic disagreement must drop kappa below 1
    d1 = ["OK"]*90 + ["fail"]*10
    d2 = ["OK"]*85 + ["fail"]*5 + ["OK"]*10
    k3, _ = kappa(d1, d2)
    checks = [
        ("perfect agreement gives kappa 1.0", abs(k1 - 1.0) < 1e-9),
        ("perfect agreement gives raw agreement 1.0", abs(p1 - 1.0) < 1e-9),
        ("independent raters give kappa near 0", abs(k2) < 0.08),
        ("any disagreement drops kappa below 1", k3 < 1.0),
        ("raw agreement exceeds kappa when prevalence is skewed", p2 > k2),
    ]
    for label, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    sys.exit(0)

os.makedirs(RESULTS, exist_ok=True)

say("=" * 76)
say("B5: inter-rater agreement - is this file upstream of the 835?")
say("=" * 76)

if not os.path.exists(CANDIDATE):
    sys.exit(f"candidate file not found:\n  {CANDIDATE}\n"
             f"Set CANDIDATE in CONFIG to the file you want tested.")

d = pd.read_csv(CANDIDATE) if CANDIDATE.lower().endswith(".csv") \
    else pd.read_excel(CANDIDATE)
say(f"file    : {CANDIDATE}")
say(f"rows    : {len(d)}")
say(f"columns : {list(d.columns)}")

r2, r3 = find_cols(d)
if not (r2 and r3):
    sys.exit("\nNo rater_2 / rater_3 columns found. This is not the file.")
say(f"\nusing columns: {r2!r} and {r3!r}")

sub = d[[r2, r3]].dropna()
say(f"rows with BOTH ratings present: {len(sub)}  "
    f"(of {len(d)}; {len(d)-len(sub)} missing one or both)")
say(f"\n{r2} values: {sorted(sub[r2].astype(str).unique())}")
say(f"{r3} values: {sorted(sub[r3].astype(str).unique())}")

a = sub[r2].astype(str).str.strip().str.lower()
b = sub[r3].astype(str).str.strip().str.lower()
ct = pd.crosstab(a, b)
say()
say("CROSS-TABULATION")
say(ct.to_string())
ct.to_csv(os.path.join(RESULTS, "B5_crosstab.csv"))

# ------------------------------------------------- the gating check
def is_agreement(x, y):
    """Agreeing pairs under the cohort's own rule: OK/OK, fail/fail,
    maybe/fail. Anything else is a disagreement."""
    return (x == y) or (x == "maybe" and y == "fail")


dis = int(sum(1 for x, y in zip(a, b) if not is_agreement(x, y)))
say()
say(f"rows where the raters DISAGREE: {dis}")

if dis == 0:
    say()
    say("=" * 76)
    say("THIS FILE IS ALREADY FILTERED - IT CANNOT ANSWER POINT 1c")
    say("=" * 76)
    say("Zero disagreements means the agreement rule was applied before this")
    say("file was written, so kappa would come out 1.000 by construction.")
    say("That is the same situation as abide_cohort_835_full.csv and the")
    say("labels workbook.")
    say()
    say("Stop looking. Write this in Limitations instead:")
    say()
    say("  Inter-rater agreement cannot be estimated from the analysed")
    say("  cohort, because that cohort was constructed by requiring the two")
    say("  raters to agree; kappa is 1.000 by construction and is not")
    say("  reported as a reliability estimate.")
    say()
    say("That fully answers the reviewer. Do not spend more time on it.")
    with open(os.path.join(RESULTS, "B5_summary.txt"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    sys.exit(0)

# ------------------------------------------------- the real computation
say()
say("=" * 76)
say("THIS IS THE RIGHT FILE - computing agreement")
say("=" * 76)

rows = []
for name, mapping in [("maybe -> OK", {"maybe": "ok"}),
                      ("maybe -> fail", {"maybe": "fail"})]:
    aa = a.replace(mapping)
    k, po = kappa(list(aa), list(b))
    rows.append({"collapsing": name, "n": len(aa), "kappa": round(k, 4),
                 "raw_agreement": round(po, 4)})
    say(f"  {name:16s} kappa = {k:.4f}   raw agreement = {po:.4f}")

if "maybe" not in set(a):
    say("  (no 'maybe' ratings present, so both rows are identical)")

res = pd.DataFrame(rows)
res.to_csv(os.path.join(RESULTS, "B5_interrater_kappa.csv"), index=False)

lo, hi = sorted([rows[0]["kappa"], rows[-1]["kappa"]])
say()
say(f"Report both: kappa lies between {lo:.3f} and {hi:.3f} depending on how")
say("the three-level scale is collapsed onto the two-level one. Say that")
say("explicitly rather than choosing one.")

# ------------------------------------------------- what the filter removed
say()
say("=" * 76)
say("WHAT THE AGREEMENT FILTER REMOVED  (bears on point 1d)")
say("=" * 76)
say(f"  scans with both ratings      : {len(sub)}")
say(f"  agreeing, i.e. retained      : {len(sub) - dis}")
say(f"  disagreeing, i.e. excluded   : {dis}  ({100*dis/len(sub):.1f}%)")

if os.path.exists(COHORT_835):
    c835 = pd.read_csv(COHORT_835)
    say(f"  analysed cohort              : {len(c835)}")
    if len(sub) - dis != len(c835):
        say(f"  [note] retained ({len(sub)-dis}) differs from the analysed "
            f"cohort ({len(c835)}). Reconcile before quoting either number -")
        say(f"         other exclusions may sit between the two.")

say()
say(f"  {100*dis/len(sub):.1f}% of rated scans were discarded for rater")
say("  disagreement. State that in Section 2.1 and Limitations: it is the")
say("  quantitative version of the reviewer's concern that excluding")
say("  ambiguous cases inflates apparent performance, and reporting it")
say("  yourself is far better than leaving it to be inferred.")

say()
say(f"wrote {os.path.join(RESULTS, 'B5_interrater_kappa.csv')}")
say(f"wrote {os.path.join(RESULTS, 'B5_crosstab.csv')}")
with open(os.path.join(RESULTS, "B5_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
print(f"wrote {os.path.join(RESULTS, 'B5_summary.txt')}")
