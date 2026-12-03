"""
M5_cpu_latency.py  -  RUN IN COLAB. CPU only, ~3-5 minutes.

Re-measures inference latency properly, and records the hardware it was
measured on.

WHY RE-MEASURE
--------------
The original measurement had three problems:

1. Nothing set the thread count, so TensorFlow used every available core.
   Section 2.10 claims the measurement was single-threaded. It was not. A
   reviewer who reads the code will see that immediately.

2. `tf.device("/CPU:0")` does not reliably keep Keras off a visible GPU. The
   only dependable way is to make the GPU invisible before TensorFlow
   initialises its devices, which this script does on its first lines.

3. Timing wrapped `model.predict()`, which for a 20-slice batch spends a
   large and roughly constant fraction of its time in the predict harness -
   data adapter construction, callback setup - rather than in the network.
   A constant overhead added to every model compresses the ratios between
   them, so it distorts exactly the comparison the efficiency claim rests on.

This script fixes all three and reports both measurements so you can see the
size of the effect:

    predict_ms  - what the original code measured, for comparison
    direct_ms   - a direct forward pass, which is the network's actual cost

Report `direct_ms`, state the thread count, and name the CPU.

IT ALSO RECORDS THE HARDWARE
----------------------------
Colab allocates different host CPUs between sessions, so a latency figure
without a named processor is not reproducible. The model name, core count and
thread settings are printed and written to the summary.

ARCHITECTURES
-------------
The four pretrained backbones are rebuilt with `weights=None`: weight values
do not affect latency, and this avoids a download. The script asserts each
parameter count against the value in your manuscript, so if your head differs
from the one assumed here you will be told rather than silently measuring a
different model.

OUTPUTS
    results/M5_cpu_latency.csv
    results/M5_summary.txt
"""

import os

# These four must run before TensorFlow initialises its devices.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import sys, json, time, platform, subprocess
import numpy as np
import pandas as pd
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

# ---------------------------------------------------------------- CONFIG
if os.path.isdir("/content"):
    V4 = "/content/drive/MyDrive/lightweight_V4"
else:
    V4 = r"G:\PhD Dataset\lightweight_V4"

RESULTS = os.path.join(V4, "results")
IMG = 128
N_SLICES = 20          # one subject
WARMUP = 5
REPS = 30
SELFTEST = False

# parameter counts as stated in the manuscript, for the assertion
EXPECTED = {
    "ResNet50": 23_590_000,
    "EfficientNetB0": 4_050_000,
    "DenseNet121": 7_040_000,
    "MobileNetV3Small": 940_000,
    "LightweightCNN": 25_857,
}
TOL = 0.02             # 2% - the head may differ slightly from the assumed one
# ------------------------------------------------------------------------

V4 = os.environ.get("LW_V4", V4)
if os.environ.get("LW_V4"):
    RESULTS = os.path.join(V4, "results")

out = []


def say(s=""):
    print(s)
    out.append(str(s))


def cpu_name():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


def lightweight():
    return tf.keras.Sequential([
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


def pretrained(name):
    ctor = {"ResNet50": tf.keras.applications.ResNet50,
            "EfficientNetB0": tf.keras.applications.EfficientNetB0,
            "DenseNet121": tf.keras.applications.DenseNet121,
            "MobileNetV3Small": tf.keras.applications.MobileNetV3Small}[name]
    base = ctor(include_top=False, weights=None, input_shape=(IMG, IMG, 3))
    return tf.keras.Sequential([
        tf.keras.layers.Input((IMG, IMG, 3)), base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])


def time_it(fn, warmup=WARMUP, reps=REPS):
    """Median and IQR of per-call wall time, in milliseconds."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts = np.asarray(ts)
    return (float(np.median(ts)),
            float(np.percentile(ts, 25)), float(np.percentile(ts, 75)))


# ---------------------------------------------------------------- selftest
if SELFTEST:
    print("SELFTEST - tiny model, nothing read or written\n")
    checks = [("GPU is hidden", not tf.config.list_logical_devices("GPU")),
              ("intra-op threads pinned to 1",
               tf.config.threading.get_intra_op_parallelism_threads() == 1),
              ("inter-op threads pinned to 1",
               tf.config.threading.get_inter_op_parallelism_threads() == 1)]
    m = lightweight()
    checks.append(("lightweight model is 25,857 parameters",
                   m.count_params() == 25857))
    x = np.full((N_SLICES, IMG, IMG, 1), 128.0, np.float32)
    xt = tf.constant(x)
    med, lo, hi = time_it(lambda: m(xt, training=False), warmup=2, reps=5)
    checks += [("a forward pass is timed and positive", med > 0),
               ("IQR brackets the median", lo <= med <= hi),
               ("a CPU model name is obtainable", len(cpu_name()) > 3)]
    for lbl, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {lbl}")
    print(f"\n  cpu: {cpu_name()}")
    sys.exit(0)

os.makedirs(RESULTS, exist_ok=True)

say("=" * 78)
say("M5: CPU inference latency, single-threaded, GPU hidden")
say("=" * 78)
say(f"CPU            : {cpu_name()}")
say(f"logical cores  : {os.cpu_count()}")
say(f"intra-op threads: "
    f"{tf.config.threading.get_intra_op_parallelism_threads()}")
say(f"inter-op threads: "
    f"{tf.config.threading.get_inter_op_parallelism_threads()}")
say(f"visible GPUs   : {tf.config.list_logical_devices('GPU')}  (must be empty)")
say(f"python {sys.version.split()[0]} | tensorflow {tf.__version__}")
say(f"batch          : {N_SLICES} slices = 1 subject, {IMG}x{IMG}")
say(f"timing         : {WARMUP} warm-up calls, median of {REPS}")
say()

if tf.config.list_logical_devices("GPU"):
    sys.exit("GPU still visible - rerun this as the FIRST cell of a fresh "
             "runtime, before any other TensorFlow import.")

rows = []
for name in ["LightweightCNN", "ResNet50", "EfficientNetB0",
             "DenseNet121", "MobileNetV3Small"]:
    tf.keras.backend.clear_session()
    m = lightweight() if name == "LightweightCNN" else pretrained(name)
    n = m.count_params()
    exp = EXPECTED[name]
    ok = abs(n - exp) / exp <= TOL
    ch = 1 if name == "LightweightCNN" else 3
    x = tf.constant(np.full((N_SLICES, IMG, IMG, ch), 128.0, np.float32))

    # Graph-compiled forward pass. This is the one to report: it is how a
    # deployed model runs, with no Keras predict harness in the timing.
    fwd = tf.function(lambda t: m(t, training=False))
    c_med, c_lo, c_hi = time_it(lambda: fwd(x))
    # Eager call: no harness, but also no graph optimisation, so it is SLOWER
    # than deployment for the larger models. Reported for contrast only.
    d_med, _, _ = time_it(lambda: m(x, training=False), reps=max(5, REPS // 3))
    p_med, _, _ = time_it(lambda: m.predict(x, verbose=0),
                          warmup=2, reps=max(5, REPS // 3))

    say(f"{name:<18s} params {n:>12,}  {'ok' if ok else 'MISMATCH, expected ' + format(exp, ',')}")
    say(f"{'':<18s} compiled {c_med:7.1f} ms  [IQR {c_lo:.1f}-{c_hi:.1f}]   <- report this")
    say(f"{'':<18s} eager    {d_med:7.1f} ms")
    say(f"{'':<18s} predict  {p_med:7.1f} ms  (what the original code measured)")
    rows.append({"architecture": name, "params": n,
                 "params_expected": exp, "params_match": bool(ok),
                 "compiled_ms": round(c_med, 1),
                 "compiled_iqr_lo": round(c_lo, 1),
                 "compiled_iqr_hi": round(c_hi, 1),
                 "eager_ms": round(d_med, 1), "predict_ms": round(p_med, 1)})
    del m

res = pd.DataFrame(rows)
res["x_ours"] = (res.compiled_ms / res.compiled_ms.iloc[0]).round(2)
res.to_csv(os.path.join(RESULTS, "M5_cpu_latency.csv"), index=False)

say()
say("=" * 78)
say(res.to_string(index=False))

bad = res[~res.params_match]
if len(bad):
    say()
    say("[!] PARAMETER COUNT MISMATCH for: " + ", ".join(bad.architecture))
    say("    The head assumed here differs from the one you trained. Latency")
    say("    is dominated by the backbone so the figures are still indicative,")
    say("    but substitute your own build() before quoting them.")

say()
say("=" * 78)
say("WHAT TO REPORT")
say("=" * 78)
say("Report the `compiled_ms` column: a graph-compiled forward pass, which is")
say("how a deployed model actually runs. The other two columns are shown so")
say("you can see why it is the right one.")
say()
say("  predict_ms carries the Keras predict harness, a roughly constant")
say("  per-call cost that compresses the ratios between models.")
say("  eager_ms removes that harness but also removes graph optimisation, so")
say("  for the larger architectures it is SLOWER than deployment, not faster.")
say("  Neither is representative; the compiled pass is.")
say()
say("Section 2.10 must now say single-threaded only because this script")
say("pinned both thread pools to 1 and hid the GPU. Name the CPU above.")
say()
say("If the ratio between ours and ResNet-50 differs materially from the")
say("submitted 110 vs 213 ms, update Section 3.5 and Section 4.2 to match.")
say("The efficiency argument no longer leans on latency, so a changed ratio")
say("costs nothing - but an unchanged number that the code cannot reproduce")
say("would cost a great deal.")

with open(os.path.join(RESULTS, "M5_summary.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
say()
say(f"wrote {os.path.join(RESULTS, 'M5_cpu_latency.csv')}")
print(f"wrote {os.path.join(RESULTS, 'M5_summary.txt')}")
