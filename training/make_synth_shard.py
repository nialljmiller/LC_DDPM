"""Write LC_DDPM v3 light curves as an NN_Periodogram training shard.

    python training/make_synth_shard.py --model RUN_DIR --data V3_DIR --out DIR --name lcddpm_v3g --n 100000

Conditions are drawn (without replacement while possible) from the rows of the v3 training file, so the
synthetic set follows the training distribution of survey, class, period, amplitude, magnitude, number of
points and span. Each curve is generated with cadence="model" (times from the cadence model) and the
row's own n_points and span; the light curves themselves are new. Label = the requested period.
--cadence own uses the row's own observing times (the measurement model alone; real cadences, new
magnitudes and errors). --surveys restricts the rows to the named survey tokens (e.g. ASAS-SN-V,VVV-Ks).

Files in --out (format read by NN_Periodogram training/train.py):
  NAME.npz          time (float64, days), mag, err (float32), offsets (int64, N+1)
  NAME_meta.json    one dict per curve: split "train", sourceid, survey, cls (class family), period,
                    amplitude, mag, n_points, span, row (training-file row the conditions came from)
  NAME_labels.json  {"index": i, "freq": 1/period} for every curve
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lc_ddpm.api_v3 import GeneratorV3  # noqa: E402
from lc_ddpm.data_v3 import load_v3  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="v3 run directory")
    p.add_argument("--data", required=True, help="build_v3.py output directory (conditions)")
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="lcddpm_v3")
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--chunk", type=int, default=2048, help="curves per generate() call")
    p.add_argument("--batch", type=int, default=256, help="curves per model batch")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cadence", choices=["model", "own"], default="model",
                   help="model: times from the cadence model; own: the condition row's own times")
    p.add_argument("--surveys", default="", help="comma-separated survey tokens to draw rows from (default all)")
    p.add_argument("--classes", default="", help="comma-separated class tokens to draw rows from (default all), e.g. ECL,RR")
    p.add_argument("--balance", action="store_true",
                   help="draw rows with weight 1/count of their (survey, class, period bin, amplitude bin) cell, so rare "
                        "survey/class/period/amplitude combinations are generated as often as common ones")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / f"{a.name}.npz").exists():
        raise SystemExit(f"{out / a.name}.npz exists; choose another --name or --out")

    arrays, vocab = load_v3(a.data)
    rng = np.random.default_rng(a.seed)
    surveys, classes = vocab["surveys"], vocab["classes"]
    pool = np.arange(len(arrays["survey"]))
    if a.surveys:
        want = [surveys.index(x) for x in a.surveys.split(",")]
        pool = pool[np.isin(arrays["survey"], want)]
    if a.classes:
        pool = pool[np.isin(arrays["cls"][pool], [classes.index(x) for x in a.classes.split(",")])]
    if a.balance:
        pb = np.digitize(np.log10(arrays["period"][pool]), np.arange(-1.5, 3.01, 0.25))
        ab = np.digitize(np.log10(np.maximum(arrays["amplitude"][pool], 1e-4)), np.arange(-2.0, 0.81, 0.2))
        cell = np.unique(np.stack([arrays["survey"][pool], arrays["cls"][pool], pb, ab], 1), axis=0, return_inverse=True)[1].ravel()
        w = 1.0 / np.bincount(cell)[cell]
        rows = rng.choice(pool, a.n, replace=True, p=w / w.sum())
        print(f"balance: {cell.max() + 1} cells over {len(pool)} rows", flush=True)
    else:
        rows = np.concatenate([rng.permutation(pool) for _ in range(-(-a.n // len(pool)))])[:a.n]
    g = GeneratorV3.from_dir(a.model)
    off = arrays["offsets"]

    T, M, E, meta = [], [], [], []
    t0 = time.time()
    keys = np.stack([arrays["survey"][rows], arrays["cls"][rows]], 1)
    for s, c in sorted({tuple(k) for k in keys.tolist()}):
        grp = rows[(keys[:, 0] == s) & (keys[:, 1] == c)]
        for k in range(0, len(grp), a.chunk):
            r = grp[k:k + a.chunk]
            mag = arrays["mag"][r].astype(np.float64)
            cls = classes[c] if c >= 0 else None
            kw = (dict(times=[np.asarray(arrays["time"][off[j]:off[j + 1]], np.float64) for j in r])
                  if a.cadence == "own" else
                  dict(n_points=arrays["n_points"][r], span=arrays["span"][r], cadence="model"))
            curves = g.generate(surveys[s], arrays["period"][r], arrays["amplitude"][r],
                                mag=mag if np.isfinite(mag).any() else None, cls=cls,
                                guidance=a.guidance, steps=a.steps, batch=a.batch,
                                seed=int(rng.integers(2 ** 62)), **kw)
            for row, cv in zip(r, curves):
                ok = np.isfinite(cv["time"]) & np.isfinite(cv["mag"]) & np.isfinite(cv["err"]) & (cv["err"] > 0)
                if ok.sum() < 10:
                    continue
                T.append(cv["time"][ok]); M.append(cv["mag"][ok]); E.append(cv["err"][ok])
                meta.append({"split": "train", "sourceid": f"{a.name}_{len(meta)}", "survey": surveys[s],
                             "cls": cls or "", "period": float(arrays["period"][row]),
                             "amplitude": float(arrays["amplitude"][row]), "mag": float(cv["mean_mag"]),
                             "n_points": int(ok.sum()), "span": float(cv["time"][ok][-1]), "row": int(row)})
            print(f"[{time.time() - t0:.0f}s] {surveys[s]} {cls}: {len(meta)} curves", flush=True)

    off = np.concatenate([[0], np.cumsum([len(t) for t in T])]).astype(np.int64)
    np.savez(out / f"{a.name}.npz", time=np.concatenate(T).astype(np.float64),
             mag=np.concatenate(M).astype(np.float32), err=np.concatenate(E).astype(np.float32), offsets=off)
    json.dump(meta, open(out / f"{a.name}_meta.json", "w"))
    json.dump([{"index": i, "freq": 1.0 / m["period"]} for i, m in enumerate(meta)],
              open(out / f"{a.name}_labels.json", "w"))
    summary = {"n": len(meta), "dropped": int(a.n - len(meta)), "seconds": round(time.time() - t0),
               "per_survey": {s: sum(m["survey"] == s for m in meta) for s in surveys}}
    (out / f"{a.name}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
