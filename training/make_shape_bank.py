"""Shape library for NN_Periodogram's signal injection: phase profiles with the period they belong to.

    python training/make_shape_bank.py --bank BANK_DIR --out shapes_real.npz                       # real fitted profiles
    python training/make_shape_bank.py --bank BANK_DIR --model V2_RUN_DIR --out shapes_lcddpm.npz  # LC_DDPM profiles

Rows: the bank rows the v2 shape model trains on (select_rows with --min-snr and --max-repeats, as
training/train.py). Without --model the rows' own fitted profiles are written (an empirical library of
training-split stars). With --model, one new profile is generated per row (--n rows drawn at random, with
replacement past the row count) from that row's conditions (survey, class, period, amplitude, magnitude).

Output npz: profile float32 (N, nbins), DESIGN.md convention (magnitudes, min 0, max 1, faintest point at
index 0); period float64 (N,) days; survey, cls int16 (bank vocab indices); source "real" or "lcddpm".
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lc_ddpm.data import load_bank, select_rows  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bank", required=True)
    p.add_argument("--model", help="v2 run directory (lc_ddpm.pt); omit for the real profiles")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=0, help="profiles to generate (default: one per row)")
    p.add_argument("--min-snr", type=float, default=5.0)
    p.add_argument("--max-repeats", type=int, default=2)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--surveys", default="", help="comma-separated survey tokens to keep (default all), e.g. ASAS-SN-V,VVV-Ks")
    a = p.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")
    arrays, vocab = load_bank(a.bank)
    rows = select_rows(arrays, a.min_snr, max_repeats=a.max_repeats)
    if a.surveys:
        rows = rows[np.isin(arrays["survey"][rows], [vocab["surveys"].index(x) for x in a.surveys.split(",")])]
    rng = np.random.default_rng(a.seed)
    if a.model:
        from lc_ddpm.api import Generator
        n = a.n or len(rows)
        rows = rows[rng.permutation(len(rows))] if n <= len(rows) else rng.choice(rows, n)
        rows = rows[:n]
        g = Generator.from_pretrained(a.model)
        prof = g.sample_profiles(arrays["survey"][rows].astype(int), arrays["cls"][rows].astype(int),
                                 arrays["period"][rows], arrays["amplitude"][rows], arrays["mag"][rows],
                                 guidance=a.guidance, steps=a.steps, seed=a.seed)
        source = "lcddpm"
    else:
        prof, source = arrays["profile"][rows], "real"
    np.savez(a.out, profile=np.asarray(prof, np.float32), period=arrays["period"][rows].astype(np.float64),
             survey=arrays["survey"][rows].astype(np.int16), cls=arrays["cls"][rows].astype(np.int16),
             source=np.array(source))
    print(f"wrote {a.out}: {len(rows)} {source} profiles", flush=True)


if __name__ == "__main__":
    main()
