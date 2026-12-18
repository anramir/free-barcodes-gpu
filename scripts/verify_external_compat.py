#!/usr/bin/env python3
"""External compatibility validation and biophysical/thermodynamic profiling
for Track B FREE error-correcting DNA barcode catalogs.

Validates all 12 exported catalogs (6 standard + 6 bidirectional RC-safe) against:
  1. Exact hawkjo/freebarcodes biophysical filters and decoding-sphere disjointness.
  2. End-to-end synthetic prefix-identification decoding using the exact DP
     free_divergence matrix from hawkjo/freebarcodes/editmeasures.pyx with
     random 12-bp flanking sequences.
  3. Nearest-neighbor melting temperature Tm using SantaLucia (1998) PNAS
     unified parameters (50 mM Na+, 250 nM total strand concentration).
  4. Decoding-sphere volume distributions comparing our catalogs against the
     official Hawkins et al. (PNAS 2018) baselines and the valid universe U(n).

Output: paper_bioinformatics/external_compat_results.json
"""
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from verify_free_barcodes import (  # noqa: E402
    ALPHABET,
    check_biophysical,
    free_decode_sphere,
    free_divergence,
    gc_max_for_len,
    rc,
    verify_free_barcodes,
)

# SantaLucia (1998) PNAS 95(4):1460-1465, Table 1 unified NN parameters (1 M NaCl)
# Enthalpy dH in kcal/mol, Entropy dS in cal/(K*mol).
# Each entry maps a 5'->3' dinucleotide step to its canonical Watson-Crick stack.
NN_PARAMS = {
    "AA": (-7.9, -22.2),
    "TT": (-7.9, -22.2),
    "AT": (-7.2, -20.4),
    "TA": (-7.2, -21.3),
    "CA": (-8.5, -22.7),
    "TG": (-8.5, -22.7),
    "GT": (-8.4, -22.4),
    "AC": (-8.4, -22.4),
    "CT": (-7.8, -21.0),
    "AG": (-7.8, -21.0),
    "GA": (-8.2, -22.2),
    "TC": (-8.2, -22.2),
    "CG": (-10.6, -27.2),
    "GC": (-9.8, -24.4),
    "GG": (-8.0, -19.9),
    "CC": (-8.0, -19.9),
}
INIT_GC = (0.1, -2.8)
INIT_AT = (2.3, 4.1)
SYM_DS = -1.4
R_GAS = 1.98720425864083  # cal/(K*mol)


def tm_santalucia_1998(seq: str, na_molar: float = 0.050, ct_molar: float = 250e-9) -> float:
    """Nearest-neighbor DNA duplex Tm (Celsius) via SantaLucia (1998) PNAS.

    Includes terminal initiation terms (per end), symmetry correction for
    self-complementary duplexes, and Eq. (8) monovalent cation salt correction:
        dS(Na+) = dS(1M) + 0.368 * (N - 1) * ln([Na+]).
    """
    n = len(seq)
    dh = 0.0
    ds = 0.0
    for i in range(n - 1):
        p = NN_PARAMS[seq[i : i + 2]]
        dh += p[0]
        ds += p[1]
    for end in (seq[0], seq[-1]):
        if end in ("G", "C"):
            dh += INIT_GC[0]
            ds += INIT_GC[1]
        else:
            dh += INIT_AT[0]
            ds += INIT_AT[1]
    self_comp = seq == rc(seq)
    if self_comp:
        ds += SYM_DS
    # Eq. (8) of SantaLucia (1998): N is number of nearest-neighbor phosphates = n - 1
    ds += 0.368 * (n - 1) * math.log(na_molar)
    conc_term = ct_molar if self_comp else (ct_molar / 4.0)
    tm_k = (dh * 1000.0) / (ds + R_GAS * math.log(conc_term))
    return tm_k - 273.15


def max_homopolymer(seq: str) -> int:
    best = 1
    cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def summarize(vals):
    s = sorted(vals)
    m = len(s)
    def pct(p):
        idx = (m - 1) * p
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return s[lo]
        return s[lo] + (s[hi] - s[lo]) * (idx - lo)
    return {
        "count": m,
        "mean": round(statistics.fmean(s), 4),
        "sd": round(statistics.stdev(s), 4) if m > 1 else 0.0,
        "min": round(s[0], 4),
        "p10": round(pct(0.10), 4),
        "median": round(pct(0.50), 4),
        "p90": round(pct(0.90), 4),
        "max": round(s[-1], 4),
        "range": round(s[-1] - s[0], 4),
    }


def biophysics_stats(words, n: int):
    gc_pcts = [100.0 * sum(1 for c in w if c in ("C", "G")) / n for w in words]
    tms = [tm_santalucia_1998(w) for w in words]
    hp = [max_homopolymer(w) for w in words]
    gc_counts = {}
    for w in words:
        g = sum(1 for c in w if c in ("C", "G"))
        gc_counts[str(g)] = gc_counts.get(str(g), 0) + 1
    return {
        "gc_pct": summarize(gc_pcts),
        "gc_count_hist": {k: gc_counts[k] for k in sorted(gc_counts, key=int)},
        "tm_c": summarize(tms),
        "max_homopolymer": max(hp),
        "mean_max_homopolymer": round(statistics.fmean(hp), 3),
    }


def prefix_id_compat_test(words, n: int, e: int, rc_safe: bool, n_trials: int, seed: int):
    """Exact hawkjo/freebarcodes prefix-identification test using DP free_divergence.

    For each synthetic read, we mutate a barcode (or its RC in bidirectional mode)
    with k in [0, e] random substitutions/insertions/deletions, append a random 12-bp
    flanking sequence, slice the first n bases (prefix identification), and decode by
    scanning EVERY barcode in the catalog with the exact DP free_divergence matrix.
    """
    rng = random.Random(seed)
    m = len(words)
    ok_unique = 0
    misassigned = 0
    ambiguous = 0
    unassigned = 0
    rc_reads = 0

    for t in range(n_trials):
        true_i = t % m if n_trials >= m else rng.randrange(m)
        use_rc = rc_safe and (rng.random() < 0.5)
        if use_rc:
            rc_reads += 1
        src = list(rc(words[true_i]) if use_rc else words[true_i])
        k = rng.randint(0, e)
        for _ in range(k):
            op = rng.randint(0, 2)
            if op == 0 and src:
                pos = rng.randrange(len(src))
                src[pos] = rng.choice([b for b in ALPHABET if b != src[pos]])
            elif op == 1 and src:
                src.pop(rng.randrange(len(src)))
            else:
                src.insert(rng.randrange(len(src) + 1), rng.choice(ALPHABET))
        flank = [rng.choice(ALPHABET) for _ in range(12)]
        obs = "".join((src + flank)[:n])
        assert len(obs) == n

        hits = []
        for idx, b in enumerate(words):
            if free_divergence(b, obs) <= e:
                hits.append(idx)
            elif rc_safe and free_divergence(rc(b), obs) <= e:
                hits.append(idx)
        if len(hits) == 1:
            if hits[0] == true_i:
                ok_unique += 1
            else:
                misassigned += 1
        elif len(hits) > 1:
            ambiguous += 1
        else:
            unassigned += 1

    return {
        "n_trials": n_trials,
        "rc_reads": rc_reads,
        "unique_correct": ok_unique,
        "misassigned": misassigned,
        "ambiguous": ambiguous,
        "unassigned": unassigned,
        "exact_pass": (ok_unique == n_trials and misassigned == 0 and ambiguous == 0 and unassigned == 0),
    }


def sphere_sizes_for_set(words, e: int, rc_safe: bool):
    if not rc_safe:
        return [len(free_decode_sphere(w, e)) for w in words]
    return [len(free_decode_sphere(w, e) | free_decode_sphere(rc(w), e)) for w in words]


def sample_valid_universe(n: int, k_sample: int, seed: int):
    gc_max = gc_max_for_len(n)
    rng = random.Random(seed)
    seen = set()
    out = []
    attempts = 0
    while len(out) < k_sample and attempts < k_sample * 80:
        attempts += 1
        w = "".join(rng.choice(ALPHABET) for _ in range(n))
        if w in seen:
            continue
        ok, _ = check_biophysical(w, n, gc_max)
        if ok:
            seen.add(w)
            out.append(w)
    return out


def load_best_records():
    best = {}
    for fn in sorted((ROOT / "records_free").glob("*.json")):
        d = json.loads(fn.read_text(encoding="utf-8"))
        key = (int(d["n"]), int(d["e"]), bool(d["rc_safe"]))
        if key not in best or int(d["size"]) > int(best[key]["size"]):
            d["_file"] = fn.name
            best[key] = d
    return best


def main():
    t0 = time.time()
    best = load_best_records()
    results = {
        "tm_model": {
            "source": "SantaLucia (1998) PNAS 95(4):1460-1465, Table 1 + Eq. 8",
            "na_molar": 0.050,
            "ct_molar": 250e-9,
        },
        "catalogs": {},
        "baselines": {},
        "comparisons": {},
        "universe_samples": {},
        "n11_n12_baselines": {},
    }

    # Sanity check: SantaLucia (1998) test oligo CGATCG (self-comp) and non-self-comp sanity
    results["tm_model"]["sanity_checks_c"] = {
        "ATCGATCG_50mM_250nM": round(tm_santalucia_1998("ATCGATCG"), 2),
        "GCGCGCGC_50mM_250nM": round(tm_santalucia_1998("GCGCGCGC"), 2),
        "ATATATAT_50mM_250nM": round(tm_santalucia_1998("ATATATAT"), 2),
    }
    print("Tm sanity checks (50 mM Na+, 250 nM):", results["tm_model"]["sanity_checks_c"], flush=True)

    # 1. Verify all 12 exported catalogs
    print("\n=== 1. Verifying all 12 Track B catalogs ===", flush=True)
    for (n, e, rc_safe), rec in sorted(best.items()):
        words = sorted(rec["words"])
        m = len(words)
        key = f"n{n}_e{e}" + ("_RC" if rc_safe else "")
        print(f"  [{key}] M={m} ({rec['_file']})...", flush=True)

        # Full exact sphere disjointness + biophysical check
        ok, vrep = verify_free_barcodes(words, n, e, rc_safe=rc_safe, compute_stats=False)
        assert ok, f"Verification FAILED for {key}: {vrep}"

        # End-to-end DP free_divergence prefix-identification test
        n_trials = 500 if m <= 250 else (250 if m <= 800 else 100)
        dp_res = prefix_id_compat_test(words, n, e, rc_safe=rc_safe, n_trials=n_trials, seed=31415 + n * 100 + e * 10 + int(rc_safe))
        assert dp_res["exact_pass"], f"DP prefix ID FAILED for {key}: {dp_res}"

        # Sphere size distribution (union sphere size for RC-safe)
        sph_sizes = sphere_sizes_for_set(words, e, rc_safe=rc_safe)
        sph_stats = summarize(sph_sizes)
        vol_bound = int((4 ** n) // sph_stats["mean"])

        # Biophysical + Tm stats
        bio = biophysics_stats(words, n)

        results["catalogs"][key] = {
            "n": n,
            "e": e,
            "rc_safe": rc_safe,
            "size": m,
            "gc_max": gc_max_for_len(n),
            "source_record": rec["_file"],
            "solver": rec.get("solver", "unknown"),
            "elapsed_sec": rec.get("elapsed_sec"),
            "exact_sphere_verified": True,
            "sphere_collisions": vrep["sphere_collisions"],
            "biophysical_failures": vrep["biophysical_failures"],
            "dp_prefix_id": dp_res,
            "sphere_size": sph_stats,
            "sphere_sizes_raw": sph_sizes if m <= 250 else None,
            "volume_bound_from_mean": vol_bound,
            "packing_efficiency_vs_vol_bound_pct": round(100.0 * m / vol_bound, 2) if vol_bound > 0 else None,
            "biophysics": bio,
        }
        print(
            f"    PASS: sph mean={sph_stats['mean']:.2f} (sd={sph_stats['sd']:.2f}, [{sph_stats['min']},{sph_stats['max']}]), "
            f"Tm={bio['tm_c']['mean']:.2f}±{bio['tm_c']['sd']:.2f}°C, "
            f"GC={bio['gc_pct']['mean']:.1f}±{bio['gc_pct']['sd']:.1f}%, "
            f"DP prefix ID={dp_res['unique_correct']}/{dp_res['n_trials']}",
            flush=True,
        )

    # 2. Verify all 6 PNAS 2018 baselines for n in {8,9,10}
    print("\n=== 2. Profiling PNAS 2018 baselines (n=8,9,10) ===", flush=True)
    for n in (8, 9, 10):
        for e in (1, 2):
            key = f"n{n}_e{e}"
            bp = ROOT / "data" / "free_baselines" / f"barcodes{n}-{e}.txt"
            words = [l.strip() for l in bp.read_text().splitlines() if l.strip()]
            m = len(words)
            print(f"  [baseline {key}] M={m}...", flush=True)
            ok, vrep = verify_free_barcodes(words, n, e, rc_safe=False, compute_stats=False)
            assert ok, f"Baseline verification FAILED for {key}: {vrep}"
            sph_sizes = sphere_sizes_for_set(words, e, rc_safe=False)
            sph_stats = summarize(sph_sizes)
            vol_bound = int((4 ** n) // sph_stats["mean"])
            bio = biophysics_stats(words, n)
            results["baselines"][key] = {
                "n": n,
                "e": e,
                "size": m,
                "gc_max": gc_max_for_len(n),
                "exact_sphere_verified": True,
                "sphere_size": sph_stats,
                "sphere_sizes_raw": sph_sizes if m <= 250 else None,
                "volume_bound_from_mean": vol_bound,
                "packing_efficiency_vs_vol_bound_pct": round(100.0 * m / vol_bound, 2) if vol_bound > 0 else None,
                "biophysics": bio,
            }

            ours = results["catalogs"][key]
            gain_m = ours["size"] - m
            gain_pct = 100.0 * gain_m / m
            sph_diff = ours["sphere_size"]["mean"] - sph_stats["mean"]
            sph_diff_pct = 100.0 * sph_diff / sph_stats["mean"]
            results["comparisons"][key] = {
                "baseline_M": m,
                "ours_M": ours["size"],
                "delta_M": gain_m,
                "gain_pct": round(gain_pct, 2),
                "baseline_mean_sphere": sph_stats["mean"],
                "ours_mean_sphere": ours["sphere_size"]["mean"],
                "delta_mean_sphere": round(sph_diff, 2),
                "delta_mean_sphere_pct": round(sph_diff_pct, 2),
                "baseline_tm_mean": bio["tm_c"]["mean"],
                "ours_tm_mean": ours["biophysics"]["tm_c"]["mean"],
                "baseline_tm_sd": bio["tm_c"]["sd"],
                "ours_tm_sd": ours["biophysics"]["tm_c"]["sd"],
                "baseline_gc_mean": bio["gc_pct"]["mean"],
                "ours_gc_mean": ours["biophysics"]["gc_pct"]["mean"],
            }
            print(
                f"    baseline M={m} -> ours M={ours['size']} (+{gain_pct:.2f}%) | "
                f"mean|S|: {sph_stats['mean']:.2f} -> {ours['sphere_size']['mean']:.2f} ({sph_diff_pct:+.2f}%) | "
                f"Tm: {bio['tm_c']['mean']:.2f}±{bio['tm_c']['sd']:.2f} -> {ours['biophysics']['tm_c']['mean']:.2f}±{ours['biophysics']['tm_c']['sd']:.2f}°C",
                flush=True,
            )

    # 3. Sample biophysical universe U(n) for sphere-volume distribution comparison (n=8,9,10)
    print("\n=== 3. Sampling biophysical universe U(n) sphere volumes ===", flush=True)
    for n in (8, 9, 10):
        samp = sample_valid_universe(n, 600, seed=9000 + n)
        for e in (1, 2):
            key = f"n{n}_e{e}"
            # Keep sample smaller for n=10, e=2 so runtime stays quick
            sub = samp if not (n == 10 and e == 2) else samp[:250]
            sz = [len(free_decode_sphere(w, e)) for w in sub]
            st = summarize(sz)
            results["universe_samples"][key] = {
                "n": n,
                "e": e,
                "sphere_size": st,
                "sphere_sizes_raw": sz,
            }
            print(f"  U_sample {key}: k={len(sub)}, mean|S|={st['mean']:.2f}, sd={st['sd']:.2f}, [{st['min']}, {st['max']}]", flush=True)

    # 4. Profile n=11,12 e=2 PNAS 2018 baseline sizes & biophysics (for honest Limitations context)
    print("\n=== 4. Profiling n=11,12 e=2 PNAS 2018 baselines ===", flush=True)
    for n in (11, 12):
        bp = ROOT / "data" / "free_baselines" / f"barcodes{n}-2.txt"
        words = [l.strip() for l in bp.read_text().splitlines() if l.strip()]
        bio = biophysics_stats(words, n)
        results["n11_n12_baselines"][f"n{n}_e2"] = {
            "n": n,
            "e": 2,
            "baseline_size": len(words),
            "cpu_fallback_size": 58 if n == 11 else 122,
            "biophysics": bio,
        }
        print(f"  baseline n={n} e=2: M={len(words)}, Tm={bio['tm_c']['mean']:.2f}±{bio['tm_c']['sd']:.2f}°C", flush=True)

    # Record verified raw Tm values for plotting fig3 cleanly
    tm_raw = {}
    for key in ("n8_e1", "n8_e2", "n9_e1", "n9_e2", "n10_e1", "n10_e2"):
        ours_w = sorted(best[(int(key.split("_")[0][1:]), int(key.split("_")[1][1:]), False)]["words"])
        base_w = [l.strip() for l in (ROOT / "data" / "free_baselines" / f"barcodes{key.split('_')[0][1:]}-{key.split('_')[1][1:]}.txt").read_text().splitlines() if l.strip()]
        tm_raw[key] = {
            "ours_tm": [round(tm_santalucia_1998(w), 3) for w in ours_w],
            "base_tm": [round(tm_santalucia_1998(w), 3) for w in base_w],
            "ours_gc": [round(100.0 * sum(1 for c in w if c in ("C", "G")) / len(w), 2) for w in ours_w],
            "base_gc": [round(100.0 * sum(1 for c in w if c in ("C", "G")) / len(w), 2) for w in base_w],
        }
    results["tm_gc_raw_for_plots"] = tm_raw

    out_path = ROOT / "data" / "external_compat_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
