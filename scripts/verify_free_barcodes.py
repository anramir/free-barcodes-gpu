#!/usr/bin/env python3
"""Independent exact verifier for FREE barcodes (Hawkins et al., PNAS 2018).

Implements the exact biophysical filters from hawkjo/freebarcodes/seqiters.py
and the exact FREE divergence matrix from editmeasures.pyx, plus exact
decoding-sphere collision detection (and optional --rc-safe check).
"""
import argparse
import itertools
import json
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
FREE_DIR = BASE / "data" / "free_baselines"

ALPHABET = "ACGT"
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}
CHAR_TO_BITS = {"A": 0, "T": 1, "C": 2, "G": 3}
BITS_TO_CHAR = {0: "A", 1: "T", 2: "C", 3: "G"}
# Note: in freebarcodes, bases='ACGT' maps 0,1,2,3; our internal 2-bit encoding
# can use any bijection since it's only used for exact equality/hashing.


def rc(s: str) -> str:
    return "".join(COMP[c] for c in reversed(s))


def gc_max_for_len(n: int) -> int:
    return min(range(n), key=lambda x: abs(float(x) / n - 0.6))


def encode_seq(s: str) -> int:
    v = 0
    for ch in s:
        v = (v << 2) | CHAR_TO_BITS[ch]
    return v


def free_divergence(s1: str, s2: str) -> int:
    """Exact copy of free_divergence from hawkjo/freebarcodes/editmeasures.pyx."""
    assert len(s1) == len(s2)
    n = len(s1) + 1
    M = [[0] * n for _ in range(n)]
    for i in range(n):
        M[0][i] = i
        M[i][0] = i
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            diag = M[i - 1][j - 1] + (0 if s1[i - 1] == s2[j - 1] else 1)
            M[i][j] = min(diag, M[i - 1][j] + 1, M[i][j - 1] + 1)
    for i in range(1, n - 1):
        diag = M[n - 2][i - 1] + (0 if s1[n - 2] == s2[i - 1] else 1)
        M[n - 1][i] = min(diag, M[n - 2][i] + 1, M[n - 1][i - 1])
    for i in range(1, n - 1):
        diag = M[i - 1][n - 2] + (0 if s1[i - 1] == s2[n - 2] else 1)
        M[i][n - 1] = min(diag, M[i - 1][n - 1], M[i][n - 2] + 1)
    diag = M[n - 2][n - 2] + (0 if s1[n - 2] == s2[n - 2] else 1)
    M[n - 1][n - 1] = min(diag, M[n - 2][n - 1], M[n - 1][n - 2])
    return M[n - 1][n - 1]


def levenshtein(s1: str, s2: str) -> int:
    n = len(s1)
    prev = list(range(len(s2) + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * len(s2)
        c1 = s1[i - 1]
        for j in range(1, len(s2) + 1):
            cost = 0 if c1 == s2[j - 1] else 1
            cur[j] = min(prev[j - 1] + cost, prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev[-1]


def check_biophysical(s: str, n: int, gc_max: int):
    """Exact biophysical predicate matching hawkjo/freebarcodes/seqiters.py."""
    if len(s) != n or any(ch not in ALPHABET for ch in s):
        return False, "bad_format"
    gc = sum(1 for ch in s if ch in ("C", "G"))
    at = n - gc
    if gc > gc_max or at > gc_max:
        return False, f"gc_at_bounds (GC={gc}, AT={at}, max={gc_max})"
    # Exact prefix check from seqiters.py:
    # At step adding s[pos] given prev_seq = s[:pos] (for pos >= 2):
    # - if prev_seq[-2] == prev_seq[-1]: forbid prev_seq[-1] (no triplets),
    #   and if prev_seq[-1] == 'G': forbid 'C' (no GGC).
    # - for i in range(len(prev_seq)-4):
    #     if rc(prev_seq[i+1:i+3]) == prev_seq[-2:]:
    #         forbid rc(prev_seq[i])
    #   Note: when adding s[pos] = next_base, prev_seq[-2:] + next_base == s[pos-2:pos+1],
    #   and rc(prev_seq[i:i+3]) == rc(s[i:i+3])!
    #   And i runs from 0 to pos - 5 inclusive, meaning gap between end of [i:i+3] and start of [pos-2:pos+1]
    #   is (pos - 2) - (i + 3) = pos - i - 5 >= 0 (no 3bp internal RC hairpins with gap >= 0, wait:
    #   i = pos - 5 means [pos-5:pos-2] and [pos-2:pos+1], adjacent 3-mer RC!).
    for pos in range(2, n):
        a, b, c = s[pos - 2], s[pos - 1], s[pos]
        if a == b:
            if c == b:
                return False, f"homopolymer_triplet at {pos-2}: {a}{b}{c}"
            if b == "G" and c == "C":
                return False, f"GGC_motif at {pos-2}"
        # Hairpin check: i in range(pos - 4) => i <= pos - 5
        for i in range(pos - 4):
            if rc(s[i + 1 : i + 3]) == s[pos - 2 : pos] and s[pos] == COMP[s[i]]:
                return False, f"hairpin_rc3 at ({i},{pos-2}): {s[i:i+3]} vs {s[pos-2:pos+1]}"
    return True, "ok"


def count_valid_universe_fast(n: int) -> int:
    """Count exact size of biophysical universe U(n) matching seqiters.py."""
    gc_max = gc_max_for_len(n)
    total = 0

    def rec(prev_seq: str, at: int, gc: int):
        nonlocal total
        bad = set()
        if prev_seq[-2] == prev_seq[-1]:
            bad.add(prev_seq[-1])
            if prev_seq[-1] == "G":
                bad.add("C")
        if at == gc_max:
            bad.add("A")
            bad.add("T")
        elif gc == gc_max:
            bad.add("C")
            bad.add("G")
        for i in range(len(prev_seq) - 4):
            if rc(prev_seq[i + 1 : i + 3]) == prev_seq[-2:]:
                bad.add(COMP[prev_seq[i]])
        if len(prev_seq) + 1 == n:
            for ch in ALPHABET:
                if ch not in bad:
                    total += 1
        else:
            for ch in ALPHABET:
                if ch not in bad:
                    if ch in ("A", "T"):
                        rec(prev_seq + ch, at + 1, gc)
                    else:
                        rec(prev_seq + ch, at, gc + 1)

    for b1 in ALPHABET:
        for b2 in ALPHABET:
            at = (b1 in "AT") + (b2 in "AT")
            gc = 2 - at
            rec(b1 + b2, at, gc)
    return total


def free_decode_sphere(center: str, max_err: int) -> set:
    """Exact decode sphere S_FREE(center, max_err): all equal-length DNA strings w
    with free_divergence(center, w) <= max_err.

    Generated by exact BFS over 1-step edit operations (sub, del+fill, ins+trunc)
    using exact prefix-length state (seq_str, err_used) — guaranteed complete!
    """
    n = len(center)
    # Wait: the simplest provably exact generation follows DP / edit graph:
    # A word w has free_divergence(center, w) <= e iff there is a sequence of
    # <= e edits transforming center[:L1] into w[:L2] for some L1, L2 where
    # either L1 == n (and remaining n-L2 chars of w are arbitrary) or
    # L2 == n (and remaining n-L1 chars of center are deleted free!).
    # Equivalently, run DFS/BFS from state (i, prefix_w, cost) where:
    #   - i in [0, n] is position in center
    #   - len(prefix_w) in [0, n]
    #   - transitions:
    #       match (i<n, j<n, cost+0): emit center[i], i+1
    #       sub   (i<n, j<n, cost+1): emit b != center[i], i+1
    #       del   (i<n, j<n, cost+1): emit nothing, i+1
    #       ins   (i<=n, j<n, cost+1): emit b, i
    #   - accepting:
    #       when i == n: fill remaining (n - j) positions with ANY bases (free along last row)
    #       when j == n: stop immediately (free deletion of remaining center[i:] along last col)
    #
    # Note: memoizing (i, w_int, len_w) -> min_cost or tracking best cost avoids explosion.
    # For n <= 12, e <= 2 this is super fast!
    result = set()
    # Best cost already explored for (i, prefix_str)
    # Actually faster: use (i, len_w, prefix_int) -> best_cost via bucketed BFS (cost = 0..e)
    buckets = [set() for _ in range(max_err + 1)]
    seen = {}  # (i, len_w, pref_int) -> min_cost

    def push(cost, i, lw, pref):
        if cost > max_err:
            return
        if lw == n:
            result.add(pref)
            return
        if i == n:
            # Fill remaining (n - lw) bases freely
            rem = n - lw
            base = pref << (2 * rem)
            for suf in range(1 << (2 * rem)):
                result.add(base | suf)
            return
        key = (i, lw, pref)
        prev = seen.get(key)
        if prev is not None and prev <= cost:
            return
        seen[key] = cost
        buckets[cost].add(key)

    c_bits = [CHAR_TO_BITS[ch] for ch in center]
    push(0, 0, 0, 0)
    for cost in range(max_err + 1):
        # Process bucket carefully because match stays at same cost
        while buckets[cost]:
            i, lw, pref = buckets[cost].pop()
            if seen[(i, lw, pref)] < cost:
                continue
            cb = c_bits[i]
            # 1. Match (cost + 0)
            push(cost, i + 1, lw + 1, (pref << 2) | cb)
            if cost < max_err:
                # 2. Deletion of center[i] (cost + 1)
                push(cost + 1, i + 1, lw, pref)
                # 3. Substitution (cost + 1)
                for b in range(4):
                    if b != cb:
                        push(cost + 1, i + 1, lw + 1, (pref << 2) | b)
                    # 4. Insertion before center[i] (cost + 1)
                    push(cost + 1, i, lw + 1, (pref << 2) | b)
    return result


def verify_free_barcodes(words, n: int, e: int, rc_safe: bool = False, compute_stats: bool = False):
    """Exact verification of a FREE barcode set."""
    errors = []
    gc_max = gc_max_for_len(n)
    dup_count = len(words) - len(set(words))
    if dup_count:
        errors.append(f"Duplicates: {dup_count}")

    bio_fail = 0
    for idx, w in enumerate(words):
        ok, reason = check_biophysical(w, n, gc_max)
        if not ok:
            bio_fail += 1
            if len(errors) < 10:
                errors.append(f"Biophysical fail at {idx} ({w}): {reason}")

    # Check exact disjointness of decode spheres S_FREE(b, e)
    owners = {}  # encoded_w -> (idx, is_rc)
    collisions = 0
    total_sphere_words = 0

    for idx, w in enumerate(words):
        sp = free_decode_sphere(w, e)
        total_sphere_words += len(sp)
        for v in sp:
            prev = owners.get(v)
            if prev is not None:
                collisions += 1
                if len(errors) < 10:
                    errors.append(
                        f"Sphere collision between idx {idx} ({w}) and idx {prev[0]} (rc={prev[1]})"
                    )
            else:
                owners[v] = (idx, False)

        if rc_safe:
            wr = rc(w)
            sp_r = free_decode_sphere(wr, e)
            for v in sp_r:
                prev = owners.get(v)
                if prev is not None:
                    collisions += 1
                    if len(errors) < 10:
                        errors.append(
                            f"RC-sphere collision between rc(idx {idx}={wr}) and idx {prev[0]} (rc={prev[1]})"
                        )
                else:
                    owners[v] = (idx, True)

    min_fd = None
    min_lev = None
    if compute_stats and len(words) <= 600 and len(words) > 1:
        min_fd = n + 1
        min_lev = n + 1
        for i in range(len(words)):
            wi = words[i]
            for j in range(i + 1, len(words)):
                fd = free_divergence(wi, words[j])
                if fd < min_fd:
                    min_fd = fd
                lv = levenshtein(wi, words[j])
                if lv < min_lev:
                    min_lev = lv

    ok = dup_count == 0 and bio_fail == 0 and collisions == 0 and len(words) > 0
    return ok, {
        "ok": ok,
        "n": n,
        "e": e,
        "gc_max": gc_max,
        "rc_safe": rc_safe,
        "size": len(words),
        "duplicates": dup_count,
        "biophysical_failures": bio_fail,
        "sphere_collisions": collisions,
        "avg_sphere_size": round(total_sphere_words / max(1, len(words)), 2),
        "min_free_divergence": min_fd,
        "min_levenshtein": min_lev,
        "errors": errors,
    }


def run_selftest() -> int:
    print("=== 1. Exact equivalence: free_decode_sphere vs DP free_divergence_matrix (n=6, e=2) ===")
    test_word = "ACGCTA"
    sp = free_decode_sphere(test_word, 2)
    dp_set = set()
    for tup in itertools.product(ALPHABET, repeat=6):
        s = "".join(tup)
        if free_divergence(test_word, s) <= 2:
            dp_set.add(encode_seq(s))
    assert sp == dp_set, f"Sphere mismatch! len(sp)={len(sp)} vs len(dp)={len(dp_set)}"
    print(f"  PASS: exact match on all {1<<12} strings of length 6 (|S_FREE(e=2)| = {len(sp)})")

    print("=== 2. Exact equivalence for n=7, e=1 ===")
    test_word7 = "TAGCGAT"
    sp7 = free_decode_sphere(test_word7, 1)
    dp7 = set()
    for tup in itertools.product(ALPHABET, repeat=7):
        s = "".join(tup)
        if free_divergence(test_word7, s) <= 1:
            dp7.add(encode_seq(s))
    assert sp7 == dp7, f"Sphere mismatch n=7! {len(sp7)} vs {len(dp7)}"
    print(f"  PASS: exact match on all {1<<14} strings of length 7 (|S_FREE(e=1)| = {len(sp7)})")

    print("=== 3. Biophysical universe sizes U(n) ===")
    for n in (8, 9, 10):
        cnt = count_valid_universe_fast(n)
        print(f"  U(n={n}, gc_max={gc_max_for_len(n)}) = {cnt}", flush=True)

    print("=== 4. Verifying all 8 official freebarcodes baselines ===")
    expected = {
        "barcodes8-1.txt": 213,
        "barcodes8-2.txt": 7,
        "barcodes9-1.txt": 554,
        "barcodes9-2.txt": 12,
        "barcodes10-1.txt": 1903,
        "barcodes10-2.txt": 31,
        "barcodes11-2.txt": 75,
        "barcodes12-2.txt": 179,
    }
    failures = 0
    for fname, exp_cnt in expected.items():
        m = re.match(r"barcodes(\d+)-(\d+)\.txt$", fname)
        n, e = int(m.group(1)), int(m.group(2))
        words = [l.strip() for l in (FREE_DIR / fname).read_text().splitlines() if l.strip()]
        ok, rep = verify_free_barcodes(words, n, e, rc_safe=False, compute_stats=(len(words) <= 250))
        if not ok or len(words) != exp_cnt:
            print(f"  FAIL {fname}: expected={exp_cnt} got={len(words)} rep={rep}", flush=True)
            failures += 1
        else:
            print(
                f"  PASS {fname:17s} size={rep['size']:4d} avg|S|={rep['avg_sphere_size']:7.1f} "
                f"min_fd={rep['min_free_divergence']} min_lev={rep['min_levenshtein']}",
                flush=True,
            )

    print("=== 5. Negative tests (must all be REJECTED) ===")
    base8 = [l.strip() for l in (FREE_DIR / "barcodes8-2.txt").read_text().splitlines() if l.strip()]
    # Bad homopolymer
    ok1, _ = verify_free_barcodes(["AAACGCTA"], 8, 2)
    assert not ok1, "Homopolymer not rejected!"
    # Bad GGC motif
    ok2, _ = verify_free_barcodes(["AAGGCTAT"], 8, 2)
    assert not ok2, "GGC motif not rejected!"
    # Bad GC balance (6 GC out of 8 > gc_max=5)
    ok3, _ = verify_free_barcodes(["GCGCGCAT"], 8, 2)
    assert not ok3, "GC bound not rejected!"
    # Bad hairpin (RC of 3-mer inside 8-mer: ACG...CGT)
    ok4, _ = verify_free_barcodes(["ACGTACGT"], 8, 2)
    assert not ok4, "Hairpin not rejected!"
    # Sphere collision (two words differing by 1 sub)
    ok5, _ = verify_free_barcodes([base8[0], base8[0][:-1] + ("G" if base8[0][-1] != "G" else "T")], 8, 2)
    assert not ok5, "Sphere collision not rejected!"
    print("  All 5 negative tests properly rejected.")

    print(f"=== SELFTEST RESULT: {failures} failures ===")
    return 1 if failures else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", type=str)
    ap.add_argument("--txt", type=str)
    ap.add_argument("--n", type=int)
    ap.add_argument("--e", type=int)
    ap.add_argument("--rc-safe", action="store_true")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(run_selftest())

    if args.json:
        obj = json.loads(Path(args.json).read_text(encoding="utf-8"))
        words = obj.get("words") or obj.get("barcodes")
        ok, rep = verify_free_barcodes(
            words, int(obj["n"]), int(obj["e"]), rc_safe=bool(obj.get("rc_safe", False)), compute_stats=args.stats
        )
        print(json.dumps(rep, indent=2))
        sys.exit(0 if ok else 1)

    if args.txt:
        if not (args.n and args.e):
            ap.error("--txt requires --n and --e")
        words = [l.strip().upper() for l in Path(args.txt).read_text().splitlines() if l.strip()]
        ok, rep = verify_free_barcodes(words, args.n, args.e, rc_safe=args.rc_safe, compute_stats=args.stats)
        print(json.dumps(rep, indent=2))
        sys.exit(0 if ok else 1)

    ap.print_help()


if __name__ == "__main__":
    main()
