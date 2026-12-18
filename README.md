# free-barcodes-gpu

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25399067.svg)](https://doi.org/10.5281/zenodo.25399067)

**Volume-Aware GPU Set-Packing for Indel-Correcting and Bidirectional Nanopore DNA Sequencing Barcodes**

Author: **Andrés Ramírez Martín** (Independent Researcher, Spain — `andresrm88@gmail.com`)

Improved, drop-in compatible FREE error-correcting DNA sequencing barcode catalogs exceeding the published lexicographic greedy baselines of Hawkins *et al.* (*PNAS*, 2018) across all six tested regimes ($n \in \{8,9,10\}$, $e \in \{1,2\}$) by **+3.2% to +28.6%**, plus **six bidirectional reverse-complement-safe (RC-safe) catalogs** tailored for orientation-agnostic Nanopore workflows.

All 12 catalogs are verified against exact biophysical filters, exact decoding-sphere disjointness (0 collisions), upstream `hawkjo/freebarcodes` semantics, SantaLucia (1998) nearest-neighbor melting temperature ($T_m$), and 100,000-read Monte Carlo decoding simulations.

---

## Summary of Catalogs (`catalogs/`)

### Standard Indel-Correcting Catalogs (drop-in vs. Hawkins *et al.*, *PNAS* 2018)

| Length `n` | Max edits `e` | *PNAS* 2018 (`M`) | **This work (`M`)** | Gain | Mean `\|S_FREE\|` (Base → Ours) | Files |
| :---: | :---: | ---: | ---: | ---: | :---: | :--- |
| 8 | 2 | 7 | **9** | **+28.6%** | 1178.1 → 1199.2 | `catalogs/free_n8_e2_M9.{fasta,tsv}` |
| 9 | 2 | 12 | **15** | **+25.0%** | 1744.2 → 1676.1 | `catalogs/free_n9_e2_M15.{fasta,tsv}` |
| 10 | 2 | 31 | **32** | **+3.2%** | 2268.7 → 2159.6 | `catalogs/free_n10_e2_M32.{fasta,tsv}` |
| 8 | 1 | 213 | **243** | **+14.1%** | 65.5 → 64.5 | `catalogs/free_n8_e1_M243.{fasta,tsv}` |
| 9 | 1 | 554 | **625** | **+12.8%** | 75.0 → 74.0 | `catalogs/free_n9_e1_M625.{fasta,tsv}` |
| 10 | 1 | 1903 | **2023** | **+6.3%** | 84.2 → 83.3 | `catalogs/free_n10_e1_M2023.{fasta,tsv}` |

*Note on scaling:* The CPU-only on-the-fly fallback for `(n=11, e=2)` and `(n=12, e=2)` did not surpass the *PNAS* 2018 baselines (`58 vs. 75` and `122 vs. 179`); see Section 5 of `paper/manuscript.pdf`.

### Bidirectional RC-Safe Catalogs (for Nanopore / orientation-agnostic reads)

| Length `n` | Max edits `e` | **Catalog size `M`** | Mean `\|S_FREE\|` | Files |
| :---: | :---: | ---: | ---: | :--- |
| 8 | 1 | **86** | 64.8 | `catalogs/free_n8_e1_RC_M86.{fasta,tsv}` |
| 10 | 1 | **700** | 83.5 | `catalogs/free_n10_e1_RC_M700.{fasta,tsv}` |
| 8 | 2 | **3** | 1141.3 | `catalogs/free_n8_e2_RC_M3.{fasta,tsv}` |
| 9 | 2 | **6** | 1570.8 | `catalogs/free_n9_e2_RC_M6.{fasta,tsv}` |
| 10 | 2 | **11** | 2264.2 | `catalogs/free_n10_e2_RC_M11.{fasta,tsv}` |
| 12 | 2 | **42** | 3573.9 | `catalogs/free_n12_e2_RC_M42.{fasta,tsv}` |

---

## 1-Command Verification & Reproduction

```bash
# 1. Exact verifier selftest (includes all 8 PNAS 2018 baselines + negative tests)
python3 scripts/verify_free_barcodes.py --selftest

# 2. Validate a single catalog directly
python3 scripts/verify_free_barcodes.py --json records_free/free_n10_e2_M32.json --stats

# 3. Full external compatibility (free_divergence DP prefix-ID + SantaLucia 1998 Tm)
python3 scripts/verify_external_compat.py

# 4. Regenerate all 4 manuscript figures (requires numpy, matplotlib)
python3 scripts/make_pub_figures.py

# 5. Build the CUDA GPU set-packing solver (requires CUDA Toolkit)
make build
./solver_free_gpu --selftest

# 6. Compile the manuscript PDF (requires tectonic)
make paper
```

---

## Repository Layout

- `catalogs/` — 12 ready-to-use barcode dictionaries in `.fasta` and `.tsv` (24 files)
- `records_free/` — Verified JSON witness files for all 12 catalogs
- `src/solver_free_gpu.cu` — Multi-island CUDA set-packing solver (CSR spheres + 1-for-2 upgrades + ruin-and-recreate)
- `scripts/verify_free_barcodes.py` — Independent exact biophysical & decoding-sphere verifier
- `scripts/verify_external_compat.py` — DP `prefix_identification` drop-in test & SantaLucia (1998) $T_m$ analysis
- `scripts/make_pub_figures.py` — Publication figure generator
- `data/free_baselines/` — Official Hawkins *et al.* (*PNAS*, 2018) reference baselines (from `hawkjo/freebarcodes`)
- `data/analysis_results.json`, `data/external_compat_results.json` — Verified simulation and validation outputs
- `paper/` — Standalone preprint (`manuscript.tex`, `manuscript.pdf`, `figures/`)

## Citation

See `CITATION.cff`. Preprint: *Volume-Aware GPU Set-Packing for Indel-Correcting and Bidirectional Nanopore DNA Sequencing Barcodes*, Andrés Ramírez Martín (2026).

## License

- **Code** (`src/*.cu`, `scripts/*.py`, `Makefile`): [Apache License 2.0](LICENSE)
- **Catalogs, data, figures, and manuscript**: [CC BY 4.0](LICENSE-DATA-CC-BY-4.0.txt)
- Baseline files in `data/free_baselines/` are sourced from [`hawkjo/freebarcodes`](https://github.com/hawkjo/freebarcodes) (Hawkins *et al.*, *PNAS* 2018) strictly for benchmarking.
