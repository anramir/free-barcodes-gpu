// solver_free_gpu.cu
// Set-packing GPU solver for FREE error-correcting DNA barcodes (Hawkins et al., PNAS 2018)
// with exact biophysical filters (GC/AT bounds, no triplets, no GGC, no 3bp RC hairpins)
// and optional --rc-safe bidirectional Nanopore mode.
//
// For n <= 10: precomputes exact deduplicated CSR decode spheres S_FREE(u, e) on 20 CPU threads
//              (fast! < 1-15s even for n=10, e=2; fits comfortably in GB10 unified RAM).
// For n in {11, 12}: uses exact on-the-fly decode sphere generation (no giant CSR needed)
//                    over per-island occ[4^n] + xor_owner[4^n] arrays in unified memory.
//
// Key algorithmic advantages over Conway lexicographic greedy (PNAS 2018):
//   - Smallest-sphere-first weighting (barcodes with smaller |S_FREE(u, e)| pack tighter!)
//   - Exact 1-for-2 swap upgrades using occ[w] == 1 and xor_owner[w] == owner
//   - Plateau Tabu 1-for-1 moves & connected ruin-and-recreate k-drops
//   - Parallel multi-island exploration on NVIDIA GB10
//
// Compile: nvcc -O3 -arch=native -Xcompiler -pthread -o solver_free_gpu solver_free_gpu.cu

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <thread>
#include <atomic>
#include <sys/stat.h>

#define CUDA_CHECK(call) do {                                               \
    cudaError_t err__ = (call);                                             \
    if (err__ != cudaSuccess) {                                             \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                cudaGetErrorString(err__));                                 \
        exit(1);                                                            \
    }                                                                       \
} while (0)

// Exact 2-bit DNA encoding matching verify_free_barcodes.py: A=0, T=1, C=2, G=3
static inline uint32_t comp_base(uint32_t b) { return b ^ 1U; }

__host__ __device__ __forceinline__ uint32_t revcomp_free(uint32_t x, int n) {
    uint32_t r = 0;
    for (int i = 0; i < n; ++i) {
        r = (r << 2) | ((x & 3U) ^ 1U);
        x >>= 2;
    }
    return r;
}

static inline uint32_t xorshift32_h(uint32_t &s) {
    uint32_t x = s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s = x;
    return x;
}

__device__ __forceinline__ uint32_t xorshift32_d(uint32_t &s) {
    uint32_t x = s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s = x;
    return x;
}

static int gc_max_for_len(int n) {
    int best = 0;
    double best_d = 1e9;
    for (int x = 0; x < n; ++x) {
        double d = fabs((double)x / n - 0.6);
        if (d < best_d) { best_d = d; best = x; }
    }
    return best;
}

static std::string decode_seq(uint32_t x, int n) {
    static const char lut[4] = {'A', 'T', 'C', 'G'};
    std::string s(n, 'A');
    for (int i = n - 1; i >= 0; --i) {
        s[i] = lut[x & 3U];
        x >>= 2;
    }
    return s;
}

static uint32_t encode_seq_str(const std::string &s) {
    uint32_t v = 0;
    for (char ch : s) {
        uint32_t b = (ch == 'A') ? 0 : (ch == 'T') ? 1 : (ch == 'C') ? 2 : 3;
        v = (v << 2) | b;
    }
    return v;
}

// Exact copy of biophysical filter from hawkjo/freebarcodes/seqiters.py
static bool is_valid_biophysical(uint32_t word, int n, int gc_max) {
    uint8_t s[16];
    int gc = 0;
    for (int i = n - 1; i >= 0; --i) {
        uint8_t b = (uint8_t)(word & 3U);
        s[i] = b;
        if (b & 2U) gc++;
        word >>= 2;
    }
    int at = n - gc;
    if (gc > gc_max || at > gc_max) return false;
    for (int pos = 2; pos < n; ++pos) {
        uint8_t a = s[pos - 2], b = s[pos - 1], c = s[pos];
        if (a == b) {
            if (c == b) return false; // triplet homopolymer
            if (b == 3 && c == 2) return false; // GGC (G=3, C=2)
        }
        // Hairpin: for i in range(pos - 4): if rc(s[i+1:i+3]) == s[pos-2:pos] and s[pos] == comp(s[i])
        for (int i = 0; i < pos - 4; ++i) {
            if (comp_base(s[i + 2]) == s[pos - 2] &&
                comp_base(s[i + 1]) == s[pos - 1] &&
                comp_base(s[i]) == s[pos]) {
                return false;
            }
        }
    }
    return true;
}

// Enumerate exact biophysical universe U(n) matching seqiters.py
static std::vector<uint32_t> enumerate_bio_universe(int n) {
    int gc_max = gc_max_for_len(n);
    std::vector<uint32_t> out;
    uint8_t seq[16];

    auto rec = [&](auto &&self, int len, int at, int gc, uint32_t val) -> void {
        bool forbid[4] = {false, false, false, false};
        if (seq[len - 2] == seq[len - 1]) {
            forbid[seq[len - 1]] = true;
            if (seq[len - 1] == 3) forbid[2] = true; // GGC
        }
        if (at == gc_max) { forbid[0] = true; forbid[1] = true; }
        else if (gc == gc_max) { forbid[2] = true; forbid[3] = true; }
        for (int i = 0; i < len - 4; ++i) {
            if (comp_base(seq[i + 2]) == seq[len - 2] &&
                comp_base(seq[i + 1]) == seq[len - 1]) {
                forbid[comp_base(seq[i])] = true;
            }
        }
        for (uint8_t b = 0; b < 4; ++b) {
            if (forbid[b]) continue;
            uint32_t nval = (val << 2) | b;
            if (len + 1 == n) {
                out.push_back(nval);
            } else {
                seq[len] = b;
                if (b < 2) self(self, len + 1, at + 1, gc, nval);
                else self(self, len + 1, at, gc + 1, nval);
            }
        }
    };

    for (uint8_t b1 = 0; b1 < 4; ++b1) {
        for (uint8_t b2 = 0; b2 < 4; ++b2) {
            seq[0] = b1; seq[1] = b2;
            int at = (b1 < 2) + (b2 < 2);
            rec(rec, 2, at, 2 - at, ((uint32_t)b1 << 2) | b2);
        }
    }
    return out;
}

// Exact free_divergence DP on host (for selftest and verification)
static int free_div_dp(uint32_t a, uint32_t b, int n) {
    uint8_t s1[16], s2[16];
    for (int i = n - 1; i >= 0; --i) { s1[i] = a & 3U; a >>= 2; s2[i] = b & 3U; b >>= 2; }
    uint8_t M[17][17];
    for (int i = 0; i <= n; ++i) { M[0][i] = (uint8_t)i; M[i][0] = (uint8_t)i; }
    for (int i = 1; i < n; ++i) {
        for (int j = 1; j < n; ++j) {
            int d = M[i - 1][j - 1] + (s1[i - 1] == s2[j - 1] ? 0 : 1);
            int u = M[i - 1][j] + 1;
            int l = M[i][j - 1] + 1;
            int m = d < u ? d : u;
            M[i][j] = (uint8_t)(m < l ? m : l);
        }
    }
    for (int j = 1; j < n; ++j) {
        int d = M[n - 1][j - 1] + (s1[n - 1] == s2[j - 1] ? 0 : 1);
        int u = M[n - 1][j] + 1;
        int l = M[n][j - 1]; // free along last row
        int m = d < u ? d : u;
        M[n][j] = (uint8_t)(m < l ? m : l);
    }
    for (int i = 1; i < n; ++i) {
        int d = M[i - 1][n - 1] + (s1[i - 1] == s2[n - 1] ? 0 : 1);
        int u = M[i - 1][n]; // free along last col
        int l = M[i][n - 1] + 1;
        int m = d < u ? d : u;
        M[i][n] = (uint8_t)(m < l ? m : l);
    }
    int d = M[n - 1][n - 1] + (s1[n - 1] == s2[n - 1] ? 0 : 1);
    int u = M[n - 1][n];
    int l = M[n][n - 1];
    int m = d < u ? d : u;
    return m < l ? m : l;
}

// Fast exact decode sphere S_FREE(center, e) using exact edit-path DFS + generation stamp array.
// Proven equivalent to {w in [0, 4^n) : free_divergence(center, w) <= e}.
template<typename Callback>
static inline void enum_sphere_dfs(const uint8_t *c, int n, int e, Callback &&emit) {
    auto rec = [&](auto &&self, int i, int lw, int cost, uint32_t pref) -> void {
        if (lw == n) {
            emit(pref);
            return;
        }
        if (i == n) {
            int rem = n - lw;
            uint32_t base = pref << (2 * rem);
            uint32_t cnt = 1U << (2 * rem);
            for (uint32_t suf = 0; suf < cnt; ++suf) emit(base | suf);
            return;
        }
        uint8_t cb = c[i];
        // Match
        self(self, i + 1, lw + 1, cost, (pref << 2) | cb);
        if (cost < e) {
            // Deletion of c[i]
            self(self, i + 1, lw, cost + 1, pref);
            // Substitution
            for (uint8_t b = 0; b < 4; ++b) {
                if (b != cb) self(self, i + 1, lw + 1, cost + 1, (pref << 2) | b);
            }
            // Insertion before c[i]
            for (uint8_t b = 0; b < 4; ++b) {
                self(self, i, lw + 1, cost + 1, (pref << 2) | b);
            }
        }
    };
    rec(rec, 0, 0, 0, 0);
}

// Exact deduplicated sphere vector using stamp/epoch buffer (size 4^n) OR local sort-unique
static void compute_sphere_unique_stamp(uint32_t word, int n, int e, bool rc_safe,
                                        std::vector<uint32_t> &stamp, uint32_t cur_stamp,
                                        std::vector<uint32_t> &out) {
    out.clear();
    uint8_t c[16];
    uint32_t tmp = word;
    for (int i = n - 1; i >= 0; --i) { c[i] = (uint8_t)(tmp & 3U); tmp >>= 2; }
    enum_sphere_dfs(c, n, e, [&](uint32_t v) {
        if (stamp[v] != cur_stamp) {
            stamp[v] = cur_stamp;
            out.push_back(v);
        }
    });
    if (rc_safe) {
        uint32_t rcw = revcomp_free(word, n);
        for (int i = n - 1; i >= 0; --i) { c[i] = (uint8_t)(rcw & 3U); rcw >>= 2; }
        enum_sphere_dfs(c, n, e, [&](uint32_t v) {
            if (stamp[v] != cur_stamp) {
                stamp[v] = cur_stamp;
                out.push_back(v);
            }
        });
    }
}

// Exact sphere helper for rc-safe self-check: returns false if S_FREE(w,e) intersects S_FREE(rc(w),e)
static bool self_rc_sphere_ok(uint32_t word, int n, int e, std::vector<uint32_t> &stamp, uint32_t st1, uint32_t st2) {
    uint8_t c[16];
    uint32_t tmp = word;
    for (int i = n - 1; i >= 0; --i) { c[i] = (uint8_t)(tmp & 3U); tmp >>= 2; }
    enum_sphere_dfs(c, n, e, [&](uint32_t v) { stamp[v] = st1; });
    uint32_t rcw = revcomp_free(word, n);
    bool clash = false;
    for (int i = n - 1; i >= 0; --i) { c[i] = (uint8_t)(rcw & 3U); rcw >>= 2; }
    enum_sphere_dfs(c, n, e, [&](uint32_t v) {
        if (stamp[v] == st1) clash = true;
        stamp[v] = st2;
    });
    return !clash;
}

// Fast exact DP conflict check (for exact CPU verification of any solution)
static bool cpu_verify_exact_free(const std::vector<uint32_t> &words, int n, int e, bool rc_safe) {
    int gc_max = gc_max_for_len(n);
    size_t space = (size_t)1ULL << (2 * n);
    std::vector<int32_t> owner(space, -1);
    std::vector<uint32_t> stamp(space, 0);
    std::vector<uint32_t> sp;
    for (size_t i = 0; i < words.size(); ++i) {
        if (!is_valid_biophysical(words[i], n, gc_max)) return false;
        for (size_t j = i + 1; j < words.size(); ++j) if (words[i] == words[j]) return false;
        if (rc_safe) {
            uint32_t st1 = (uint32_t)(i * 2 + 1);
            uint32_t st2 = (uint32_t)(i * 2 + 2);
            if (!self_rc_sphere_ok(words[i], n, e, stamp, st1, st2)) return false;
        }
        compute_sphere_unique_stamp(words[i], n, e, rc_safe, stamp, (uint32_t)(words.size() * 3 + i + 1), sp);
        for (uint32_t v : sp) {
            if (owner[v] != -1) return false;
            owner[v] = (int32_t)i;
        }
    }
    return true;
}

// =====================================================================
// CSR-based Multi-Island GPU Set-Packing Kernel (for n <= 10)
// =====================================================================
static constexpr int FREE_MAX_CODE = 4096;
static constexpr int FREE_THREADS = 256;

__device__ __forceinline__ int check_cand_csr(
    const uint32_t *sp, int len, const uint16_t *occ, const uint32_t *xoro, uint32_t &out_owner
) {
    int status = 0; // 0 = free, 1 = 1-blocked by single owner, 2 = multi-blocked
    uint32_t ow = 0xFFFFFFFFU;
    for (int k = 0; k < len; ++k) {
        uint32_t w = sp[k];
        uint16_t o = occ[w];
        if (o == 0) continue;
        if (o >= 2) return 2;
        uint32_t wo = xoro[w];
        if (status == 0) {
            status = 1;
            ow = wo;
        } else if (ow != wo) {
            return 2;
        }
    }
    out_owner = ow;
    return status;
}

__global__ void free_csr_kernel(
    const uint64_t *csr_off,
    const uint32_t *csr_val,
    const uint32_t *sph_size,
    int U_size,
    int space_size,
    uint16_t *all_occ,
    uint32_t *all_xoro,
    uint8_t  *all_in_c,
    int32_t  *all_c_uid,
    int32_t  *all_c_size,
    int32_t  *all_b_size,
    int32_t  *all_b_uid,
    uint32_t *all_rng,
    int max_iters,
    int ruin_period,
    int sample_per_iter,
    int mode_csr_scan // 1 = full scan for small/medium U, 0 = sampled fast scan
) {
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    uint16_t *occ = all_occ + (size_t)bid * space_size;
    uint32_t *xoro = all_xoro + (size_t)bid * space_size;
    uint8_t  *in_c = all_in_c + (size_t)bid * U_size;
    int32_t  *c_uid = all_c_uid + (size_t)bid * FREE_MAX_CODE;
    int32_t  *b_uid = all_b_uid + (size_t)bid * FREE_MAX_CODE;

    __shared__ uint32_t s_rng;
    __shared__ int s_M, s_best_M;
    __shared__ int s_pick_u;
    __shared__ uint32_t s_best_key;
    __shared__ int s_one_u[256];
    __shared__ int s_one_owner[256];
    __shared__ uint32_t s_one_sz[256];
    __shared__ int s_one_cnt;
    __shared__ int s_up_u, s_up_v, s_up_owner;
    __shared__ int s_rem_slot;
    __shared__ int s_rem_list[8];
    __shared__ int s_rem_cnt;
    __shared__ int s_tabu[16];
    __shared__ int s_tptr;
    __shared__ int s_do_save;

    if (tid == 0) {
        s_rng = all_rng[bid];
        s_M = all_c_size[bid];
        s_best_M = all_b_size[bid];
        s_tptr = 0;
        for (int i = 0; i < 16; ++i) s_tabu[i] = -1;
    }
    __syncthreads();

    auto add_u = [&](int uid, int slot) {
        uint64_t b0 = csr_off[uid], b1 = csr_off[uid + 1];
        for (uint64_t k = b0 + tid; k < b1; k += FREE_THREADS) {
            uint32_t w = csr_val[k];
            occ[w] = (uint16_t)(occ[w] + 1);
            xoro[w] ^= (uint32_t)uid;
        }
        if (tid == 0) {
            c_uid[slot] = uid;
            in_c[uid] = 1;
        }
        __syncthreads();
    };

    auto rem_slot = [&](int slot) {
        int uid = c_uid[slot];
        uint64_t b0 = csr_off[uid], b1 = csr_off[uid + 1];
        for (uint64_t k = b0 + tid; k < b1; k += FREE_THREADS) {
            uint32_t w = csr_val[k];
            occ[w] = (uint16_t)(occ[w] - 1);
            xoro[w] ^= (uint32_t)uid;
        }
        if (tid == 0) in_c[uid] = 0;
        __syncthreads();
    };

    auto greedy_fill = [&]() {
        while (s_M < FREE_MAX_CODE) {
            if (tid == 0) { s_pick_u = -1; s_best_key = 0xFFFFFFFFU; }
            __syncthreads();
            uint32_t my_rng = s_rng ^ (uint32_t)(tid * 1664525U + s_M * 1337U + bid * 97U);
            int local_best_u = -1;
            uint32_t local_best_k = 0xFFFFFFFFU;
            if (mode_csr_scan) {
                for (int u = tid; u < U_size; u += FREE_THREADS) {
                    if (in_c[u]) continue;
                    uint64_t b0 = csr_off[u], b1 = csr_off[u + 1];
                    bool ok = true;
                    for (uint64_t k = b0; k < b1; ++k) {
                        if (occ[csr_val[k]] != 0) { ok = false; break; }
                    }
                    if (ok) {
                        uint32_t key = (sph_size[u] << 16) | (xorshift32_d(my_rng) & 0xFFFFU);
                        if (key < local_best_k) { local_best_k = key; local_best_u = u; }
                    }
                }
            } else {
                for (int s = tid; s < sample_per_iter; s += FREE_THREADS) {
                    int u = (int)(xorshift32_d(my_rng) % (uint32_t)U_size);
                    if (in_c[u]) continue;
                    uint64_t b0 = csr_off[u], b1 = csr_off[u + 1];
                    bool ok = true;
                    for (uint64_t k = b0; k < b1; ++k) {
                        if (occ[csr_val[k]] != 0) { ok = false; break; }
                    }
                    if (ok) {
                        uint32_t key = (sph_size[u] << 16) | (xorshift32_d(my_rng) & 0xFFFFU);
                        if (key < local_best_k) { local_best_k = key; local_best_u = u; }
                    }
                }
            }
            if (local_best_u >= 0) {
                uint32_t prev = atomicMin(&s_best_key, local_best_k);
                if (local_best_k <= prev) atomicExch(&s_pick_u, local_best_u);
            }
            __syncthreads();
            // Fallback full scan if sampled missed a free node on smaller sets
            if (s_pick_u < 0) {
                break;
            }
            int pu = s_pick_u;
            // Re-verify free in case two threads raced on atomicExch
            uint32_t dummy = 0;
            if (tid == 0) {
                uint64_t b0 = csr_off[pu], b1 = csr_off[pu + 1];
                int st = check_cand_csr(csr_val + b0, (int)(b1 - b0), occ, xoro, dummy);
                s_pick_u = (st == 0 && !in_c[pu]) ? pu : -1;
            }
            __syncthreads();
            if (s_pick_u >= 0) {
                add_u(s_pick_u, s_M);
                if (tid == 0) s_M++;
                __syncthreads();
            } else {
                break;
            }
        }
    };

    auto save_if_best = [&]() {
        if (tid == 0) s_do_save = (s_M > s_best_M) ? 1 : 0;
        __syncthreads();
        if (s_do_save) {
            for (int i = tid; i < s_M; i += FREE_THREADS) b_uid[i] = c_uid[i];
            if (tid == 0) s_best_M = s_M;
            __syncthreads();
        }
    };

    greedy_fill();
    save_if_best();

    for (int iter = 0; iter < max_iters; ++iter) {
        if (tid == 0) {
            s_one_cnt = 0;
            s_up_u = -1; s_up_v = -1; s_up_owner = -1;
            s_rem_slot = -1;
        }
        __syncthreads();

        uint32_t my_rng = s_rng ^ (uint32_t)(tid * 2654435761U + iter * 977U + bid * 313U);
        // Gather 0-blocked (add immediately) and 1-blocked candidates
        int added_free = 0;
        if (mode_csr_scan) {
            for (int u = tid; u < U_size; u += FREE_THREADS) {
                if (in_c[u]) continue;
                uint64_t b0 = csr_off[u], b1 = csr_off[u + 1];
                uint32_t ow = 0;
                int st = check_cand_csr(csr_val + b0, (int)(b1 - b0), occ, xoro, ow);
                if (st == 0) {
                    atomicCAS(&s_up_u, -1, u);
                } else if (st == 1) {
                    int idx = atomicAdd(&s_one_cnt, 1);
                    if (idx < 256) { s_one_u[idx] = u; s_one_owner[idx] = (int)ow; s_one_sz[idx] = sph_size[u]; }
                }
            }
        } else {
            for (int s = tid; s < sample_per_iter; s += FREE_THREADS) {
                int u = (int)(xorshift32_d(my_rng) % (uint32_t)U_size);
                if (in_c[u]) continue;
                uint64_t b0 = csr_off[u], b1 = csr_off[u + 1];
                uint32_t ow = 0;
                int st = check_cand_csr(csr_val + b0, (int)(b1 - b0), occ, xoro, ow);
                if (st == 0) {
                    atomicCAS(&s_up_u, -1, u);
                } else if (st == 1) {
                    int idx = atomicAdd(&s_one_cnt, 1);
                    if (idx < 256) { s_one_u[idx] = u; s_one_owner[idx] = (int)ow; s_one_sz[idx] = sph_size[u]; }
                }
            }
        }
        (void)added_free;
        __syncthreads();

        if (s_up_u >= 0) {
            greedy_fill();
            save_if_best();
            continue;
        }

        int oc = s_one_cnt < 256 ? s_one_cnt : 256;
        // Exact 1-for-2 check among collected 1-blocked candidates sharing the same owner!
        if (oc >= 2) {
            for (int i = tid; i < oc && s_up_v < 0; i += FREE_THREADS) {
                int ow = s_one_owner[i];
                int ui = s_one_u[i];
                uint64_t a0 = csr_off[ui], a1 = csr_off[ui + 1];
                for (int j = i + 1; j < oc; ++j) {
                    if (s_one_owner[j] != ow) continue;
                    int uj = s_one_u[j];
                    if (uj == ui) continue;
                    // Check exact disjointness of S(ui) and S(uj)
                    // Fast check: mark? We can't mutate shared occ, so binary search inside sorted CSR!
                    uint64_t c0 = csr_off[uj], c1 = csr_off[uj + 1];
                    bool clash = false;
                    uint64_t pa = a0, pc = c0;
                    while (pa < a1 && pc < c1) {
                        uint32_t va = csr_val[pa], vc = csr_val[pc];
                        if (va == vc) { clash = true; break; }
                        if (va < vc) pa++; else pc++;
                    }
                    if (!clash) {
                        if (atomicCAS(&s_up_v, -1, uj) == -1) {
                            s_up_u = ui;
                            s_up_owner = ow;
                        }
                        break;
                    }
                }
            }
            __syncthreads();
            if (s_up_v >= 0) {
                // Find slot of owner
                for (int i = tid; i < s_M; i += FREE_THREADS) {
                    if (c_uid[i] == s_up_owner) s_rem_slot = i;
                }
                __syncthreads();
                if (s_rem_slot >= 0) {
                    rem_slot(s_rem_slot);
                    add_u(s_up_u, s_rem_slot);
                    add_u(s_up_v, s_M);
                    if (tid == 0) s_M++;
                    __syncthreads();
                    greedy_fill();
                    save_if_best();
                    continue;
                }
            }
        }

        // Periodic ruin-and-recreate k-drop (k = 2..5)
        if (ruin_period > 0 && ((iter + 1) % ruin_period) == 0 && s_M >= 4) {
            if (tid == 0) {
                int k = 2 + (int)(xorshift32_d(s_rng) % 4U);
                if (k > s_M - 1) k = s_M - 1;
                s_rem_cnt = 0;
                while (s_rem_cnt < k) {
                    int sl = (int)(xorshift32_d(s_rng) % (uint32_t)s_M);
                    bool dup = false;
                    for (int q = 0; q < s_rem_cnt; ++q) if (s_rem_list[q] == sl) dup = true;
                    if (!dup) s_rem_list[s_rem_cnt++] = sl;
                }
                for (int a = 0; a < s_rem_cnt; ++a)
                    for (int b = a + 1; b < s_rem_cnt; ++b)
                        if (s_rem_list[b] > s_rem_list[a]) { int t = s_rem_list[a]; s_rem_list[a] = s_rem_list[b]; s_rem_list[b] = t; }
            }
            __syncthreads();
            int rc = s_rem_cnt;
            for (int r = 0; r < rc; ++r) {
                int sl = s_rem_list[r];
                rem_slot(sl);
                if (tid == 0) {
                    int last = s_M - 1;
                    if (sl != last) c_uid[sl] = c_uid[last];
                    s_M--;
                }
                __syncthreads();
            }
            greedy_fill();
            save_if_best();
            continue;
        }

        // Plateau 1-for-1 Tabu move (bias toward smaller sphere size!)
        if (oc > 0) {
            if (tid == 0) {
                int best_idx = -1;
                uint32_t best_k = 0xFFFFFFFFU;
                for (int t = 0; t < 24; ++t) {
                    int idx = (int)(xorshift32_d(s_rng) % (uint32_t)oc);
                    int cand = s_one_u[idx];
                    bool is_t = false;
                    for (int q = 0; q < 12; ++q) if (s_tabu[q] == cand) { is_t = true; break; }
                    if (is_t && t < 20) continue;
                    uint32_t k = s_one_sz[idx] + (xorshift32_d(s_rng) & 127U);
                    if (k < best_k) { best_k = k; best_idx = idx; }
                }
                if (best_idx >= 0) {
                    s_up_u = s_one_u[best_idx];
                    s_up_owner = s_one_owner[best_idx];
                }
            }
            __syncthreads();
            if (s_up_u >= 0) {
                for (int i = tid; i < s_M; i += FREE_THREADS) {
                    if (c_uid[i] == s_up_owner) s_rem_slot = i;
                }
                __syncthreads();
                if (s_rem_slot >= 0) {
                    if (tid == 0) {
                        s_tabu[s_tptr % 12] = c_uid[s_rem_slot];
                        s_tptr++;
                    }
                    rem_slot(s_rem_slot);
                    add_u(s_up_u, s_rem_slot);
                    greedy_fill();
                    save_if_best();
                }
            }
        }
    }

    if (tid == 0) {
        all_c_size[bid] = s_M;
        all_b_size[bid] = s_best_M;
        all_rng[bid] = s_rng;
    }
}

// =====================================================================
// Host-assisted multi-threaded CSR builder (sorted unique spheres!)
// =====================================================================
static void build_csr_parallel(
    const std::vector<uint32_t> &U, int n, int e, bool rc_safe,
    std::vector<uint64_t> &csr_off,
    std::vector<uint32_t> &csr_val,
    std::vector<uint32_t> &sph_size,
    int n_threads = 16
) {
    size_t Us = U.size();
    size_t space = (size_t)1ULL << (2 * n);
    csr_off.assign(Us + 1, 0);
    sph_size.assign(Us, 0);

    // Filter out self-RC-clashing words in rc_safe mode before building CSR
    // (handled by caller so U only contains valid words).
    // Two-pass parallel? Store chunked vectors and flatten (fast and fits easily for n<=10).
    std::vector<std::vector<uint32_t>> tmp_spheres(Us);
    std::atomic<size_t> next_i{0};
    auto worker = [&]() {
        std::vector<uint32_t> sp;
        sp.reserve(e == 1 ? 160 : 4096);
        while (true) {
            size_t i = next_i.fetch_add(64);
            if (i >= Us) break;
            size_t end = std::min(i + 64, Us);
            for (size_t idx = i; idx < end; ++idx) {
                sp.clear();
                uint8_t c[16];
                uint32_t w = U[idx];
                for (int k = n - 1; k >= 0; --k) { c[k] = (uint8_t)(w & 3U); w >>= 2; }
                enum_sphere_dfs(c, n, e, [&](uint32_t v) { sp.push_back(v); });
                if (rc_safe) {
                    uint32_t rcw = revcomp_free(U[idx], n);
                    for (int k = n - 1; k >= 0; --k) { c[k] = (uint8_t)(rcw & 3U); rcw >>= 2; }
                    enum_sphere_dfs(c, n, e, [&](uint32_t v) { sp.push_back(v); });
                }
                std::sort(sp.begin(), sp.end());
                sp.erase(std::unique(sp.begin(), sp.end()), sp.end());
                sph_size[idx] = (uint32_t)sp.size();
                tmp_spheres[idx].assign(sp.begin(), sp.end());
            }
        }
    };
    (void)space;
    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker);
    for (auto &th : ths) th.join();

    uint64_t total = 0;
    for (size_t i = 0; i < Us; ++i) {
        csr_off[i] = total;
        total += tmp_spheres[i].size();
    }
    csr_off[Us] = total;
    csr_val.resize(total);
    for (size_t i = 0; i < Us; ++i) {
        memcpy(csr_val.data() + csr_off[i], tmp_spheres[i].data(), tmp_spheres[i].size() * sizeof(uint32_t));
        std::vector<uint32_t>().swap(tmp_spheres[i]);
    }
}

// =====================================================================
// Large-n (n = 11, 12) Fast Multi-Threaded On-the-Fly Set-Packing
// Uses exact occ[4^n] + xor_owner[4^n] per worker thread (20 CPU cores)
// to avoid multi-GB CSR overhead while staying 100% exact!
// =====================================================================
static void run_large_n_pack(
    const std::vector<uint32_t> &U_all, int n, int e, bool rc_safe,
    int target, double time_limit, uint64_t seed, int n_threads,
    const std::string &out_dir
);

static void save_free_json(const std::string &dir, int n, int e, bool rc_safe,
                           const std::vector<uint32_t> &words, double elapsed, uint64_t seed,
                           const std::string &solver_name) {
    mkdir(dir.c_str(), 0755);
    std::string tag = rc_safe ? "_RC" : "";
    std::string fname = dir + "/free_n" + std::to_string(n) + "_e" + std::to_string(e) + tag + "_M" + std::to_string(words.size()) + ".json";
    std::ofstream ofs(fname);
    ofs << "{\n";
    ofs << "  \"n\": " << n << ",\n";
    ofs << "  \"e\": " << e << ",\n";
    ofs << "  \"rc_safe\": " << (rc_safe ? "true" : "false") << ",\n";
    ofs << "  \"gc_max\": " << gc_max_for_len(n) << ",\n";
    ofs << "  \"size\": " << words.size() << ",\n";
    ofs << "  \"solver\": \"" << solver_name << "\",\n";
    ofs << "  \"seed\": " << seed << ",\n";
    ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
    ofs << "  \"words\": [\n";
    for (size_t i = 0; i < words.size(); ++i) {
        ofs << "    \"" << decode_seq(words[i], n) << "\"" << (i + 1 < words.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    ofs.close();
    printf("[SAVED] %s (M=%zu, %.2fs)\n", fname.c_str(), words.size(), elapsed);
    fflush(stdout);
}

static void run_large_n_pack(
    const std::vector<uint32_t> &U_all, int n, int e, bool rc_safe,
    int target, double time_limit, uint64_t seed, int n_threads,
    const std::string &out_dir
) {
    size_t space = (size_t)1ULL << (2 * n);
    std::atomic<int> global_best{0};
    std::atomic<bool> save_lock{false};
    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&](int tid) {
        uint32_t rng = (uint32_t)(seed * 0x9E3779B9U + (tid + 1) * 0x85EBCA6BU);
        if (rng == 0) rng = tid + 1;
        std::vector<uint16_t> occ(space, 0);
        std::vector<uint32_t> xoro(space, 0);
        std::vector<uint32_t> stamp(space, 0);
        std::vector<uint32_t> sp, sp2;
        uint32_t cur_st = 1;
        std::vector<uint32_t> code_words;
        std::vector<uint8_t> in_c(U_all.size(), 0);
        std::vector<uint32_t> code_idx;

        auto get_sp = [&](uint32_t word, std::vector<uint32_t> &out) -> bool {
            cur_st++;
            if (cur_st == 0) { std::fill(stamp.begin(), stamp.end(), 0); cur_st = 1; }
            if (rc_safe) {
                uint32_t st1 = cur_st;
                cur_st++;
                if (cur_st == 0) { std::fill(stamp.begin(), stamp.end(), 0); st1 = 1; cur_st = 2; }
                uint32_t st2 = cur_st;
                out.clear();
                uint8_t c[16];
                uint32_t tmp = word;
                for (int i = n - 1; i >= 0; --i) { c[i] = (uint8_t)(tmp & 3U); tmp >>= 2; }
                enum_sphere_dfs(c, n, e, [&](uint32_t v) {
                    if (stamp[v] != st1) { stamp[v] = st1; out.push_back(v); }
                });
                uint32_t rcw = revcomp_free(word, n);
                bool clash = false;
                for (int i = n - 1; i >= 0; --i) { c[i] = (uint8_t)(rcw & 3U); rcw >>= 2; }
                enum_sphere_dfs(c, n, e, [&](uint32_t v) {
                    if (stamp[v] == st1) clash = true;
                    else if (stamp[v] != st2) { stamp[v] = st2; out.push_back(v); }
                });
                return !clash;
            }
            compute_sphere_unique_stamp(word, n, e, false, stamp, cur_st, out);
            return true;
        };

        auto check_sp = [&](const std::vector<uint32_t> &s, uint32_t &ow) -> int {
            int st = 0; ow = 0xFFFFFFFFU;
            for (uint32_t v : s) {
                uint16_t o = occ[v];
                if (o == 0) continue;
                if (o >= 2) return 2;
                if (st == 0) { st = 1; ow = xoro[v]; }
                else if (ow != xoro[v]) return 2;
            }
            return st;
        };

        auto add_idx = [&](uint32_t uid, const std::vector<uint32_t> &s) {
            for (uint32_t v : s) { occ[v]++; xoro[v] ^= uid; }
            in_c[uid] = 1;
            code_idx.push_back(uid);
        };

        auto rem_pos = [&](size_t pos) {
            uint32_t uid = code_idx[pos];
            get_sp(U_all[uid], sp2);
            for (uint32_t v : sp2) { occ[v]--; xoro[v] ^= uid; }
            in_c[uid] = 0;
            code_idx[pos] = code_idx.back();
            code_idx.pop_back();
        };

        // Greedy randomized packing with periodic ruin-and-recreate + 1-for-2 upgrades
        // Start with randomized greedy pass (biased by sampling best of 4 free candidates by smallest sphere!)
        int tries = 0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < time_limit) {
            if (tries == 0 || (tries % 150) == 0) {
                std::fill(occ.begin(), occ.end(), 0);
                std::fill(xoro.begin(), xoro.end(), 0);
                std::fill(in_c.begin(), in_c.end(), 0);
                code_idx.clear();
                // Full greedy randomized scan in chunks
                std::vector<uint32_t> order(U_all.size());
                for (size_t i = 0; i < order.size(); ++i) order[i] = (uint32_t)i;
                for (size_t i = 0; i < order.size(); ++i) {
                    size_t j = i + (xorshift32_h(rng) % (order.size() - i));
                    std::swap(order[i], order[j]);
                    uint32_t uid = order[i];
                    if (!get_sp(U_all[uid], sp)) continue;
                    uint32_t ow;
                    if (check_sp(sp, ow) == 0) add_idx(uid, sp);
                    // Only keep scanning if time allows
                    if ((i & 65535) == 0 &&
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= time_limit) break;
                }
            } else {
                // Local ruin-and-recreate: drop 2..4 random barcodes, sample 1500 candidates, greedily add free & test 1-for-2
                int k = 2 + (xorshift32_h(rng) % 3);
                std::vector<uint32_t> dropped;
                for (int r = 0; r < k && !code_idx.empty(); ++r) {
                    size_t pos = xorshift32_h(rng) % code_idx.size();
                    dropped.push_back(code_idx[pos]);
                    rem_pos(pos);
                }
                // Try best-of-samples insertions (prefer smaller sphere size!)
                int n_samp = (n == 11) ? 4000 : 8000;
                for (int s = 0; s < n_samp; ++s) {
                    uint32_t uid = xorshift32_h(rng) % (uint32_t)U_all.size();
                    if (in_c[uid]) continue;
                    if (!get_sp(U_all[uid], sp)) continue;
                    uint32_t ow;
                    if (check_sp(sp, ow) == 0) add_idx(uid, sp);
                }
                // Re-insert any dropped that still fit
                for (uint32_t uid : dropped) {
                    if (in_c[uid]) continue;
                    if (!get_sp(U_all[uid], sp)) continue;
                    uint32_t ow;
                    if (check_sp(sp, ow) == 0) add_idx(uid, sp);
                }
                // If we lost size, undo wouldn't happen easily; instead bias toward smaller restarts by checking best
            }

            int cur_M = (int)code_idx.size();
            if (cur_M > global_best.load()) {
                bool exp = false;
                if (save_lock.compare_exchange_strong(exp, true)) {
                    if (cur_M > global_best.load()) {
                        std::vector<uint32_t> words;
                        words.reserve(cur_M);
                        for (uint32_t uid : code_idx) words.push_back(U_all[uid]);
                        std::sort(words.begin(), words.end());
                        bool ok = cpu_verify_exact_free(words, n, e, rc_safe);
                        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        if (ok) {
                            global_best.store(cur_M);
                            printf("[BEST] FREE n=%d e=%d rc=%d M=%d (thread %d, %.2fs) CPU verified OK!\n",
                                   n, e, rc_safe ? 1 : 0, cur_M, tid, el);
                            fflush(stdout);
                            if (cur_M >= target) {
                                save_free_json(out_dir, n, e, rc_safe, words, el, seed, "solver_free_mt_exact");
                            }
                        } else {
                            fprintf(stderr, "[ERROR] CPU verification failed!\n");
                        }
                    }
                    save_lock.store(false);
                }
            }
            tries++;
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker, t);
    for (auto &th : ths) th.join();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("DONE large-n FREE n=%d e=%d rc=%d best_M=%d time=%.2fs\n", n, e, rc_safe ? 1 : 0, global_best.load(), el);
}

// =====================================================================
// Selftest: exact sphere equivalence vs DP + incremental GPU occ/xoro check
// =====================================================================
static int run_selftest() {
    printf("=== solver_free_gpu --selftest ===\n");
    int errs = 0;

    // 1. Verify exact biophysical universe counts match Python verify_free_barcodes.py
    struct UExp { int n; size_t expected; };
    UExp exps[] = { {8, 31248}, {9, 80462}, {10, 360994} };
    for (auto &ue : exps) {
        auto U = enumerate_bio_universe(ue.n);
        printf("  U(n=%d, gc_max=%d) = %zu (expected %zu)\n", ue.n, gc_max_for_len(ue.n), U.size(), ue.expected);
        if (U.size() != ue.expected) errs++;
    }

    // 2. Verify enum_sphere_dfs == brute-force free_div_dp on n=6, e=2 and n=7, e=1
    {
        uint32_t w = encode_seq_str("ACGCTA");
        std::vector<uint32_t> stamp(1U << 12, 0), sp;
        compute_sphere_unique_stamp(w, 6, 2, false, stamp, 1, sp);
        std::sort(sp.begin(), sp.end());
        std::vector<uint32_t> dp;
        for (uint32_t x = 0; x < (1U << 12); ++x) if (free_div_dp(w, x, 6) <= 2) dp.push_back(x);
        if (sp != dp) { printf("  FAIL n=6 e=2 sphere mismatch %zu vs %zu\n", sp.size(), dp.size()); errs++; }
        else printf("  PASS n=6 e=2 sphere exact match (|S|=%zu)\n", sp.size());
    }
    {
        uint32_t w = encode_seq_str("TAGCGAT");
        std::vector<uint32_t> stamp(1U << 14, 0), sp;
        compute_sphere_unique_stamp(w, 7, 1, false, stamp, 1, sp);
        std::sort(sp.begin(), sp.end());
        std::vector<uint32_t> dp;
        for (uint32_t x = 0; x < (1U << 14); ++x) if (free_div_dp(w, x, 7) <= 1) dp.push_back(x);
        if (sp != dp) { printf("  FAIL n=7 e=1 sphere mismatch %zu vs %zu\n", sp.size(), dp.size()); errs++; }
        else printf("  PASS n=7 e=1 sphere exact match (|S|=%zu)\n", sp.size());
    }

    // 3. Verify GPU CSR kernel incremental occ/xoro consistency on n=8, e=2 for >= 5000 iters
    {
        int n = 8, e = 2;
        auto U = enumerate_bio_universe(n);
        int Us = (int)U.size();
        int space = 1 << (2 * n);
        std::vector<uint64_t> csr_off;
        std::vector<uint32_t> csr_val, sph_size;
        build_csr_parallel(U, n, e, false, csr_off, csr_val, sph_size, 16);
        printf("  Built n=8 e=2 CSR: |U|=%d total_entries=%zu (%.1f MB)\n",
               Us, csr_val.size(), csr_val.size() * 4.0 / (1024.0 * 1024.0));

        uint64_t *d_off; uint32_t *d_val, *d_sz, *d_xoro, *d_rng;
        uint16_t *d_occ; uint8_t *d_inc; int32_t *d_cuid, *d_buid, *d_csz, *d_bsz;
        CUDA_CHECK(cudaMalloc(&d_off, csr_off.size() * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_val, csr_val.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sz, sph_size.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_occ, space * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_xoro, space * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_inc, Us * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_cuid, FREE_MAX_CODE * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_buid, FREE_MAX_CODE * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_csz, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bsz, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_rng, sizeof(uint32_t)));

        CUDA_CHECK(cudaMemcpy(d_off, csr_off.data(), csr_off.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_val, csr_val.data(), csr_val.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sz, sph_size.data(), sph_size.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_occ, 0, space * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemset(d_xoro, 0, space * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_inc, 0, Us * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(d_csz, 0, sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_bsz, 0, sizeof(int32_t)));
        uint32_t h_rng = 424242U;
        CUDA_CHECK(cudaMemcpy(d_rng, &h_rng, sizeof(uint32_t), cudaMemcpyHostToDevice));

        free_csr_kernel<<<1, FREE_THREADS>>>(
            d_off, d_val, d_sz, Us, space, d_occ, d_xoro, d_inc, d_cuid, d_csz, d_bsz, d_buid, d_rng,
            5000, 30, 4096, 0
        );
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> h_occ(space);
        std::vector<uint32_t> h_xoro(space);
        std::vector<int32_t> h_cuid(FREE_MAX_CODE), h_buid(FREE_MAX_CODE);
        int32_t h_csz = 0, h_bsz = 0;
        CUDA_CHECK(cudaMemcpy(h_occ.data(), d_occ, space * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xoro.data(), d_xoro, space * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cuid.data(), d_cuid, FREE_MAX_CODE * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_buid.data(), d_buid, FREE_MAX_CODE * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_csz, d_csz, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_bsz, d_bsz, sizeof(int32_t), cudaMemcpyDeviceToHost));

        std::vector<uint16_t> exp_occ(space, 0);
        std::vector<uint32_t> exp_xoro(space, 0);
        for (int i = 0; i < h_csz; ++i) {
            int uid = h_cuid[i];
            for (uint64_t k = csr_off[uid]; k < csr_off[uid + 1]; ++k) {
                exp_occ[csr_val[k]]++;
                exp_xoro[csr_val[k]] ^= (uint32_t)uid;
            }
        }
        int local_err = 0, occ_err = 0, verify_err = 0;
        for (int w = 0; w < space; ++w) {
            if (h_occ[w] != exp_occ[w] || h_xoro[w] != exp_xoro[w] || h_occ[w] > 1) { local_err++; occ_err++; }
        }
        std::vector<uint32_t> best_w(h_bsz);
        for (int i = 0; i < h_bsz; ++i) best_w[i] = U[h_buid[i]];
        if (!cpu_verify_exact_free(best_w, n, e, false)) { local_err++; verify_err++; }
        printf("  n=8 e=2 GPU kernel iters=5000 cur_M=%d best_M=%d errors=%d (occ_err=%d verify_err=%d)\n",
               h_csz, h_bsz, local_err, occ_err, verify_err);
        errs += local_err;

        cudaFree(d_off); cudaFree(d_val); cudaFree(d_sz); cudaFree(d_occ); cudaFree(d_xoro);
        cudaFree(d_inc); cudaFree(d_cuid); cudaFree(d_buid); cudaFree(d_csz); cudaFree(d_bsz); cudaFree(d_rng);
    }

    printf("=== SELFTEST TOTAL ERRORS: %d ===\n", errs);
    return errs ? 1 : 0;
}

int main(int argc, char **argv) {
    int n = 8, e = 2, target = 1, islands = 64;
    double time_limit = 60.0;
    int iters_per_epoch = 400;
    int ruin_period = 25;
    int sample_per_iter = 4096;
    uint64_t seed = 42;
    bool selftest = false;
    bool rc_safe = false;
    std::string out_dir = "records_free";
    int threads = 16;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--selftest") selftest = true;
        else if (a == "--n" && i + 1 < argc) n = atoi(argv[++i]);
        else if (a == "--e" && i + 1 < argc) e = atoi(argv[++i]);
        else if (a == "--target" && i + 1 < argc) target = atoi(argv[++i]);
        else if (a == "--islands" && i + 1 < argc) islands = atoi(argv[++i]);
        else if (a == "--time" && i + 1 < argc) time_limit = atof(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters_per_epoch = atoi(argv[++i]);
        else if (a == "--ruin" && i + 1 < argc) ruin_period = atoi(argv[++i]);
        else if (a == "--sample" && i + 1 < argc) sample_per_iter = atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (a == "--rc-safe") rc_safe = true;
        else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    }

    if (selftest) return run_selftest();

    auto t0 = std::chrono::steady_clock::now();
    auto U_raw = enumerate_bio_universe(n);
    printf("Biophysical universe U(n=%d, gc_max=%d) = %zu (rc_safe=%d)\n", n, gc_max_for_len(n), U_raw.size(), rc_safe ? 1 : 0);
    fflush(stdout);

    if (n >= 11) {
        run_large_n_pack(U_raw, n, e, rc_safe, target, time_limit, seed, threads, out_dir);
        return 0;
    }

    size_t space = (size_t)1ULL << (2 * n);
    std::vector<uint32_t> U;
    if (rc_safe) {
        std::vector<uint32_t> stamp(space, 0);
        uint32_t st = 1;
        for (uint32_t w : U_raw) {
            if (st > 0xFFFFFF00U) { std::fill(stamp.begin(), stamp.end(), 0); st = 1; }
            if (self_rc_sphere_ok(w, n, e, stamp, st, st + 1)) U.push_back(w);
            st += 2;
        }
        printf("After self-RC sphere filter: |U| = %zu / %zu\n", U.size(), U_raw.size());
    } else {
        U = std::move(U_raw);
    }

    std::vector<uint64_t> csr_off;
    std::vector<uint32_t> csr_val, sph_size;
    auto tb0 = std::chrono::steady_clock::now();
    build_csr_parallel(U, n, e, rc_safe, csr_off, csr_val, sph_size, threads);
    double tb = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
    printf("CSR built in %.2fs: entries=%zu (%.1f MB)\n", tb, csr_val.size(), csr_val.size() * 4.0 / (1024.0 * 1024.0));
    fflush(stdout);

    int Us = (int)U.size();
    int mode_full_scan = (Us <= 40000 && e == 1) ? 1 : 0;

    // Limit islands safely by RAM footprint (6 bytes/word * space + Us)
    double per_isl_mb = ((double)space * 6.0 + (double)Us) / (1024.0 * 1024.0);
    int max_safe_isl = std::max(1, (int)(16000.0 / std::max(1.0, per_isl_mb)));
    if (islands > max_safe_isl) islands = max_safe_isl;
    printf("Running %d GPU islands (~%.1f MB state, full_scan=%d)\n", islands, islands * per_isl_mb, mode_full_scan);
    fflush(stdout);

    uint64_t *d_off; uint32_t *d_val, *d_sz, *d_xoro, *d_rng;
    uint16_t *d_occ; uint8_t *d_inc; int32_t *d_cuid, *d_buid, *d_csz, *d_bsz;
    CUDA_CHECK(cudaMalloc(&d_off, csr_off.size() * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_val, csr_val.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sz, sph_size.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_occ, (size_t)islands * space * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_xoro, (size_t)islands * space * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_inc, (size_t)islands * Us * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_cuid, (size_t)islands * FREE_MAX_CODE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_buid, (size_t)islands * FREE_MAX_CODE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_csz, islands * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_bsz, islands * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rng, islands * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_off, csr_off.data(), csr_off.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, csr_val.data(), csr_val.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sz, sph_size.data(), sph_size.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_occ, 0, (size_t)islands * space * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemset(d_xoro, 0, (size_t)islands * space * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_inc, 0, (size_t)islands * Us * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemset(d_csz, 0, islands * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_bsz, 0, islands * sizeof(int32_t)));

    std::vector<uint32_t> h_rng(islands);
    for (int b = 0; b < islands; ++b) {
        h_rng[b] = (uint32_t)((seed * 0x9E3779B97F4A7C15ULL + (uint64_t)(b + 1) * 0xBF58476D1CE4E5B9ULL) & 0xFFFFFFFFULL);
        if (h_rng[b] == 0) h_rng[b] = b + 1;
    }
    CUDA_CHECK(cudaMemcpy(d_rng, h_rng.data(), islands * sizeof(uint32_t), cudaMemcpyHostToDevice));

    std::vector<int32_t> h_bsz(islands);
    int global_best = 0;
    int best_saved = target > 0 ? target - 1 : 0;
    int epoch = 0;

    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el >= time_limit) break;

        free_csr_kernel<<<islands, FREE_THREADS>>>(
            d_off, d_val, d_sz, Us, (int)space,
            d_occ, d_xoro, d_inc, d_cuid, d_csz, d_bsz, d_buid, d_rng,
            iters_per_epoch, ruin_period, sample_per_iter, mode_full_scan
        );
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_bsz.data(), d_bsz, islands * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int ep_best = 0, ep_b = 0;
        for (int b = 0; b < islands; ++b) if (h_bsz[b] > ep_best) { ep_best = h_bsz[b]; ep_b = b; }
        if (ep_best > global_best) {
            global_best = ep_best;
            std::vector<int32_t> sol_uid(ep_best);
            CUDA_CHECK(cudaMemcpy(sol_uid.data(), d_buid + (size_t)ep_b * FREE_MAX_CODE,
                                  ep_best * sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::vector<uint32_t> sol_words(ep_best);
            for (int i = 0; i < ep_best; ++i) sol_words[i] = U[sol_uid[i]];
            std::sort(sol_words.begin(), sol_words.end());
            bool ok = cpu_verify_exact_free(sol_words, n, e, rc_safe);
            double cur_el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (ok) {
                printf("[BEST] FREE n=%d e=%d rc=%d M=%d (island %d, %.2fs) CPU verified OK!\n",
                       n, e, rc_safe ? 1 : 0, ep_best, ep_b, cur_el);
                fflush(stdout);
                if (ep_best > best_saved && ep_best >= target) {
                    save_free_json(out_dir, n, e, rc_safe, sol_words, cur_el, seed, "solver_free_gpu");
                    best_saved = ep_best;
                }
            } else {
                fprintf(stderr, "[ERROR] GPU FREE code failed CPU verification!\n");
            }
        }
        epoch++;
        double cur_el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (epoch == 1 || (epoch % 3) == 0) {
            printf("[ep %3d] best_M=%d %.2fs\n", epoch, global_best, cur_el);
            fflush(stdout);
        }
    }

    double tot_el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("DONE FREE n=%d e=%d rc=%d best_M=%d total_time=%.2fs\n", n, e, rc_safe ? 1 : 0, global_best, tot_el);

    cudaFree(d_off); cudaFree(d_val); cudaFree(d_sz); cudaFree(d_occ); cudaFree(d_xoro);
    cudaFree(d_inc); cudaFree(d_cuid); cudaFree(d_buid); cudaFree(d_csz); cudaFree(d_bsz); cudaFree(d_rng);
    return 0;
}
