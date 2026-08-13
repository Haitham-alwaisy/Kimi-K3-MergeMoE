#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

// Kimi K3 MergeMoE tool
//
//   llama-mergemoe calibrate --model <shard1> --corpus <file> --cal-tokens N --out <freq.bin>
//   llama-mergemoe merge     --model <shard1> --freq <freq.bin> --out <merged.gguf>
//
// Merges the 896 routed experts of each latent-MoE layer into 2 super-experts
// by usage-frequency-weighted averaging (T2/T3 path of MergeMoE).

static const int64_t N_LAYERS   = 92; // latent-MoE layers blk.1 .. blk.92 (blk.0 is dense)
static const int64_t N_EXPERTS  = 896;
static const int64_t F_LATENT   = 3584; // latent dimension
static const int64_t D_FFN      = 3072; // expert feed-forward dimension
static const int64_t EMB        = 7168;

// ---------------------------------------------------------------------------
// mmap / shard helpers
// ---------------------------------------------------------------------------

struct MappedFile {
    void * addr = nullptr;
    size_t size = 0;

    MappedFile() = default;
    MappedFile(const MappedFile &) = delete;
    MappedFile & operator=(const MappedFile &) = delete;

    MappedFile(MappedFile && o) noexcept : addr(o.addr), size(o.size) {
        o.addr = nullptr;
        o.size = 0;
    }

    MappedFile & operator=(MappedFile && o) noexcept {
        if (this != &o) {
            if (addr) {
                munmap(addr, size);
            }
            addr = o.addr;
            size = o.size;
            o.addr = nullptr;
            o.size = 0;
        }
        return *this;
    }

    bool open(const std::string & path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "failed to open %s\n", path.c_str());
            return false;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            fprintf(stderr, "failed to stat %s\n", path.c_str());
            close(fd);
            return false;
        }
        size = (size_t) st.st_size;
        addr = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (addr == MAP_FAILED) {
            fprintf(stderr, "failed to mmap %s\n", path.c_str());
            addr = nullptr;
            return false;
        }
        return true;
    }

    ~MappedFile() {
        if (addr) {
            munmap(addr, size);
        }
    }
};

struct Shard {
    std::string path;
    gguf_context * ctx = nullptr;
    MappedFile map;
    size_t data_offset = 0;

    Shard() = default;
    Shard(const Shard &) = delete;
    Shard & operator=(const Shard &) = delete;

    Shard(Shard && o) noexcept : path(std::move(o.path)), ctx(o.ctx), map(std::move(o.map)), data_offset(o.data_offset) {
        o.ctx = nullptr;
    }

    Shard & operator=(Shard && o) noexcept {
        if (this != &o) {
            if (ctx) {
                gguf_free(ctx);
            }
            path        = std::move(o.path);
            ctx         = o.ctx;
            map         = std::move(o.map);
            data_offset = o.data_offset;
            o.ctx       = nullptr;
        }
        return *this;
    }

    bool open(const std::string & p) {
        path = p;
        gguf_init_params ip = { true, nullptr };
        ctx = gguf_init_from_file(path.c_str(), ip);
        if (!ctx) {
            fprintf(stderr, "failed to load GGUF metadata from %s\n", path.c_str());
            return false;
        }
        if (!map.open(path)) {
            return false;
        }
        data_offset = gguf_get_data_offset(ctx);
        return true;
    }

    ~Shard() {
        if (ctx) {
            gguf_free(ctx);
        }
    }
};

struct TensorLoc {
    const uint8_t * ptr = nullptr;
    size_t nbytes = 0;
    ggml_type type = GGML_TYPE_F32;
    int64_t ne[3] = { 1, 1, 1 };
};

static void build_index(std::vector<Shard> & shards, std::unordered_map<std::string, TensorLoc> & idx) {
    for (auto & sh : shards) {
        const int64_t n = gguf_get_n_tensors(sh.ctx);
        for (int64_t i = 0; i < n; ++i) {
            const char * name = gguf_get_tensor_name(sh.ctx, i);
            const size_t off = sh.data_offset + gguf_get_tensor_offset(sh.ctx, i);
            const size_t nb  = gguf_get_tensor_size(sh.ctx, i);
            if (off + nb > sh.map.size) {
                fprintf(stderr, "error: tensor %s exceeds shard %s bounds\n", name, sh.path.c_str());
                exit(1);
            }
            TensorLoc tl;
            tl.ptr    = (const uint8_t *) sh.map.addr + off;
            tl.nbytes = nb;
            tl.type   = gguf_get_tensor_type(sh.ctx, i);
            const int64_t * ne = gguf_get_tensor_ne(sh.ctx, i);
            tl.ne[0] = ne[0];
            tl.ne[1] = ne[1];
            tl.ne[2] = ne[2];
            idx[name] = tl;
        }
    }
}

// ---------------------------------------------------------------------------
// small parallel-for helpers (thread pool over a shared atomic counter)
// ---------------------------------------------------------------------------

static void parallel_for(int n, int n_threads, const std::function<void(int, int)> & body) {
    std::atomic<int64_t> next{0};
    std::vector<std::thread> ths;
    ths.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        ths.emplace_back([&, t]() {
            for (;;) {
                int64_t j = next.fetch_add(1);
                if (j >= n) {
                    break;
                }
                body((int) j, t);
            }
        });
    }
    for (auto & th : ths) {
        th.join();
    }
}

// ---------------------------------------------------------------------------
// tensor layout helpers
// ---------------------------------------------------------------------------

static inline size_t row_bytes_of(ggml_type type, int64_t ne0) {
    return ggml_row_size(type, ne0);
}

// dequantize row `r` (ne0 elements) of expert `expert` of tensor `tl`
static inline void dequant_expert_row(const TensorLoc & tl, int64_t ne0, int64_t rows_per_expert, int expert, int64_t r, float * out) {
    const size_t rb = row_bytes_of(tl.type, ne0);
    const uint8_t * row = tl.ptr + (size_t) expert * rows_per_expert * rb + (size_t) r * rb;
    ggml_get_type_traits(tl.type)->to_float(row, out, ne0);
}

// ---------------------------------------------------------------------------
// CLI argument pre-processing: remove our custom args, pass the rest to common
// ---------------------------------------------------------------------------

static bool take_arg(int & i, int argc, char ** argv, const char * name, std::string & out) {
    if (i + 1 >= argc) {
        fprintf(stderr, "error: missing value for %s\n", name);
        return false;
    }
    out = argv[i + 1];
    return true;
}

// ---------------------------------------------------------------------------
// frequency file (freq.bin) read/write
// ---------------------------------------------------------------------------

struct FreqHeader {
    char magic[4];
    uint32_t n_layers;
    uint32_t n_experts;
    uint64_t n_tokens;
    float avg_topk;
};

static bool write_freq(const std::string & path, const std::vector<uint32_t> & counts, uint64_t n_tokens, float avg_topk) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "failed to open %s for writing\n", path.c_str());
        return false;
    }
    FreqHeader h;
    memcpy(h.magic, "MMF1", 4);
    h.n_layers  = (uint32_t) N_LAYERS;
    h.n_experts = (uint32_t) N_EXPERTS;
    h.n_tokens  = n_tokens;
    h.avg_topk  = avg_topk;
    fwrite(&h, sizeof(h), 1, f);
    fwrite(counts.data(), sizeof(uint32_t), counts.size(), f);
    fclose(f);
    return true;
}

static bool read_freq(const std::string & path, std::vector<uint32_t> & counts, uint64_t & n_tokens, float & avg_topk) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "failed to open %s for reading\n", path.c_str());
        return false;
    }
    FreqHeader h;
    if (fread(&h, sizeof(h), 1, f) != 1) {
        fprintf(stderr, "failed to read header from %s\n", path.c_str());
        fclose(f);
        return false;
    }
    if (memcmp(h.magic, "MMF1", 4) != 0 || h.n_layers != N_LAYERS || h.n_experts != N_EXPERTS) {
        fprintf(stderr, "bad freq file %s (wrong magic/layout)\n", path.c_str());
        fclose(f);
        return false;
    }
    counts.resize((size_t) N_LAYERS * N_EXPERTS);
    if (fread(counts.data(), sizeof(uint32_t), counts.size(), f) != counts.size()) {
        fprintf(stderr, "failed to read counts from %s\n", path.c_str());
        fclose(f);
        return false;
    }
    n_tokens = h.n_tokens;
    avg_topk = h.avg_topk;
    fclose(f);
    return true;
}

// ---------------------------------------------------------------------------
// calibration
// ---------------------------------------------------------------------------

struct CalibState {
    int64_t n_layers = N_LAYERS;
    int64_t n_experts = N_EXPERTS;
    int64_t n_expert_used = 16;
    std::vector<uint32_t> counts;        // [n_layers * n_experts]
    std::vector<int> fired_per_layer;    // sanity counters
    int64_t total_topk = 0;
    int64_t total_tokens = 0;
    std::vector<float> logits_buf;       // f32 copy buffer
};

static bool calib_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (CalibState *) user_data;

    if (strncmp(t->name, "ffn_moe_logits-", 15) != 0) {
        return false;
    }

    int il = atoi(t->name + 15);
    if (il < 1 || il > (int) st->n_layers) {
        return false;
    }

    if (ask) {
        return true;
    }

    // compute finished: copy the [896, n_tokens] f32 logits and count top-k
    const int64_t n_tokens = t->ne[1];
    const size_t nbytes = ggml_nbytes(t);
    st->fired_per_layer[il]++;

    st->logits_buf.resize(nbytes / sizeof(float));
    ggml_backend_tensor_get(t, st->logits_buf.data(), 0, nbytes);

    const float * lp = st->logits_buf.data();
    int idx[N_EXPERTS];
    for (int e = 0; e < N_EXPERTS; ++e) {
        idx[e] = e;
    }
    const int topk = (int) st->n_expert_used;

    for (int64_t tok = 0; tok < n_tokens; ++tok) {
        const float * row = lp + tok * N_EXPERTS;
        std::partial_sort(idx, idx + topk, idx + N_EXPERTS, [&](int a, int b) {
            return row[a] > row[b];
        });
        for (int k = 0; k < topk; ++k) {
            st->counts[(size_t) (il - 1) * N_EXPERTS + (size_t) idx[k]]++;
        }
    }

    // per-layer logits for one ubatch all cover the same tokens; count them once
    if (il == 1) {
        st->total_tokens += n_tokens;
        st->total_topk   += n_tokens * topk;
    }

    // NOTE: returning true on ask=false means "continue the graph".
    // returning false would cancel the rest of the compute (see ggml-backend.cpp:1717).
    return true;
}

static bool run_calibrate(const std::string & model_path, const std::string & corpus_path, int cal_tokens, const std::string & out_path) {
    std::ifstream ifs(corpus_path, std::ios::binary);
    if (!ifs) {
        fprintf(stderr, "failed to open corpus %s\n", corpus_path.c_str());
        return false;
    }
    std::string corpus((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    ifs.close();

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "failed to load model %s\n", model_path.c_str());
        llama_backend_free();
        return false;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // tokenize up to cal_tokens
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    std::vector<llama_token> tokens;
    tokens.resize(corpus.size() + 8);
    const int32_t n_tok = llama_tokenize(vocab, corpus.c_str(), (int32_t) corpus.size(),
                                         tokens.data(), (int32_t) tokens.size(), add_bos, true);
    if (n_tok < 0) {
        fprintf(stderr, "corpus too large to tokenize\n");
        llama_model_free(model);
        llama_backend_free();
        return false;
    }
    tokens.resize(n_tok);
    if ((int) tokens.size() > cal_tokens) {
        tokens.resize(cal_tokens);
    }

    CalibState st;
    st.counts.resize((size_t) N_LAYERS * N_EXPERTS, 0);
    st.fired_per_layer.resize(N_LAYERS + 1, 0);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx    = (uint32_t) tokens.size() + 8;
    cparams.n_batch  = (uint32_t) std::max<size_t>(tokens.size(), 512);
    cparams.n_ubatch = 512;
    // NOTE: the fork's DynaExpert graph-build path (llama-graph.cpp:1918) calls
    // ggml_set_f32 on an unallocated tensor and segfaults when n_expert_used > 2.
    // We only read ffn_moe_logits (computed before expert selection), so overriding
    // the execution budget to 1 does not affect the calibration logits.
    cparams.moe_n_expert_override = 1;
    cparams.n_threads       = 8;
    cparams.n_threads_batch = 8;
    cparams.cb_eval           = calib_cb_eval;
    cparams.cb_eval_user_data = &st;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return false;
    }

    if (tokens.empty()) {
        fprintf(stderr, "no tokens to calibrate on\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return false;
    }

    // warm up / clear
    (void) 0;

    LOG_INF("calibrating on %zu tokens (n_batch=%u)\n", tokens.size(), cparams.n_batch);

    const int rc = llama_decode(ctx, llama_batch_get_one(tokens.data(), (int32_t) tokens.size()));
    if (rc != 0) {
        fprintf(stderr, "llama_decode failed with %d\n", rc);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return false;
    }

    // sanity check that all 92 layers fired
    int fired_all = 0;
    for (int il = 1; il <= N_LAYERS; ++il) {
        if (st.fired_per_layer[il] > 0) {
            fired_all++;
        }
    }
    LOG_INF("fired logits layers: %d / %d\n", fired_all, (int) N_LAYERS);
    for (int il = 1; il <= N_LAYERS; ++il) {
        if (il <= 3 || il == N_LAYERS) {
            LOG_INF("  layer %d: fired %d times\n", il, st.fired_per_layer[il]);
        }
    }

    // print top-3 experts per layer for sanity
    for (int il = 1; il <= 3; ++il) {
        const uint32_t * c = st.counts.data() + (size_t) (il - 1) * N_EXPERTS;
        std::vector<std::pair<uint32_t, int>> v;
        for (int e = 0; e < N_EXPERTS; ++e) {
            v.push_back({ c[e], e });
        }
        std::partial_sort(v.begin(), v.begin() + 3, v.end(),
            [](const auto & a, const auto & b) { return a.first > b.first; });
        LOG_INF("  layer %d top-3 experts: %d(%u) %d(%u) %d(%u)\n",
                il, v[0].second, v[0].first, v[1].second, v[1].first, v[2].second, v[2].first);
    }

    const float avg_topk = st.total_tokens > 0 ? (float) st.total_topk / (float) st.total_tokens : 0.0f;
    LOG_INF("total tokens calibrated: %lld (avg_topk=%.2f)\n", (long long) st.total_tokens, avg_topk);

    if (st.total_tokens == 0) {
        fprintf(stderr, "no logits were captured - calibration failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return false;
    }

    if (!write_freq(out_path, st.counts, (uint64_t) st.total_tokens, avg_topk)) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return false;
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return true;
}

// ---------------------------------------------------------------------------
// merge
// ---------------------------------------------------------------------------

// add tensor metadata to the output gguf context
static void add_tensor_meta(gguf_context * out, const char * name, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2) {
    ggml_tensor t;
    memset(&t, 0, sizeof(t));
    t.type = type;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    for (int i = 3; i < GGML_MAX_DIMS; ++i) {
        t.ne[i] = 1;
    }
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = ggml_row_size(type, ne0);
    t.nb[2] = t.nb[1] * ne1;
    for (int i = 3; i < GGML_MAX_DIMS; ++i) {
        t.nb[i] = t.nb[i - 1] * t.ne[i - 1];
    }
    snprintf(t.name, sizeof(t.name), "%s", name);
    gguf_add_tensor(out, &t);
}

static bool is_expert_tensor(const char * name) {
    return strstr(name, ".ffn_gate_exps.weight")  ||
           strstr(name, ".ffn_up_exps.weight")    ||
           strstr(name, ".ffn_down_exps.weight")  ||
           strstr(name, ".ffn_gate_inp.weight")   ||
           strstr(name, ".exp_probs_b.bias");
}

// write bytes to the output file, padding to the gguf alignment
static bool write_padded(FILE * f, const void * data, size_t nbytes, size_t alignment) {
    if (fwrite(data, 1, nbytes, f) != nbytes) {
        return false;
    }
    const size_t pad = (alignment - (nbytes % alignment)) % alignment;
    if (pad) {
        static const uint8_t zeros[64] = { 0 };
        if (fwrite(zeros, 1, pad, f) != pad) {
            return false;
        }
    }
    return true;
}

static bool merge_layer(int layer,
                        const std::vector<uint32_t> & f,
                        const std::unordered_map<std::string, TensorLoc> & idx,
                        int n_threads,
                        std::vector<uint8_t> & out_gate,
                        std::vector<uint8_t> & out_up,
                        std::vector<uint8_t> & out_down,
                        std::vector<float> & out_router,
                        std::vector<float> & out_exp) {

    char key[256];
    snprintf(key, sizeof(key), "blk.%d.ffn_gate_exps.weight", layer);
    const auto it_gate = idx.find(key);
    snprintf(key, sizeof(key), "blk.%d.ffn_up_exps.weight", layer);
    const auto it_up = idx.find(key);
    snprintf(key, sizeof(key), "blk.%d.ffn_down_exps.weight", layer);
    const auto it_down = idx.find(key);
    snprintf(key, sizeof(key), "blk.%d.ffn_gate_inp.weight", layer);
    const auto it_router = idx.find(key);

    if (it_gate == idx.end() || it_up == idx.end() || it_down == idx.end() || it_router == idx.end()) {
        fprintf(stderr, "error: missing expert tensors for layer %d\n", layer);
        return false;
    }

    const TensorLoc & t_gate   = it_gate->second;
    const TensorLoc & t_up     = it_up->second;
    const TensorLoc & t_down   = it_down->second;
    const TensorLoc & t_router = it_router->second;

    // ---- verify layout assumptions once (layer 1) -------------------------
    if (layer == 1) {
        const size_t rb = row_bytes_of(t_gate.type, F_LATENT);
        const size_t exp_bytes = (size_t) D_FFN * rb;
        if (t_gate.nbytes != (size_t) N_EXPERTS * exp_bytes) {
            fprintf(stderr, "error: unexpected ffn_gate_exps size %zu (expected %zu)\n",
                    t_gate.nbytes, (size_t) N_EXPERTS * exp_bytes);
            return false;
        }
        // dequant one row and sanity check it is finite and non-trivial
        float rowbuf[F_LATENT];
        dequant_expert_row(t_gate, F_LATENT, D_FFN, 0, 0, rowbuf);
        double sum = 0.0;
        bool finite = true;
        for (int64_t k = 0; k < F_LATENT; ++k) {
            if (!std::isfinite(rowbuf[k])) {
                finite = false;
            }
            sum += std::fabs(rowbuf[k]);
        }
        if (!finite || sum < 1e-3) {
            fprintf(stderr, "error: self-check failed: dequantized row not finite/non-trivial (sum|.|=%g)\n", sum);
            return false;
        }
        LOG_INF("layout self-check OK: gate row0 sum|.|=%g, row_bytes=%zu\n", sum, rb);
    }

    // ---- step 1: find top-2 experts by usage frequency --------------------
    int c0 = 0, c1 = 1;
    for (int e = 0; e < N_EXPERTS; ++e) {
        if (f[e] > f[c0]) {
            c0 = e;
        }
    }
    for (int e = 0; e < N_EXPERTS; ++e) {
        if (e != c0 && f[e] > f[c1]) {
            c1 = e;
        }
    }
    if (c0 == c1) {
        c1 = (c0 + 1) % N_EXPERTS;
    }

    // ---- step 2: dequantize centers' [W_U; W_G] ---------------------------
    const int64_t ug_elems = F_LATENT * D_FFN;
    std::vector<float> c0_u(ug_elems), c0_g(ug_elems), c1_u(ug_elems), c1_g(ug_elems);

    auto dequant_center = [&](const TensorLoc & tl, int64_t ne0, int64_t rpe, int expert, float * dst) {
        parallel_for(rpe, n_threads, [&](int r, int) {
            dequant_expert_row(tl, ne0, rpe, expert, r, dst + (size_t) r * ne0);
        });
    };
    dequant_center(t_up, F_LATENT, D_FFN, c0, c0_u.data());
    dequant_center(t_gate, F_LATENT, D_FFN, c0, c0_g.data());
    dequant_center(t_up, F_LATENT, D_FFN, c1, c1_u.data());
    dequant_center(t_gate, F_LATENT, D_FFN, c1, c1_g.data());

    // norms of the combined [W_U; W_G] vectors
    double norm_u0 = 0.0, norm_g0 = 0.0, norm_u1 = 0.0, norm_g1 = 0.0;
    for (int64_t k = 0; k < ug_elems; ++k) {
        norm_u0 += (double) c0_u[k] * c0_u[k];
        norm_g0 += (double) c0_g[k] * c0_g[k];
        norm_u1 += (double) c1_u[k] * c1_u[k];
        norm_g1 += (double) c1_g[k] * c1_g[k];
    }
    const double norm0 = std::sqrt(norm_u0 + norm_g0);
    const double norm1 = std::sqrt(norm_u1 + norm_g1);

    // ---- step 3: assign every expert to the closer center -----------------
    std::vector<int> membership(N_EXPERTS);
    std::vector<double> dot0(N_EXPERTS, 0.0), dot1(N_EXPERTS, 0.0);
    std::vector<float> rowbuf_scratch((size_t) n_threads * F_LATENT);

    for (int j = 0; j < N_EXPERTS; ++j) {
        if (j == c0 || j == c1) {
            membership[j] = (j == c0) ? 0 : 1;
            continue;
        }
        // partial dot accumulators: [thread][u/g][center]
        std::vector<std::array<double, 4>> partial(n_threads);
        for (auto & p : partial) {
            p.fill(0.0);
        }
        parallel_for(D_FFN, n_threads, [&](int r, int tid) {
            float * rb = rowbuf_scratch.data() + (size_t) tid * F_LATENT;
            // U rows
            dequant_expert_row(t_up, F_LATENT, D_FFN, j, r, rb);
            const float * u0 = c0_u.data() + (size_t) r * F_LATENT;
            const float * u1 = c1_u.data() + (size_t) r * F_LATENT;
            double d0u = 0.0, d1u = 0.0;
            for (int64_t k = 0; k < F_LATENT; ++k) {
                d0u += (double) rb[k] * u0[k];
                d1u += (double) rb[k] * u1[k];
            }
            // G rows
            dequant_expert_row(t_gate, F_LATENT, D_FFN, j, r, rb);
            const float * g0 = c0_g.data() + (size_t) r * F_LATENT;
            const float * g1 = c1_g.data() + (size_t) r * F_LATENT;
            double d0g = 0.0, d1g = 0.0;
            for (int64_t k = 0; k < F_LATENT; ++k) {
                d0g += (double) rb[k] * g0[k];
                d1g += (double) rb[k] * g1[k];
            }
            partial[tid][0] = d0u;
            partial[tid][1] = d1u;
            partial[tid][2] = d0g;
            partial[tid][3] = d1g;
        });
        double su0 = 0, su1 = 0, sg0 = 0, sg1 = 0;
        for (auto & p : partial) {
            su0 += p[0];
            su1 += p[1];
            sg0 += p[2];
            sg1 += p[3];
        }
        dot0[j] = su0 + sg0;
        dot1[j] = su1 + sg1;
        const double cos0 = dot0[j] / norm0;
        const double cos1 = dot1[j] / norm1;
        membership[j] = (cos0 >= cos1) ? 0 : 1;
    }

    // free center vectors
    c0_u.clear();
    c0_g.clear();
    c1_u.clear();
    c1_g.clear();
    c0_u.shrink_to_fit();
    c0_g.shrink_to_fit();
    c1_u.shrink_to_fit();
    c1_g.shrink_to_fit();

    // ---- step 4: weighted merge (usage-frequency weighted average) --------
    double total[2] = { 0.0, 0.0 };
    for (int j = 0; j < N_EXPERTS; ++j) {
        total[membership[j]] += f[j];
    }
    if (total[0] < 1.0 && total[1] < 1.0) {
        fprintf(stderr, "error: layer %d has zero total usage\n", layer);
        return false;
    }

    auto accumulate_tensor = [&](const TensorLoc & tl, int64_t ne0, int64_t rpe, std::vector<float> & merged) {
        merged.assign((size_t) 2 * rpe * ne0, 0.0f);
        for (int j = 0; j < N_EXPERTS; ++j) {
            const int c = membership[j];
            const double weight = total[c] >= 1.0 ? (double) f[j] / total[c] : 0.0;
            if (weight == 0.0) {
                continue;
            }
            parallel_for(rpe, n_threads, [&](int r, int tid) {
                float * rb = rowbuf_scratch.data() + (size_t) tid * ne0;
                dequant_expert_row(tl, ne0, rpe, j, r, rb);
                float * dst = merged.data() + ((size_t) c * rpe + (size_t) r) * ne0;
                for (int64_t k = 0; k < ne0; ++k) {
                    dst[k] += (float) (weight * rb[k]);
                }
            });
        }
    };

    std::vector<float> m_gate, m_up, m_down;
    accumulate_tensor(t_gate, F_LATENT, D_FFN, m_gate);
    accumulate_tensor(t_up,   F_LATENT, D_FFN, m_up);
    accumulate_tensor(t_down, D_FFN,    F_LATENT, m_down);

    // ---- step 5: quantize merged gate/up/down to Q8_0 ---------------------
    const size_t q8_row_gate = row_bytes_of(GGML_TYPE_Q8_0, F_LATENT);
    const size_t q8_row_down = row_bytes_of(GGML_TYPE_Q8_0, D_FFN);
    out_gate.resize((size_t) 2 * D_FFN * q8_row_gate);
    out_up.resize((size_t) 2 * D_FFN * q8_row_gate);
    out_down.resize((size_t) 2 * F_LATENT * q8_row_down);

    ggml_quantize_chunk(GGML_TYPE_Q8_0, m_gate.data(), out_gate.data(), 0, 2 * D_FFN, F_LATENT, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, m_up.data(),   out_up.data(),   0, 2 * D_FFN, F_LATENT, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, m_down.data(), out_down.data(), 0, 2 * F_LATENT, D_FFN, nullptr);

    // ---- step 6: merged router (column sums) and exp_probs_b --------------
    out_router.assign((size_t) EMB * 2, 0.0f);
    const float * rsrc = (const float *) t_router.ptr;
    for (int64_t e = 0; e < EMB; ++e) {
        const float * row = rsrc + e * N_EXPERTS;
        double s0 = 0.0, s1 = 0.0;
        for (int j = 0; j < N_EXPERTS; ++j) {
            if (membership[j] == 0) {
                s0 += row[j];
            } else {
                s1 += row[j];
            }
        }
        out_router[e * 2 + 0] = (float) s0;
        out_router[e * 2 + 1] = (float) s1;
    }

    out_exp.assign(2, 0.0f);

    return true;
}

static bool run_merge(const std::string & model_path, const std::string & freq_path, const std::string & out_path) {
    // ---- load frequency data ---------------------------------------------
    std::vector<uint32_t> freq;
    uint64_t n_tokens = 0;
    float avg_topk = 0.0f;
    if (!read_freq(freq_path, freq, n_tokens, avg_topk)) {
        return false;
    }
    LOG_INF("freq file: n_tokens=%llu avg_topk=%.2f\n", (unsigned long long) n_tokens, avg_topk);

    // ---- derive shard paths from the model path (shard 00001) -------------
    // model_path points to ...-00001-of-00014.gguf; derive the base
    std::string base = model_path;
    {
        const size_t pos = base.rfind("-00001-of-");
        if (pos == std::string::npos) {
            fprintf(stderr, "error: --model must point at the -00001-of-00014 shard\n");
            return false;
        }
        base = base.substr(0, pos + 1);
    }
    std::vector<std::string> shard_paths;
    char buf[512];
    for (int i = 1; i <= 14; ++i) {
        snprintf(buf, sizeof(buf), "%s%05d-of-00014.gguf", base.c_str(), i);
        shard_paths.push_back(buf);
    }

    std::vector<Shard> shards;
    shards.reserve(shard_paths.size());
    for (const auto & p : shard_paths) {
        Shard sh;
        if (!sh.open(p)) {
            return false;
        }
        shards.push_back(std::move(sh));
    }

    std::unordered_map<std::string, TensorLoc> idx;
    build_index(shards, idx);

    // sanity: verify total tensor count and that blk.1..92 expert tensors exist
    {
        int missing = 0;
        for (int il = 1; il <= N_LAYERS; ++il) {
            snprintf(buf, sizeof(buf), "blk.%d.ffn_gate_exps.weight", il);
            if (idx.find(buf) == idx.end()) {
                missing++;
            }
        }
        if (missing) {
            fprintf(stderr, "error: missing %d expert tensors\n", missing);
            return false;
        }
    }

    // ---- build the output GGUF metadata -----------------------------------
    gguf_context * out = gguf_init_empty();
    if (!out) {
        fprintf(stderr, "failed to create output gguf context\n");
        return false;
    }

    // copy all KV from shard 1 (metadata-only)
    gguf_set_kv(out, shards[0].ctx);

    // remove split metadata (single-file output)
    gguf_remove_key(out, "split.count");
    gguf_remove_key(out, "split.no");
    gguf_remove_key(out, "split.tensors.count");

    // override expert counts
    gguf_set_val_u32(out, "kimi-k3.expert_count", 2);
    gguf_set_val_u32(out, "kimi-k3.expert_used_count", 2);

    int max_layers = N_LAYERS;
    if (const char * ml = getenv("MERGEMOE_MAX_LAYERS")) {
        max_layers = atoi(ml);
    }
    if (max_layers <= 0 || max_layers > N_LAYERS) {
        max_layers = N_LAYERS;
    }

    // merged tensors first (in write order), then copied tensors
    for (int il = 1; il <= max_layers; ++il) {
        snprintf(buf, sizeof(buf), "blk.%d.ffn_gate_exps.weight", il);
        add_tensor_meta(out, buf, GGML_TYPE_Q8_0, F_LATENT, D_FFN, 2);
        snprintf(buf, sizeof(buf), "blk.%d.ffn_up_exps.weight", il);
        add_tensor_meta(out, buf, GGML_TYPE_Q8_0, F_LATENT, D_FFN, 2);
        snprintf(buf, sizeof(buf), "blk.%d.ffn_down_exps.weight", il);
        add_tensor_meta(out, buf, GGML_TYPE_Q8_0, D_FFN, F_LATENT, 2);
        snprintf(buf, sizeof(buf), "blk.%d.ffn_gate_inp.weight", il);
        add_tensor_meta(out, buf, GGML_TYPE_F32, EMB, 2, 1);
        snprintf(buf, sizeof(buf), "blk.%d.exp_probs_b.bias", il);
        add_tensor_meta(out, buf, GGML_TYPE_F32, 2, 1, 1);
    }

    // copied tensors in source order
    std::vector<std::pair<const Shard *, int64_t>> copy_list;
    for (auto & sh : shards) {
        const int64_t n = gguf_get_n_tensors(sh.ctx);
        for (int64_t i = 0; i < n; ++i) {
            const char * name = gguf_get_tensor_name(sh.ctx, i);
            if (is_expert_tensor(name)) {
                continue;
            }
            const int64_t * ne = gguf_get_tensor_ne(sh.ctx, i);
            add_tensor_meta(out, name, gguf_get_tensor_type(sh.ctx, i), ne[0], ne[1], ne[2]);
            copy_list.push_back({ &sh, i });
        }
    }

    const int64_t n_out = gguf_get_n_tensors(out);
    LOG_INF("output tensors: %lld\n", (long long) n_out);

    // ---- write metadata, then stream data --------------------------------
    if (!gguf_write_to_file(out, out_path.c_str(), /*only_meta=*/ true)) {
        fprintf(stderr, "failed to write metadata to %s\n", out_path.c_str());
        gguf_free(out);
        return false;
    }

    FILE * of = fopen(out_path.c_str(), "ab");
    if (!of) {
        fprintf(stderr, "failed to open %s for appending\n", out_path.c_str());
        gguf_free(out);
        return false;
    }

    const size_t alignment = 32;

    // ---- write merged tensors (one layer at a time) ------------------------
    std::vector<uint8_t> m_gate, m_up, m_down;
    std::vector<float> m_router, m_exp;
    const int n_threads = 8;

    for (int il = 1; il <= max_layers; ++il) {
        const uint32_t * f = freq.data() + (size_t) (il - 1) * N_EXPERTS;
        std::vector<uint32_t> fvec(f, f + N_EXPERTS);

        LOG_INF("merging layer %d / %d ...\n", il, (int) N_LAYERS);

        if (!merge_layer(il, fvec, idx, n_threads, m_gate, m_up, m_down, m_router, m_exp)) {
            fprintf(stderr, "failed to merge layer %d\n", il);
            fclose(of);
            gguf_free(out);
            return false;
        }

        snprintf(buf, sizeof(buf), "blk.%d.ffn_gate_exps.weight", il);
        if (!write_padded(of, m_gate.data(), m_gate.size(), alignment)) { fprintf(stderr, "write failed\n"); fclose(of); gguf_free(out); return false; }
        snprintf(buf, sizeof(buf), "blk.%d.ffn_up_exps.weight", il);
        if (!write_padded(of, m_up.data(), m_up.size(), alignment)) { fprintf(stderr, "write failed\n"); fclose(of); gguf_free(out); return false; }
        snprintf(buf, sizeof(buf), "blk.%d.ffn_down_exps.weight", il);
        if (!write_padded(of, m_down.data(), m_down.size(), alignment)) { fprintf(stderr, "write failed\n"); fclose(of); gguf_free(out); return false; }
        snprintf(buf, sizeof(buf), "blk.%d.ffn_gate_inp.weight", il);
        if (!write_padded(of, m_router.data(), m_router.size() * sizeof(float), alignment)) { fprintf(stderr, "write failed\n"); fclose(of); gguf_free(out); return false; }
        snprintf(buf, sizeof(buf), "blk.%d.exp_probs_b.bias", il);
        if (!write_padded(of, m_exp.data(), m_exp.size() * sizeof(float), alignment)) { fprintf(stderr, "write failed\n"); fclose(of); gguf_free(out); return false; }
    }

    // ---- write copied tensors byte-identical --------------------------------
    {
        const size_t chunk = 8 * 1024 * 1024;
        std::vector<uint8_t> bufchunk(chunk);
        for (auto & cp : copy_list) {
            const Shard * sh = cp.first;
            const int64_t tid = cp.second;
            const char * name = gguf_get_tensor_name(sh->ctx, tid);
            const size_t nb = gguf_get_tensor_size(sh->ctx, tid);
            const uint8_t * src = (const uint8_t *) sh->map.addr + sh->data_offset + gguf_get_tensor_offset(sh->ctx, tid);
            size_t left = nb;
            while (left) {
                const size_t n = std::min(left, chunk);
                memcpy(bufchunk.data(), src, n);
                if (fwrite(bufchunk.data(), 1, n, of) != n) {
                    fprintf(stderr, "write failed for %s\n", name);
                    fclose(of);
                    gguf_free(out);
                    return false;
                }
                src += n;
                left -= n;
            }
            const size_t pad = (alignment - (nb % alignment)) % alignment;
            if (pad) {
                static const uint8_t zeros[64] = { 0 };
                if (fwrite(zeros, 1, pad, of) != pad) {
                    fprintf(stderr, "pad write failed for %s\n", name);
                    fclose(of);
                    gguf_free(out);
                    return false;
                }
            }
        }
    }

    fclose(of);
    gguf_free(out);
    return true;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    if (argc < 2) {
        fprintf(stderr, "usage:\n"
                        "  llama-mergemoe calibrate --model <shard1.gguf> --corpus <file> --cal-tokens N --out <freq.bin>\n"
                        "  llama-mergemoe merge --model <shard1.gguf> --freq <freq.bin> --out <merged.gguf>\n");
        return 1;
    }

    const std::string cmd = argv[1];

    std::string model_path, corpus_path, freq_path, out_path;
    int cal_tokens = 10000;

    // scan and remove our custom args; leave the rest for common_params_parse
    std::vector<char *> rest;
    rest.push_back(argv[0]);
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model") {
            if (!take_arg(i, argc, argv, "--model", model_path)) { return 1; }
            rest.push_back(argv[i]); rest.push_back(argv[i + 1]); // pass through to common
            i++;
            continue;
        }
        if (a == "--corpus") {
            if (!take_arg(i, argc, argv, "--corpus", corpus_path)) { return 1; }
            i++;
            continue;
        }
        if (a == "--cal-tokens") {
            std::string v;
            if (!take_arg(i, argc, argv, "--cal-tokens", v)) { return 1; }
            cal_tokens = atoi(v.c_str());
            i++;
            continue;
        }
        if (a == "--out") {
            if (!take_arg(i, argc, argv, "--out", out_path)) { return 1; }
            i++;
            continue;
        }
        if (a == "--freq") {
            if (!take_arg(i, argc, argv, "--freq", freq_path)) { return 1; }
            i++;
            continue;
        }
        rest.push_back(argv[i]);
    }

    if (cmd == "calibrate") {
        if (model_path.empty() || corpus_path.empty() || out_path.empty()) {
            fprintf(stderr, "calibrate requires --model, --corpus and --out\n");
            return 1;
        }
        common_params params;
        common_init();
        const int rest_argc = (int) rest.size();
        if (!common_params_parse(rest_argc, rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
            return 1;
        }
        return run_calibrate(model_path, corpus_path, cal_tokens, out_path) ? 0 : 1;
    }

    if (cmd == "merge") {
        if (model_path.empty() || freq_path.empty() || out_path.empty()) {
            fprintf(stderr, "merge requires --model, --freq and --out\n");
            return 1;
        }
        return run_merge(model_path, freq_path, out_path) ? 0 : 1;
    }

    fprintf(stderr, "unknown command: %s\n", cmd.c_str());
    return 1;
}
