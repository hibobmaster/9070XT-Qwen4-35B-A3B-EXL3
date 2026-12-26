#include "cache/disk_prefix_store.hpp"
#include "cache/prefix_cache.hpp"
#include "core/hip_utils.hpp"
#include "model/qwen4_model.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace qwen4;

namespace {

const std::string kBaseDir = "build/test_disk_cache_nvme";

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void clean_dir(const std::string& p) {
    std::error_code ec;
    fs::remove_all(p, ec);
}

size_t get_rss_bytes() {
    std::ifstream ifs("/proc/self/statm");
    size_t vsize = 0, rss = 0;
    if (ifs >> vsize >> rss) {
        return rss * static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    }
    return 0;
}

size_t get_vram_used_bytes() {
    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    return total_b - free_b;
}

bool same_tokens(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

std::vector<int32_t> make_seq(size_t len, int32_t seed) {
    std::vector<int32_t> s(len);
    for (size_t i = 0; i < len; ++i) {
        s[i] = static_cast<int32_t>(100 + ((static_cast<uint64_t>(i) * 131 + static_cast<uint64_t>(seed) * 977) % 5000));
    }
    return s;
}

// Build a Qwen4 ChatML conversation prompt with reasoning effort directive & >= 300 tokens
std::vector<int32_t> make_effort_chat_prompt(const char* effort_name, int extra_repeats, bool include_tail_gen = true) {
    // Exact Qwen4 ChatML tokens matching PrefixCache::build_canonical
    constexpr int32_t kImStart = 248045;
    constexpr int32_t kImEnd   = 248046;
    constexpr int32_t kThinkS  = 248068;
    constexpr int32_t kThinkE  = 248069;
    constexpr int32_t kSystem  = 8678;
    constexpr int32_t kAsst    = 74455;
    constexpr int32_t kUser    = 846;
    constexpr int32_t kNL      = 198;
    constexpr int32_t kDot     = 13;
    constexpr int32_t kPhrase[6] = {24342, 286, 4879, 369, 716, 310};
    constexpr int32_t kOff = 974, kLow = 3238, kHigh = 1496;

    auto push_effort = [&](std::vector<int32_t>& out, const char* e) {
        out.insert(out.end(), {kImStart, kSystem, kNL});
        for (int32_t t : kPhrase) out.push_back(t);
        if (std::strcmp(e, "off") == 0) out.push_back(kOff);
        else if (std::strcmp(e, "low") == 0) out.push_back(kLow);
        else out.push_back(kHigh);
        out.insert(out.end(), {kDot, kImEnd, kNL});
    };

    std::vector<int32_t> p;
    push_effort(p, effort_name);
    p.insert(p.end(), {kImStart, kSystem, kNL});
    for (int i = 0; i < extra_repeats; ++i) {
        p.push_back(1000 + (i % 50));
        p.push_back(2000 + (i % 70));
        p.push_back(3000 + (i % 90));
    }
    p.insert(p.end(), {kImEnd, kNL});
    p.insert(p.end(), {kImStart, kUser, kNL, 401, 402, 403, 404, 405, kImEnd, kNL});
    if (include_tail_gen) {
        p.insert(p.end(), {kImStart, kAsst, kNL, kThinkS});
        if (std::strcmp(effort_name, "off") == 0) {
            p.push_back(kThinkE);
        }
    }
    return p;
}

GenerateOptions greedy_opts(int max_new, bool use_pc = true) {
    GenerateOptions o;
    o.max_new_tokens = max_new;
    o.use_hip_graph = true;
    o.use_prefix_cache = use_pc;
    o.use_batched_prefill = true;
    o.use_speculative_decode = true;
    o.sampling.temperature = 0.0f;
    o.sampling.presence_penalty = 0.0f;
    o.sampling.repetition_penalty = 1.0f;
    return o;
}

size_t count_files_with_ext(const fs::path& dir, const std::string& ext) {
    size_t n = 0;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return 0;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file(ec) && e.path().extension() == ext) ++n;
    }
    return n;
}

std::string find_first_file_with_ext(const fs::path& dir, const std::string& ext) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return {};
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file(ec) && e.path().extension() == ext) return e.path().string();
    }
    return {};
}

bool flip_one_byte(const std::string& path, off_t offset) {
    std::fstream fs_io(path, std::ios::in | std::ios::out | std::ios::binary);
    if (!fs_io) return false;
    fs_io.seekg(offset);
    char b = 0;
    if (!fs_io.read(&b, 1)) return false;
    b = static_cast<char>(b ^ 0x5A);
    fs_io.seekp(offset);
    fs_io.write(&b, 1);
    fs_io.flush();
    return static_cast<bool>(fs_io);
}

// ============================================================================
// Suite 1A: Unit-level 11-layer (10 QSA + 1 MTP) e05aa88 lag & bit-exactness
// ============================================================================
void test_unit_mtp_lag_superblocks() {
    std::printf("\n=== Suite 1A: Unit 11-Layer (10 QSA + 1 MTP) Superblock Lag & Bit-Exactness ===\n");
    const std::string dir = kBaseDir + "/suite1_unit";
    clean_dir(dir);

    constexpr int kLayers = 11;
    constexpr int kPageTokens = 16;
    constexpr int kMaxPages = 64;
    constexpr size_t kKvPageBytes = 4608;
    constexpr int kIdxBlocksPerPage = 4;
    constexpr size_t kSlabBytes = 64508416;  // ~61.52 MiB

    std::vector<Int4Group32*> k_ptrs(kLayers), v_ptrs(kLayers);
    std::vector<Int8Vec128*> idx_ptrs(kLayers);
    const size_t kv_groups = static_cast<size_t>(kMaxPages) * (kKvPageBytes / sizeof(Int4Group32));
    for (int l = 0; l < kLayers; ++l) {
        HIP_CHECK(hipMalloc(&k_ptrs[l], kv_groups * sizeof(Int4Group32)));
        HIP_CHECK(hipMalloc(&v_ptrs[l], kv_groups * sizeof(Int4Group32)));
        HIP_CHECK(hipMalloc(&idx_ptrs[l], static_cast<size_t>(kMaxPages) * kIdxBlocksPerPage * sizeof(Int8Vec128)));
    }
    Int4Group32** d_k_arr = nullptr;
    Int4Group32** d_v_arr = nullptr;
    Int8Vec128** d_idx_arr = nullptr;
    HIP_CHECK(hipMalloc(&d_k_arr, kLayers * sizeof(Int4Group32*)));
    HIP_CHECK(hipMalloc(&d_v_arr, kLayers * sizeof(Int4Group32*)));
    HIP_CHECK(hipMalloc(&d_idx_arr, kLayers * sizeof(Int8Vec128*)));
    HIP_CHECK(hipMemcpy(d_k_arr, k_ptrs.data(), kLayers * sizeof(Int4Group32*), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_v_arr, v_ptrs.data(), kLayers * sizeof(Int4Group32*), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_idx_arr, idx_ptrs.data(), kLayers * sizeof(Int8Vec128*), hipMemcpyHostToDevice));

    uint8_t* d_slab = nullptr;
    HIP_CHECK(hipMalloc(&d_slab, kSlabBytes));
    std::vector<uint8_t> h_slab_a(kSlabBytes), h_slab_b(kSlabBytes), h_slab_out(kSlabBytes);
    for (size_t i = 0; i < kSlabBytes; i += 4096) {
        h_slab_a[i] = static_cast<uint8_t>((i / 4096 + 17) & 0xFF);
        h_slab_b[i] = static_cast<uint8_t>((i / 4096 + 91) & 0xFF);
    }

    auto fill_pattern = [&](const std::vector<int32_t>& pages, uint8_t tag) {
        std::vector<uint8_t> kv(kKvPageBytes);
        std::vector<uint8_t> idx(static_cast<size_t>(kIdxBlocksPerPage) * sizeof(Int8Vec128));
        for (int l = 0; l < kLayers; ++l) {
            for (size_t pi = 0; pi < pages.size(); ++pi) {
                const int32_t phys = pages[pi];
                for (size_t j = 0; j < kv.size(); ++j) kv[j] = static_cast<uint8_t>((tag + l * 13 + pi * 7 + j) & 0xFF);
                for (size_t j = 0; j < idx.size(); ++j) idx[j] = static_cast<uint8_t>((tag + l * 29 + pi * 3 + j) & 0xFF);
                HIP_CHECK(hipMemcpy(reinterpret_cast<uint8_t*>(k_ptrs[l]) + phys * kKvPageBytes, kv.data(), kv.size(), hipMemcpyHostToDevice));
                for (auto& x : kv) x ^= 0x3C;
                HIP_CHECK(hipMemcpy(reinterpret_cast<uint8_t*>(v_ptrs[l]) + phys * kKvPageBytes, kv.data(), kv.size(), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(reinterpret_cast<uint8_t*>(idx_ptrs[l]) + phys * idx.size(), idx.data(), idx.size(), hipMemcpyHostToDevice));
            }
        }
    };

    auto verify_pattern = [&](const std::vector<int32_t>& pages, uint8_t tag) -> bool {
        std::vector<uint8_t> exp_kv(kKvPageBytes), got_kv(kKvPageBytes);
        std::vector<uint8_t> exp_idx(static_cast<size_t>(kIdxBlocksPerPage) * sizeof(Int8Vec128)), got_idx(exp_idx.size());
        for (int l = 0; l < kLayers; ++l) {
            for (size_t pi = 0; pi < pages.size(); ++pi) {
                const int32_t phys = pages[pi];
                for (size_t j = 0; j < exp_kv.size(); ++j) exp_kv[j] = static_cast<uint8_t>((tag + l * 13 + pi * 7 + j) & 0xFF);
                HIP_CHECK(hipMemcpy(got_kv.data(), reinterpret_cast<uint8_t*>(k_ptrs[l]) + phys * kKvPageBytes, got_kv.size(), hipMemcpyDeviceToHost));
                if (got_kv != exp_kv) return false;
                for (auto& x : exp_kv) x ^= 0x3C;
                HIP_CHECK(hipMemcpy(got_kv.data(), reinterpret_cast<uint8_t*>(v_ptrs[l]) + phys * kKvPageBytes, got_kv.size(), hipMemcpyDeviceToHost));
                if (got_kv != exp_kv) return false;
                for (size_t j = 0; j < exp_idx.size(); ++j) exp_idx[j] = static_cast<uint8_t>((tag + l * 29 + pi * 3 + j) & 0xFF);
                HIP_CHECK(hipMemcpy(got_idx.data(), reinterpret_cast<uint8_t*>(idx_ptrs[l]) + phys * got_idx.size(), got_idx.size(), hipMemcpyDeviceToHost));
                if (got_idx != exp_idx) return false;
            }
        }
        return true;
    };

    DiskStoreConfig dcfg;
    dcfg.dir = dir;
    dcfg.max_bytes = 2ULL << 30;
    dcfg.model_fingerprint = "unit_test_11L";
    dcfg.num_kv_layers = kLayers;
    dcfg.page_tokens = kPageTokens;
    dcfg.recurrent_slab_bytes = kSlabBytes;
    dcfg.kv_page_bytes_per_layer = kKvPageBytes;
    dcfg.idx_blocks_per_page = kIdxBlocksPerPage;
    dcfg.d_k_layer_ptrs = d_k_arr;
    dcfg.d_v_layer_ptrs = d_v_arr;
    dcfg.d_idx_layer_ptrs = d_idx_arr;

    DiskPrefixStore store;
    store.init(dcfg);
    CHECK(store.is_open());
    CHECK(store.num_finalized_blocks(256) == 0);
    CHECK(store.num_finalized_blocks(257) == 1);
    CHECK(store.num_finalized_blocks(512) == 1);
    CHECK(store.num_finalized_blocks(513) == 2);

    // 1. Save L=256 (exact page/superblock boundary): must have 0 finalized superblocks!
    auto tok256 = make_seq(256, 1);
    std::vector<int32_t> pages_a(16);
    for (int i = 0; i < 16; ++i) pages_a[i] = 3 + i * 2;  // non-contiguous!
    fill_pattern(pages_a, 0x11);
    uint64_t id256 = store.save_checkpoint(tok256.data(), 256, pages_a, h_slab_a.data(),
                                           1, 0, true, false, -1, true, {}, false, nullptr, true);
    CHECK(id256 != 0);
    CHECK(store.stats().active_superblocks == 0);
    CHECK(count_files_with_ext(fs::path(dir) / "blocks", ".blk") == 0);

    // 2. Branch L=300 with tok_A vs tok_B at position 256 -> MUST create 2 distinct superblocks!
    auto tok300_a = tok256;
    tok300_a.resize(300, 777);
    tok300_a[256] = 11111;
    auto tok300_b = tok256;
    tok300_b.resize(300, 777);
    tok300_b[256] = 22222;
    std::vector<int32_t> pages300_a(19), pages300_b(19);
    for (int i = 0; i < 19; ++i) { pages300_a[i] = i; pages300_b[i] = 40 + i; }

    fill_pattern(pages300_a, 0x22);
    uint64_t id_a = store.save_checkpoint(tok300_a.data(), 300, pages300_a, h_slab_a.data(),
                                          2, 0, true, false, -1, true, {}, false, nullptr, true);
    fill_pattern(pages300_b, 0x55);
    uint64_t id_b = store.save_checkpoint(tok300_b.data(), 300, pages300_b, h_slab_b.data(),
                                          3, 0, true, false, -1, true, {}, false, nullptr, true);
    CHECK(id_a != 0 && id_b != 0);
    CHECK(store.stats().active_superblocks == 2);
    CHECK(count_files_with_ext(fs::path(dir) / "blocks", ".blk") == 2);

    // 3. Restore A and B into completely different physical pages and verify bit-exactness across all 11 layers!
    std::vector<int32_t> dst_a(19), dst_b(19);
    for (int i = 0; i < 19; ++i) { dst_a[i] = 63 - i; dst_b[i] = 19 + i; }
    for (int l = 0; l < kLayers; ++l) {
        HIP_CHECK(hipMemset(k_ptrs[l], 0, kv_groups * sizeof(Int4Group32)));
        HIP_CHECK(hipMemset(v_ptrs[l], 0, kv_groups * sizeof(Int4Group32)));
        HIP_CHECK(hipMemset(idx_ptrs[l], 0, static_cast<size_t>(kMaxPages) * kIdxBlocksPerPage * sizeof(Int8Vec128)));
    }
    HIP_CHECK(hipMemset(d_slab, 0, kSlabBytes));
    CHECK(store.restore_checkpoint(id_a, dst_a, d_slab, nullptr));
    HIP_CHECK(hipMemcpy(h_slab_out.data(), d_slab, kSlabBytes, hipMemcpyDeviceToHost));
    CHECK(h_slab_out == h_slab_a);
    CHECK(verify_pattern(dst_a, 0x22));

    HIP_CHECK(hipMemset(d_slab, 0, kSlabBytes));
    CHECK(store.restore_checkpoint(id_b, dst_b, d_slab, nullptr));
    HIP_CHECK(hipMemcpy(h_slab_out.data(), d_slab, kSlabBytes, hipMemcpyDeviceToHost));
    CHECK(h_slab_out == h_slab_b);
    CHECK(verify_pattern(dst_b, 0x55));

    // 4. Async save race regression: has_checkpoint, update_continuation, and touch_checkpoint
    //    called immediately while the ~61.5 MiB background save is still in flight must not
    //    drop metadata or journal updates before execute_write_task commits ckpts_[id_async].
    auto tok_async = make_seq(280, 99);
    std::vector<int32_t> pages_async(18);
    for (int i = 0; i < 18; ++i) pages_async[i] = i;
    fill_pattern(pages_async, 0x77);
    const std::vector<int32_t> expected_cont = {901, 902, 903, 904};
    uint64_t id_async = store.save_checkpoint(
        tok_async.data(), tok_async.size(), pages_async, h_slab_a.data(),
        4, 0, false, false, -1, true, {}, false, nullptr, /*sync_writer=*/false);
    CHECK(id_async != 0);
    CHECK(store.has_checkpoint(id_async));
    store.update_continuation(id_async, expected_cont, /*hit_stop_token=*/true);
    store.touch_checkpoint(id_async, 99, 5, /*is_priority_boundary=*/true,
                           /*has_next_tok=*/true, 901, /*is_deterministic=*/true);
    store.reset();

    {
        auto recovered = store.init(dcfg);
        auto it = std::find_if(recovered.begin(), recovered.end(),
                               [&](const DiskCheckpointRecord& r) { return r.ckpt_id == id_async; });
        CHECK(it != recovered.end());
        if (it != recovered.end()) {
            CHECK(it->is_deterministic);
            CHECK(same_tokens(it->det_continuation, expected_cont));
            CHECK(it->det_hit_stop);
            CHECK(it->last_used_tick == 99);
            CHECK(it->hit_count == 5);
            CHECK(it->is_priority_boundary);
            CHECK(it->has_next_tok && it->next_tok == 901);
        }
    }

    store.reset();
    HIP_CHECK(hipFree(d_slab));
    HIP_CHECK(hipFree(d_k_arr));
    HIP_CHECK(hipFree(d_v_arr));
    HIP_CHECK(hipFree(d_idx_arr));
    for (int l = 0; l < kLayers; ++l) {
        HIP_CHECK(hipFree(k_ptrs[l]));
        HIP_CHECK(hipFree(v_ptrs[l]));
        HIP_CHECK(hipFree(idx_ptrs[l]));
    }
    std::printf("[PASS] Suite 1A complete (failures=%d)\n", g_failures);
}

// ============================================================================
// Suite 1B: Full 40-Layer Engine Greedy Parity (Aligned + Unaligned + Branch)
// ============================================================================
void test_engine_parity() {
    std::printf("\n=== Suite 1B: 40-Layer Engine Greedy Parity (L=256, 273, 512, 1037, 256->300) ===\n");
    const std::string dir = kBaseDir + "/suite1_engine";
    clean_dir(dir);

    Qwen4ModelConfig cfg;
    cfg.max_seq_len = 2048;
    cfg.prefix_cache.enabled = true;
    cfg.prefix_cache.max_snapshots = 8;
    cfg.prefix_cache.disk_cache_dir = dir;
    cfg.prefix_cache.min_disk_prefix_tokens = 256;
    cfg.prefix_cache.checkpoint_interval = 0;

    Qwen4DecodeEngine engine;
    engine.init_synthetic_40layer(cfg);

    for (size_t L : {size_t(256), size_t(273), size_t(512), size_t(1037)}) {
        auto prefix = make_seq(L, static_cast<int32_t>(L));
        auto extended = prefix;
        auto suffix = make_seq(20, static_cast<int32_t>(L + 99));
        extended.insert(extended.end(), suffix.begin(), suffix.end());

        // Cold baseline on extended prompt
        auto cold = engine.generate_with_stats(extended, greedy_opts(16, /*use_pc=*/false));

        // Save prefix checkpoint to Tier-2 NVMe
        engine.clear_prefix_cache(true);
        (void)engine.generate_with_stats(prefix, greedy_opts(4, /*use_pc=*/true));
        engine.wait_prefix_disk_idle();
        engine.clear_prefix_cache_ram_only();

        // Restore prefix from Tier-2 NVMe and run 20-token suffix extension + 16-token greedy decode
        auto warm = engine.generate_with_stats(extended, greedy_opts(16, /*use_pc=*/true));
        CHECK(warm.cache_tier == PrefixMatchResult::Tier::Tier2Disk);
        CHECK(warm.cached_tokens == L);
        CHECK(warm.prefilled_tokens == 20);
        CHECK(same_tokens(cold.tokens, warm.tokens));
        std::printf("  L=%4zu -> +20 ext | tier=%d cached=%zu/%zu parity=%s\n",
                    L, static_cast<int>(warm.cache_tier), warm.cached_tokens, extended.size(),
                    same_tokens(cold.tokens, warm.tokens) ? "OK" : "MISMATCH");
    }

    // Branch test L=256 -> L=300 (tok_A != tok_B at position 256)
    engine.clear_prefix_cache(true);
    auto base256 = make_seq(256, 42);
    auto branch_a = base256; branch_a.resize(300, 333); branch_a[256] = 1001;
    auto branch_b = base256; branch_b.resize(300, 444); branch_b[256] = 2002;
    auto ext_a = branch_a; ext_a.insert(ext_a.end(), {50, 51, 52, 53, 54});
    auto ext_b = branch_b; ext_b.insert(ext_b.end(), {60, 61, 62, 63, 64});

    auto cold_a = engine.generate_with_stats(ext_a, greedy_opts(12, false));
    auto cold_b = engine.generate_with_stats(ext_b, greedy_opts(12, false));

    (void)engine.generate_with_stats(branch_a, greedy_opts(4, true));
    (void)engine.generate_with_stats(branch_b, greedy_opts(4, true));
    engine.wait_prefix_disk_idle();
    engine.clear_prefix_cache_ram_only();

    auto warm_a = engine.generate_with_stats(ext_a, greedy_opts(12, true));
    auto warm_b = engine.generate_with_stats(ext_b, greedy_opts(12, true));
    CHECK(warm_a.cache_tier == PrefixMatchResult::Tier::Tier2Disk);
    CHECK(warm_b.cache_tier == PrefixMatchResult::Tier::Tier2Disk);
    CHECK(same_tokens(cold_a.tokens, warm_a.tokens));
    CHECK(same_tokens(cold_b.tokens, warm_b.tokens));
    std::printf("[PASS] Suite 1B complete (failures=%d)\n", g_failures);
}

// ============================================================================
// Suite 2: Multi-Session Thrash Rescue (max_kv_pages Exhaustion)
// ============================================================================
void test_thrash_rescue() {
    std::printf("\n=== Suite 2: Multi-Session Thrash Rescue (max_kv_pages Exhaustion) ===\n");
    const std::string dir = kBaseDir + "/suite2_thrash";
    clean_dir(dir);

    auto sess_a = make_seq(700, 101);
    auto sess_b = make_seq(700, 202);
    auto make_turn = [](const std::vector<int32_t>& base, int turn) {
        auto v = base;
        for (int i = 0; i < 12; ++i) v.push_back(7000 + turn * 31 + i);
        return v;
    };

    // Baseline: NO disk cache, max_seq_len = 1024 (64 pages), A (~45p) + B (~45p) > 64p!
    std::vector<std::vector<int32_t>> base_outs;
    {
        Qwen4ModelConfig cfg;
        cfg.max_seq_len = 1024;
        cfg.prefix_cache.enabled = true;
        cfg.prefix_cache.max_snapshots = 2;
        cfg.prefix_cache.checkpoint_interval = 0;
        Qwen4DecodeEngine eng;
        eng.init_synthetic_40layer(cfg);
        eng.reset_prefix_cache_stats();
        for (int r = 0; r < 3; ++r) {
            base_outs.push_back(eng.generate_with_stats(make_turn(sess_a, r), greedy_opts(8, true)).tokens);
            base_outs.push_back(eng.generate_with_stats(make_turn(sess_b, r), greedy_opts(8, true)).tokens);
        }
        auto st = eng.prefix_cache_stats();
        std::printf("  Baseline (no disk): hits=%llu/%llu (token_hit=%.1f%%)\n",
                    static_cast<unsigned long long>(st.prefix_hits),
                    static_cast<unsigned long long>(st.total_requests),
                    st.token_hit_rate());
        CHECK(st.prefix_hits == 0);
    }

    // With Tier-2 NVMe cache: save A & B base sessions, then interleave A <-> B <-> A <-> B!
    {
        Qwen4ModelConfig cfg;
        cfg.max_seq_len = 1024;
        cfg.prefix_cache.enabled = true;
        cfg.prefix_cache.max_snapshots = 2;
        cfg.prefix_cache.disk_cache_dir = dir;
        cfg.prefix_cache.min_disk_prefix_tokens = 256;
        cfg.prefix_cache.checkpoint_interval = 0;
        Qwen4DecodeEngine eng;
        eng.init_synthetic_40layer(cfg);
        // Prime both base sessions
        (void)eng.generate_with_stats(sess_a, greedy_opts(4, true));
        (void)eng.generate_with_stats(sess_b, greedy_opts(4, true));
        eng.wait_prefix_disk_idle();
        eng.reset_prefix_cache_stats();

        size_t idx = 0;
        size_t t2_hits = 0;
        for (int r = 0; r < 3; ++r) {
            auto ra = eng.generate_with_stats(make_turn(sess_a, r), greedy_opts(8, true));
            auto rb = eng.generate_with_stats(make_turn(sess_b, r), greedy_opts(8, true));
            if (ra.cache_tier == PrefixMatchResult::Tier::Tier2Disk) ++t2_hits;
            if (rb.cache_tier == PrefixMatchResult::Tier::Tier2Disk) ++t2_hits;
            CHECK(same_tokens(ra.tokens, base_outs[idx++]));
            CHECK(same_tokens(rb.tokens, base_outs[idx++]));
        }
        auto st = eng.prefix_cache_stats();
        std::printf("  Tier-2 NVMe:        tier2_hits=%llu/%llu (token_hit=%.1f%%, req_hit=%.1f%%)\n",
                    static_cast<unsigned long long>(st.tier2_disk_hits),
                    static_cast<unsigned long long>(st.total_requests),
                    st.token_hit_rate(), st.request_hit_rate());
        CHECK(st.request_hit_rate() > 95.0);
        CHECK(t2_hits >= 5);
    }
    std::printf("[PASS] Suite 2 complete (failures=%d)\n", g_failures);
}

// ============================================================================
// Suite 3: Cross-Restart, Effort-Splice, Continuation Replay, Cross-Ctx, Scope
// ============================================================================
void test_restart_effort_and_scopes() {
    std::printf("\n=== Suite 3: Cross-Restart, Effort-Splice, Cross-Ctx & Lease Scope Isolation ===\n");
    const std::string dir = kBaseDir + "/suite3_restart";
    clean_dir(dir);

    auto chat_low = make_effort_chat_prompt("low", 110);   // > 340 tokens
    auto chat_high = make_effort_chat_prompt("high", 110);
    auto chat_off = make_effort_chat_prompt("off", 110);
    std::vector<int32_t> saved_tokens;

    // Engine 1: max_seq_len = 2048
    {
        Qwen4ModelConfig cfg;
        cfg.max_seq_len = 2048;
        cfg.prefix_cache.enabled = true;
        cfg.prefix_cache.max_snapshots = 4;
        cfg.prefix_cache.disk_cache_dir = dir;
        cfg.prefix_cache.min_disk_prefix_tokens = 256;
        cfg.prefix_cache.disk_tier_hysteresis_tokens = 128;
        Qwen4DecodeEngine eng1;
        eng1.init_synthetic_40layer(cfg);
        auto r1 = eng1.generate_with_stats(chat_low, greedy_opts(12, true));
        saved_tokens = r1.tokens;
        eng1.wait_prefix_disk_idle();
        CHECK(eng1.prefix_cache_stats().disk_snapshots_saved >= 1);
    }

    // Engine 2: NEW engine instance with different max_seq_len = 4096 (cross-ctx reuse!)
    {
        Qwen4ModelConfig cfg;
        cfg.max_seq_len = 4096;
        cfg.prefix_cache.enabled = true;
        cfg.prefix_cache.max_snapshots = 4;
        cfg.prefix_cache.disk_cache_dir = dir;
        cfg.prefix_cache.min_disk_prefix_tokens = 256;
        cfg.prefix_cache.disk_tier_hysteresis_tokens = 128;
        Qwen4DecodeEngine eng2;
        eng2.init_synthetic_40layer(cfg);
        CHECK(eng2.prefix_cache_stats().disk_snapshots_active >= 1);

        // Exact prompt -> zero-GPU continuation replay straight from Tier-2 metadata!
        auto r_exact = eng2.generate_with_stats(chat_low, greedy_opts(12, true));
        CHECK(r_exact.cache_tier == PrefixMatchResult::Tier::Tier2Disk);
        CHECK(r_exact.continuation_replayed);
        CHECK(same_tokens(r_exact.tokens, saved_tokens));

        // Effort switch low -> high across restart!
        eng2.clear_prefix_cache_ram_only();
        auto r_high = eng2.generate_with_stats(chat_high, greedy_opts(8, true));
        CHECK(r_high.cache_tier == PrefixMatchResult::Tier::Tier2Disk);
        CHECK(r_high.effort_spliced);

        // Effort switch -> off across restart!
        eng2.clear_prefix_cache_ram_only();
        auto r_off = eng2.generate_with_stats(chat_off, greedy_opts(8, true));
        CHECK(r_off.cache_tier == PrefixMatchResult::Tier::Tier2Disk);
        CHECK(r_off.effort_spliced);
    }

    // Lease Scope Isolation
    const std::string scope_base = kBaseDir + "/suite3_scopes";
    clean_dir(scope_base);
    {
        Qwen4ModelConfig cfg;
        cfg.max_seq_len = 1024;
        cfg.prefix_cache.enabled = true;
        cfg.prefix_cache.max_snapshots = 4;
        cfg.prefix_cache.min_disk_prefix_tokens = 256;
        Qwen4DecodeEngine eng;
        eng.init_synthetic_40layer(cfg);
        auto prompt = make_seq(320, 77);

        const std::string sa(64, 'a');
        const std::string sb(64, 'b');

        // Scope A writes checkpoint
        eng.set_prefix_disk_scope(sa, true, scope_base);
        (void)eng.generate_with_stats(prompt, greedy_opts(6, true));
        eng.wait_prefix_disk_idle();
        CHECK(eng.prefix_cache_stats().disk_snapshots_saved >= 1);

        // Scope B must miss!
        eng.clear_prefix_cache();
        eng.set_prefix_disk_scope(sb, true, scope_base);
        auto rb = eng.generate_with_stats(prompt, greedy_opts(6, true));
        CHECK(rb.cache_tier == PrefixMatchResult::Tier::None);

        // Unscoped / disabled must miss AND write nothing!
        eng.clear_prefix_cache();
        eng.set_prefix_disk_scope("", false, scope_base);
        auto ru = eng.generate_with_stats(prompt, greedy_opts(6, true));
        CHECK(ru.cache_tier == PrefixMatchResult::Tier::None);
        CHECK(!eng.has_prefix_disk_cache());

        // Returning to Scope A must hit Tier-2!
        eng.clear_prefix_cache();
        eng.set_prefix_disk_scope(sa, true, scope_base);
        auto ra2 = eng.generate_with_stats(prompt, greedy_opts(6, true));
        CHECK(ra2.cache_tier == PrefixMatchResult::Tier::Tier2Disk);
    }
    std::printf("[PASS] Suite 3 complete (failures=%d)\n", g_failures);
}

// ============================================================================
// Suite 4: Vision Keys, KvStream, LRU Quota Eviction, & Corruption Resilience
// ============================================================================
void test_vision_kvstream_eviction_and_corruption() {
    std::printf("\n=== Suite 4: Vision Keys, KvStream, LRU Eviction & CRC32C Corruption ===\n");

    // 4A. Multimodal Vision keys
    const std::string dir_vis = kBaseDir + "/suite4_vision";
    clean_dir(dir_vis);
    {
        Qwen4ModelConfig cfg;
        cfg.max_seq_len = 1024;
        cfg.prefix_cache.enabled = true;
        cfg.prefix_cache.max_snapshots = 4;
        cfg.prefix_cache.disk_cache_dir = dir_vis;
        cfg.prefix_cache.min_disk_prefix_tokens = 256;
        Qwen4DecodeEngine eng;
        eng.init_synthetic_40layer(cfg);

        auto prompt = make_seq(300, 12);
        for (int k = 0; k < 16; ++k) prompt[100 + k] = 248056;  // <|image_pad|>
        VisualEmbedSpan sp1;
        sp1.start_pos = 100; sp1.grid_t = 1; sp1.grid_h_merged = 4; sp1.grid_w_merged = 4;
        sp1.content_hash = 0x1111222233334444ULL;
        sp1.embeds_fp16.assign(16 * 2048, 0x3C00);  // 1.0 in FP16
        VisualEmbedSpan sp2 = sp1;
        sp2.content_hash = 0x9999888877776666ULL;

        auto ext = prompt;
        ext.insert(ext.end(), {71, 72, 73, 74, 75, 76});

        auto o1 = greedy_opts(8, true); o1.visual_spans = {sp1};
        (void)eng.generate_with_stats(prompt, o1);
        eng.wait_prefix_disk_idle();
        eng.clear_prefix_cache_ram_only();

        auto o_same = greedy_opts(8, true); o_same.visual_spans = {sp1};
        auto r_same = eng.generate_with_stats(ext, o_same);
        CHECK(r_same.cache_tier == PrefixMatchResult::Tier::Tier2Disk);

        eng.clear_prefix_cache_ram_only();
        auto o_diff = greedy_opts(8, true); o_diff.visual_spans = {sp2};
        auto r_diff = eng.generate_with_stats(ext, o_diff);
        CHECK(r_diff.cache_tier == PrefixMatchResult::Tier::None);
    }

    // 4B. KvStream (kv_host_layers = 4)
    const std::string dir_kv = kBaseDir + "/suite4_kvstream";
    clean_dir(dir_kv);
    {
        Qwen4ModelConfig cfg;
        cfg.max_seq_len = 1024;
        cfg.kv_host_layers = 4;
        cfg.prefix_cache.enabled = true;
        cfg.prefix_cache.max_snapshots = 4;
        cfg.prefix_cache.disk_cache_dir = dir_kv;
        cfg.prefix_cache.min_disk_prefix_tokens = 256;
        Qwen4DecodeEngine eng;
        eng.init_synthetic_40layer(cfg);

        auto p = make_seq(300, 88);
        auto ext = p; ext.insert(ext.end(), {10, 20, 30, 40, 50});
        auto cold = eng.generate_with_stats(ext, greedy_opts(10, false));
        (void)eng.generate_with_stats(p, greedy_opts(4, true));
        eng.wait_prefix_disk_idle();
        eng.clear_prefix_cache_ram_only();
        auto warm = eng.generate_with_stats(ext, greedy_opts(10, true));
        CHECK(warm.cache_tier == PrefixMatchResult::Tier::Tier2Disk);
        CHECK(same_tokens(cold.tokens, warm.tokens));
    }

    // 4C. LRU Quota Eviction + Orphan .blk Removal
    const std::string dir_ev = kBaseDir + "/suite4_evict";
    clean_dir(dir_ev);
    {
        Qwen4ModelConfig cfg;
        cfg.max_seq_len = 1024;
        cfg.prefix_cache.enabled = true;
        cfg.prefix_cache.max_snapshots = 4;
        cfg.prefix_cache.disk_cache_dir = dir_ev;
        cfg.prefix_cache.disk_cache_max_bytes = 170ULL << 20;  // ~2.5 checkpoints (each ~65 MiB)
        cfg.prefix_cache.min_disk_prefix_tokens = 256;
        Qwen4DecodeEngine eng;
        eng.init_synthetic_40layer(cfg);

        for (int i = 0; i < 5; ++i) {
            auto p = make_seq(300, 500 + i);
            (void)eng.generate_with_stats(p, greedy_opts(4, true));
            eng.wait_prefix_disk_idle();
        }
        auto st = eng.prefix_cache_stats();
        std::printf("  LRU eviction: active=%zu saved=%llu evicted=%llu bytes=%.1f/%.1f MiB blocks=%zu\n",
                    st.disk_snapshots_active,
                    static_cast<unsigned long long>(st.disk_snapshots_saved),
                    static_cast<unsigned long long>(st.disk_snapshots_evicted),
                    st.disk_bytes_used / 1048576.0, st.disk_bytes_max / 1048576.0,
                    st.disk_superblocks_active);
        CHECK(st.disk_snapshots_evicted >= 2);
        CHECK(st.disk_bytes_used <= st.disk_bytes_max);
        CHECK(count_files_with_ext(fs::path(dir_ev) / "blocks", ".blk") == st.disk_superblocks_active);
    }

    // 4D. Corruption Resilience (1-byte flip in .blk AND 1-byte flip in .ckpt)
    const std::string dir_cor = kBaseDir + "/suite4_corrupt";
    clean_dir(dir_cor);
    {
        Qwen4ModelConfig cfg;
        cfg.max_seq_len = 1024;
        cfg.prefix_cache.enabled = true;
        cfg.prefix_cache.max_snapshots = 4;
        cfg.prefix_cache.disk_cache_dir = dir_cor;
        cfg.prefix_cache.min_disk_prefix_tokens = 256;
        Qwen4DecodeEngine eng;
        eng.init_synthetic_40layer(cfg);

        auto p = make_seq(300, 909);
        auto ext = p; ext.insert(ext.end(), {15, 16, 17, 18, 19, 20});
        auto cold = eng.generate_with_stats(ext, greedy_opts(10, false));

        // Corrupt .blk file
        (void)eng.generate_with_stats(p, greedy_opts(4, true));
        eng.wait_prefix_disk_idle();
        std::string blk = find_first_file_with_ext(fs::path(dir_cor) / "blocks", ".blk");
        CHECK(!blk.empty());
        CHECK(flip_one_byte(blk, 8192));
        eng.clear_prefix_cache_ram_only();
        auto r1 = eng.generate_with_stats(ext, greedy_opts(10, true));
        CHECK(r1.cache_tier == PrefixMatchResult::Tier::None);
        CHECK(same_tokens(cold.tokens, r1.tokens));
        CHECK(eng.prefix_cache_stats().disk_corruption_fallbacks >= 1);

        // Corrupt .ckpt file(s) so lookup strictly hits a corrupted checkpoint recurrent payload
        eng.clear_prefix_cache(true);
        (void)eng.generate_with_stats(p, greedy_opts(4, true));
        eng.wait_prefix_disk_idle();
        size_t flipped_ckpts = 0;
        for (const auto& e : fs::directory_iterator(fs::path(dir_cor) / "ckpts")) {
            if (e.is_regular_file() && e.path().extension() == ".ckpt") {
                CHECK(flip_one_byte(e.path().string(), 1024 * 1024));
                ++flipped_ckpts;
            }
        }
        CHECK(flipped_ckpts >= 1);
        eng.clear_prefix_cache_ram_only();
        auto r2 = eng.generate_with_stats(ext, greedy_opts(10, true));
        CHECK(r2.cache_tier == PrefixMatchResult::Tier::None);
        CHECK(same_tokens(cold.tokens, r2.tokens));
        CHECK(eng.prefix_cache_stats().disk_corruption_fallbacks >= 1);

        // Corrupt an "off"-root effort-spliced checkpoint (off -> high) to verify
        // max_total_tokens and step0_suppress_tok refresh cleanly on fallback.
        eng.clear_prefix_cache(true);
        auto chat_off_cor = make_effort_chat_prompt("off", 110);
        auto chat_high_cor = make_effort_chat_prompt("high", 110);
        auto cold_high_cor = eng.generate_with_stats(chat_high_cor, greedy_opts(32, false));
        (void)eng.generate_with_stats(chat_off_cor, greedy_opts(4, true));
        eng.wait_prefix_disk_idle();
        size_t flipped_eff_ckpts = 0;
        for (const auto& e : fs::directory_iterator(fs::path(dir_cor) / "ckpts")) {
            if (e.is_regular_file() && e.path().extension() == ".ckpt") {
                CHECK(flip_one_byte(e.path().string(), 1024 * 1024));
                ++flipped_eff_ckpts;
            }
        }
        CHECK(flipped_eff_ckpts >= 1);
        eng.clear_prefix_cache_ram_only();
        auto r3 = eng.generate_with_stats(chat_high_cor, greedy_opts(32, true));
        CHECK(r3.cache_tier == PrefixMatchResult::Tier::None);
        CHECK(!r3.effort_spliced);
        CHECK(same_tokens(cold_high_cor.tokens, r3.tokens));
    }
    std::printf("[PASS] Suite 4 complete (failures=%d)\n", g_failures);
}

// ============================================================================
// Suite 5: Page-Cache / RSS & Permanent VRAM Guardrail (2+ GiB Tier-2 I/O)
// ============================================================================
void test_rss_and_vram_guardrail() {
    std::printf("\n=== Suite 5: Page-Cache / RSS & Permanent VRAM Guardrail ===\n");
    const std::string dir = kBaseDir + "/suite5_guardrail";
    clean_dir(dir);

    Qwen4ModelConfig cfg;
    cfg.max_seq_len = 1024;
    cfg.prefix_cache.enabled = true;
    cfg.prefix_cache.max_snapshots = 4;
    cfg.prefix_cache.disk_cache_dir = dir;
    cfg.prefix_cache.min_disk_prefix_tokens = 256;
    cfg.prefix_cache.disk_cache_max_bytes = 2ULL << 30;
    cfg.prefix_cache.checkpoint_interval = 0;

    Qwen4DecodeEngine eng;
    eng.init_synthetic_40layer(cfg);

    // Warm up 1 checkpoint to initialize HIP graphs and pinned RAM pools
    auto warm_p = make_seq(300, 1);
    (void)eng.generate_with_stats(warm_p, greedy_opts(4, true));
    eng.wait_prefix_disk_idle();
    eng.clear_prefix_cache_ram_only();

    // Save 8 distinct checkpoints (~520 MiB on disk) before steady-state baseline check
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < 8; ++i) {
        prompts.push_back(make_seq(320, 1000 + i));
    }
    for (const auto& p : prompts) {
        (void)eng.generate_with_stats(p, greedy_opts(4, true));
        eng.wait_prefix_disk_idle();
        eng.clear_prefix_cache_ram_only();
    }

    const size_t rss_before = get_rss_bytes();
    const size_t vram_before = get_vram_used_bytes();

    // Perform 4 full cycles across all 8 checkpoints (~2.1 GiB of Tier-2 O_DIRECT reads!)
    for (int round = 0; round < 4; ++round) {
        for (const auto& p : prompts) {
            auto ext = p;
            ext.insert(ext.end(), {10, 11, 12, 13});
            auto r = eng.generate_with_stats(ext, greedy_opts(4, true));
            CHECK(r.cache_tier == PrefixMatchResult::Tier::Tier2Disk);
            eng.clear_prefix_cache_ram_only();
        }
    }

    const size_t rss_after = get_rss_bytes();
    const size_t vram_after = get_vram_used_bytes();
    const int64_t rss_delta_mib = (static_cast<int64_t>(rss_after) - static_cast<int64_t>(rss_before)) / (1024 * 1024);
    const int64_t vram_delta_b = static_cast<int64_t>(vram_after) - static_cast<int64_t>(vram_before);

    std::printf("  After >2 GiB O_DIRECT I/O: RSS delta=%lld MiB (limit <=32 MiB) | VRAM delta=%lld B (limit ==0 B)\n",
                static_cast<long long>(rss_delta_mib), static_cast<long long>(vram_delta_b));
    CHECK(vram_delta_b == 0);
    CHECK(rss_delta_mib <= 32);
    std::printf("[PASS] Suite 5 complete (failures=%d)\n", g_failures);
}

}  // namespace

int main() {
    print_device_summary(0);
    clean_dir(kBaseDir);
    fs::create_directories(kBaseDir);

    test_unit_mtp_lag_superblocks();
    test_engine_parity();
    test_thrash_rescue();
    test_restart_effort_and_scopes();
    test_vision_kvstream_eviction_and_corruption();
    test_rss_and_vram_guardrail();

    clean_dir(kBaseDir);
    if (g_failures > 0) {
        std::fprintf(stderr, "\n[FAILED] test_disk_prefix_cache had %d failure(s)!\n", g_failures);
        return 1;
    }
    std::printf("\n[ALL PASSED] test_disk_prefix_cache passed all 5 verification suites!\n");
    return 0;
}
