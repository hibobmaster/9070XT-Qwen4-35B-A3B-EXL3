// Temporary prefill profiling helpers (enabled by QWEN4_QPROF=1 + --no-hip-graph).
// Event-based: every QProfScope records a start/end GPU event on its stream with
// no host sync in between, so the measured times are real GPU intervals and do
// not stall the launch pipeline.  qprof_dump_and_clear synchronizes once and
// reports per-name totals (nested scopes overlap; top-level scopes are disjoint).
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

namespace qwen4 {

inline thread_local bool qprof_on = false;
inline thread_local std::vector<hipEvent_t> qprof_ev_pool;
inline thread_local size_t qprof_ev_used = 0;
inline thread_local std::vector<std::pair<const char*, int>> qprof_pairs;  // (name, pair index)

inline void qprof_set_enabled(bool on) { qprof_on = on; }

inline int qprof_alloc_pair() {
    const int pair = static_cast<int>(qprof_ev_used++);
    while (static_cast<int>(qprof_ev_pool.size()) < (pair + 1) * 2) {
        hipEvent_t ev = nullptr;
        if (hipEventCreate(&ev) != hipSuccess) return -1;
        qprof_ev_pool.push_back(ev);
    }
    return pair;
}

struct QProfScope {
    const char* name;
    hipStream_t stream;
    int pair;
    bool on;
    QProfScope(const char* n, hipStream_t s) : name(n), stream(s), pair(-1), on(qprof_on) {
        if (!on) return;
        pair = qprof_alloc_pair();
        if (pair >= 0) (void)hipEventRecord(qprof_ev_pool[pair * 2], stream);
    }
    ~QProfScope() {
        if (!on || pair < 0) return;
        (void)hipEventRecord(qprof_ev_pool[pair * 2 + 1], stream);
        qprof_pairs.emplace_back(name, pair);
    }
};

inline void qprof_dump_and_clear(const char* tag) {
    if (!qprof_on || qprof_pairs.empty()) return;
    (void)hipDeviceSynchronize();
    std::unordered_map<std::string, double> ms;
    std::unordered_map<std::string, uint64_t> cnt;
    for (const auto& np : qprof_pairs) {
        float t = 0.0f;
        if (hipEventElapsedTime(&t, qprof_ev_pool[np.second * 2], qprof_ev_pool[np.second * 2 + 1]) == hipSuccess) {
            ms[np.first] += t;
            cnt[np.first] += 1;
        }
    }
    std::vector<std::pair<double, std::string>> v;
    double total = 0.0;
    for (const auto& kv : ms) {
        v.push_back({kv.second, kv.first});
        total += kv.second;
    }
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::printf("[QPROF %s] sum=%.1f ms\n", tag, total);
    for (const auto& p : v) {
        const uint64_t n = cnt[p.second];
        std::printf("  %-22s %8.1f ms  %6.1f%%  n=%llu  avg=%.2f\n", p.second.c_str(), p.first,
                    total > 0.0 ? 100.0 * p.first / total : 0.0, static_cast<unsigned long long>(n),
                    p.first / static_cast<double>(n));
    }
    std::fflush(stdout);
    qprof_pairs.clear();
    qprof_ev_used = 0;
}

}  // namespace qwen4
