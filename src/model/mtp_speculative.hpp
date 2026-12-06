#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace qwen4 {

struct MtpConfig {
    int num_draft_tokens = 3;   // K = 3 drafts -> M = 4 parallel verify batch
    float temperature = 0.0f;   // 0.0 = exact greedy verification
};

struct MtpStepResult {
    std::vector<int32_t> accepted_tokens;  // 1 .. (K + 1) tokens accepted in one step
    int num_drafts_accepted = 0;
};

struct MtpStats {
    uint64_t total_steps = 0;
    uint64_t total_tokens = 0;
    uint64_t total_drafts_proposed = 0;
    uint64_t total_drafts_accepted = 0;

    double avg_tokens_per_step() const {
        return total_steps ? static_cast<double>(total_tokens) / total_steps : 0.0;
    }
    double acceptance_rate() const {
        return total_drafts_proposed
            ? static_cast<double>(total_drafts_accepted) / total_drafts_proposed
            : 0.0;
    }
};

// Native Multi-Token Prediction (mtp.layers.0) Speculative Decoding Controller.
// Guarantees mathematically lossless sampling equivalence via standard rejection sampling:
//   - Greedy mode (temp == 0): accepts draft[i] iff argmax(target_logits[i]) == draft[i],
//     then emits the target model's next token at the first mismatch (or bonus token if all match).
//   - Stochastic mode (temp > 0): accepts draft[i] with prob min(1, p_target / p_draft),
//     resampling from max(0, p_target - p_draft) on first rejection.
class MtpSpeculativeController {
public:
    explicit MtpSpeculativeController(const MtpConfig& cfg = {})
        : cfg_(cfg), rng_(42) {}

    // Greedy lossless verification of K draft tokens against (K+1) target argmax tokens.
    //   draft_tokens:  [K] tokens proposed by mtp.layers.0
    //   target_argmax: [K+1] argmax tokens from parallel M=(K+1) main-model verify pass
    MtpStepResult verify_greedy(
        const std::vector<int32_t>& draft_tokens,
        const std::vector<int32_t>& target_argmax);

    // Stochastic lossless rejection sampling for K draft tokens.
    MtpStepResult verify_stochastic(
        const std::vector<int32_t>& draft_tokens,
        const std::vector<float>& draft_probs,
        const std::vector<float>& target_probs_at_draft,
        const std::vector<int32_t>& fallback_tokens);

    const MtpStats& stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }

private:
    MtpConfig cfg_;
    MtpStats stats_{};
    std::mt19937 rng_;
};

}  // namespace qwen4
