#include "model/mtp_speculative.hpp"
#include <stdexcept>

namespace qwen4 {

MtpStepResult MtpSpeculativeController::verify_greedy(
    const std::vector<int32_t>& draft_tokens,
    const std::vector<int32_t>& target_argmax)
{
    const size_t K = draft_tokens.size();
    if (target_argmax.size() != K + 1) {
        throw std::invalid_argument("verify_greedy: target_argmax must have size K + 1");
    }

    MtpStepResult res;
    res.accepted_tokens.reserve(K + 1);
    int accepted_drafts = 0;

    for (size_t i = 0; i < K; ++i) {
        if (target_argmax[i] == draft_tokens[i]) {
            res.accepted_tokens.push_back(draft_tokens[i]);
            ++accepted_drafts;
        } else {
            // First mismatch: emit exact target token and stop
            res.accepted_tokens.push_back(target_argmax[i]);
            break;
        }
    }

    // All K drafts accepted -> emit the (K+1)-th bonus token!
    if (static_cast<size_t>(accepted_drafts) == K) {
        res.accepted_tokens.push_back(target_argmax[K]);
    }

    res.num_drafts_accepted = accepted_drafts;
    ++stats_.total_steps;
    stats_.total_tokens += res.accepted_tokens.size();
    stats_.total_drafts_proposed += K;
    stats_.total_drafts_accepted += static_cast<uint64_t>(accepted_drafts);
    return res;
}

MtpStepResult MtpSpeculativeController::verify_stochastic(
    const std::vector<int32_t>& draft_tokens,
    const std::vector<float>& draft_probs,
    const std::vector<float>& target_probs_at_draft,
    const std::vector<int32_t>& fallback_tokens)
{
    const size_t K = draft_tokens.size();
    if (draft_probs.size() != K || target_probs_at_draft.size() != K || fallback_tokens.size() != K + 1) {
        throw std::invalid_argument("verify_stochastic: mismatched input sizes");
    }

    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    MtpStepResult res;
    res.accepted_tokens.reserve(K + 1);
    int accepted_drafts = 0;

    for (size_t i = 0; i < K; ++i) {
        float ratio = (draft_probs[i] > 1e-12f)
            ? (target_probs_at_draft[i] / draft_probs[i])
            : 1.0f;
        if (uni(rng_) <= ratio) {
            res.accepted_tokens.push_back(draft_tokens[i]);
            ++accepted_drafts;
        } else {
            res.accepted_tokens.push_back(fallback_tokens[i]);
            break;
        }
    }
    if (static_cast<size_t>(accepted_drafts) == K) {
        res.accepted_tokens.push_back(fallback_tokens[K]);
    }

    res.num_drafts_accepted = accepted_drafts;
    ++stats_.total_steps;
    stats_.total_tokens += res.accepted_tokens.size();
    stats_.total_drafts_proposed += K;
    stats_.total_drafts_accepted += static_cast<uint64_t>(accepted_drafts);
    return res;
}

}  // namespace qwen4
