#pragma once

#include <chrono>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "engine.hpp"

namespace llavon::ime::core::internal {

class HanziMapEngine;
class Tokenizer;
struct PaddingEntry;

class PredictionEngine final {
public:
    PredictionEngine(
        std::unique_ptr<BackendSession> backend,
        std::shared_ptr<const Tokenizer> tokenizer,
        std::shared_ptr<const HanziMapEngine> hanzi_map,
        std::shared_ptr<Logger> logger);
    ~PredictionEngine();

    PredictionEngine(PredictionEngine&&) noexcept;
    PredictionEngine& operator=(PredictionEngine&&) noexcept;
    PredictionEngine(const PredictionEngine&) = delete;
    PredictionEngine& operator=(const PredictionEngine&) = delete;

    void ready();
    void prefill(const std::u16string& context);
    std::vector<PredictResult> predict(
        const std::u16string& context,
        const std::vector<PaddingEntry>& padding,
        WordBoundary boundary = WordBoundary::right);

private:
    using Clock = std::chrono::steady_clock;

    std::vector<int> window_prompt(std::span<const int> context,
        std::span<const int> suffix = {}, std::size_t answer_tokens = 0);
    void reset() noexcept;
    std::vector<int> aligned_draft(std::span<const int> slots) const;
    void align_cache(const std::vector<int>& prompt, std::span<const int> draft = {},
        std::span<const std::size_t> rows = {});
    void decode_draft(std::span<const int> prefix, std::span<const int> draft,
        std::span<const std::size_t> rows);
    void rewind_cache(std::size_t position);
    void decode(std::span<const int> tokens, bool output = true);
    static std::vector<std::pair<int, float>> masked_predict(
        std::span<const int> candidates, std::span<const float> logits, std::size_t first_token);

    std::unique_ptr<BackendSession> backend_;
    std::shared_ptr<const Tokenizer> tokenizer_;
    std::shared_ptr<const HanziMapEngine> hanzi_map_;
    std::shared_ptr<Logger> logger_;
    std::vector<int> cached_;
    std::vector<int> window_;
    // Indexed by atomic Chinese slot, independently of literal BPE lengths.
    std::vector<int> draft_;
    std::vector<int> draft_slots_;
    bool logits_at_cache_end_ = false;
    Clock::time_point last_touch_ = Clock::time_point::min();
};

} // namespace llavon::ime::core::internal
