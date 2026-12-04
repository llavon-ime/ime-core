#include "prediction_engine.hpp"

#include "../bopomofo/bopomofo.hpp"
#include "tokenizer.hpp"
#include "slot_alignment.hpp"

#include <ime-core/logger.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <stdexcept>
#include <utility>
#include <utf8/cpp20.h>

namespace llavon::ime::core::internal {

PredictionEngine::PredictionEngine(
    std::unique_ptr<BackendSession> backend,
    std::shared_ptr<const Tokenizer> tokenizer,
    std::shared_ptr<const HanziMapEngine> hanzi_map,
    std::shared_ptr<Logger> logger)
    : backend_(std::move(backend)),
      tokenizer_(std::move(tokenizer)),
      hanzi_map_(std::move(hanzi_map)),
      logger_(std::move(logger)) {
    if (!backend_ || !tokenizer_ || !hanzi_map_ || !logger_) {
        throw std::invalid_argument("prediction engine dependencies are required");
    }
}

PredictionEngine::~PredictionEngine() = default;
PredictionEngine::PredictionEngine(PredictionEngine&&) noexcept = default;
PredictionEngine& PredictionEngine::operator=(PredictionEngine&&) noexcept = default;

void PredictionEngine::ready() {
    const auto now = Clock::now();
    if (last_touch_ != Clock::time_point::min() &&
        now - last_touch_ < std::chrono::milliseconds(500)) {
        return;
    }
    backend_->ready();
    last_touch_ = Clock::now();
}

void PredictionEngine::prefill(const std::u16string& context) {
    const auto start = Clock::now();
    const auto context_tokens = tokenizer_->tokenize_context(context);
    const auto prompt = window_prompt(context_tokens);
    if (prompt.size() <= cached_.size() &&
        std::equal(prompt.begin(), prompt.end(), cached_.begin())) {
        return;
    }
    try {
        align_cache(prompt);
    } catch (...) {
        reset();
        throw;
    }

    const auto elapsed = std::chrono::duration<double, std::milli>(
        Clock::now() - start).count();
    logger_->log(
        LogInformation::general,
        std::format("[TIME] prefill_ms={:.3f} window={}", elapsed, window_.size()));
}

std::vector<PredictResult> PredictionEngine::predict(
    const std::u16string& context,
    const std::vector<PaddingEntry>& padding,
    WordBoundary boundary) {
    const auto start = Clock::now();
    const auto context_tokens = tokenizer_->tokenize_context(context);
    const auto composition = tokenizer_->encode_composition(padding);
    std::vector<int> composition_prompt;
    Tokenizer::append_composition(composition_prompt, composition, boundary);

    struct Prepared {
        std::vector<int> tokens;
        std::map<int, char32_t> characters;
        std::vector<int> forced;
    };

    std::vector<Prepared> prepared(composition.units.size());
    // Prefix sums project stable Chinese slots and variable literal runs into
    // exact answer-token offsets. These offsets also identify verification rows.
    std::vector<std::size_t> answer_offsets(prepared.size() + 1, 0);
    bool needs_logits = false;
    std::size_t last_prediction = 0;
    for (std::size_t index = 0; index < prepared.size(); ++index) {
        auto& entry = prepared[index];
        const auto& unit = composition.units[index];
        if (!unit.is_reading) {
            entry.forced = unit.tokens;
            answer_offsets[index + 1] = answer_offsets[index] + entry.forced.size();
            continue;
        }
        for (const auto character : hanzi_map_->lookup_all(padding[unit.source_begin].bpmf)) {
            const auto token = tokenizer_->map_char(character);
            if (token < 0) {
                continue;
            }
            if (entry.characters.emplace(token, character).second) entry.tokens.push_back(token);
        }
        if (!entry.tokens.empty()) {
            needs_logits = true;
            last_prediction = index;
        }
        answer_offsets[index + 1] = answer_offsets[index] + (entry.tokens.empty() ? 0 : 1);
    }

    std::vector<PredictResult> results(padding.size());
    if (!needs_logits) {
        draft_.clear();
        draft_slots_.clear();
        return results;
    }

    // Both AR decoding and draft verification feed the answer prefix before
    // the last prediction. Reserve it even when no reusable draft exists yet.
    const auto prompt = window_prompt(context_tokens, composition_prompt, answer_offsets[last_prediction]);
    logger_->log(
        LogInformation::context,
        [tokenizer = tokenizer_, context, prompt] {
            const auto captured = utf8::utf16to8(context);
            return std::to_string(captured.size()) + '\n' + captured +
                utf8::utf16to8(tokenizer->detokenize_context(prompt));
        });

    struct Speculation {
        std::vector<int> tokens;
        std::size_t drafted = 0;
    };

    const auto draft = aligned_draft(composition.slot_tokens);
    // Only feed a contiguous, valid draft. The last prediction's token is
    // never needed as input, matching the ordinary AR cache layout.
    const auto speculation = [&](std::size_t first) {
        Speculation result;
        result.tokens.reserve(last_prediction - std::min(first, last_prediction));
        for (std::size_t index = first; index < last_prediction; ++index) {
            const auto& entry = prepared[index];
            const auto& unit = composition.units[index];
            if (!unit.is_reading) {
                result.tokens.insert(result.tokens.end(), entry.forced.begin(), entry.forced.end());
            } else if (!entry.tokens.empty()) {
                const auto token = draft[unit.slot.value()];
                if (std::ranges::find(entry.tokens, token) == entry.tokens.end()) {
                    break;
                }
                result.tokens.push_back(token);
                ++result.drafted;
            }
        }
        return result;
    };

    // Each requested row predicts a reading, possibly after a multi-token BPE
    // literal. Rows at fixed outputs are omitted, while offsets retain the full
    // answer sequence for exact KV rewind on a rejected draft.
    const auto output_rows = [&](std::size_t first, std::size_t draft_size) {
        std::vector<std::size_t> rows;
        for (std::size_t index = first; index <= last_prediction; ++index) {
            const auto offset = answer_offsets[index] - answer_offsets[first];
            if (offset > draft_size) break;
            if (!prepared[index].tokens.empty()) rows.push_back(offset);
        }
        return rows;
    };

    std::vector<int> next_draft(composition.slot_tokens.size(), -1);
    std::size_t drafted = 0;
    std::size_t accepted = 0;
    std::size_t verify_batches = 0;
    std::size_t ar_predictions = 0;
    try {
        auto continuation = speculation(0);
        align_cache(prompt, continuation.tokens, output_rows(0, continuation.tokens.size()));
        bool verifying = !continuation.tokens.empty();
        if (continuation.drafted > 0) {
            drafted += continuation.drafted;
            ++verify_batches;
        }
        std::size_t base = prompt.size();
        std::size_t verification_first = 0;
        std::size_t verification_row = 0;
        std::vector<int> pending;
        pending.reserve(padding.size());
        for (std::size_t index = 0; index < prepared.size(); ++index) {
            const auto& entry = prepared[index];
            const auto& unit = composition.units[index];
            if (!unit.is_reading) {
                if (!verifying) pending.insert(pending.end(), entry.forced.begin(), entry.forced.end());
                continue;
            }
            if (entry.tokens.empty()) {
                continue;
            }
            if (!verifying) {
                continuation = pending.empty() ? Speculation{} : speculation(index);
                if (continuation.tokens.empty()) {
                    decode(pending);
                    ++ar_predictions;
                } else {
                    base = cached_.size() + pending.size();
                    decode_draft(pending, continuation.tokens, output_rows(index, continuation.tokens.size()));
                    verification_row = 0;
                    drafted += continuation.drafted;
                    ++verify_batches;
                    verifying = true;
                    verification_first = index;
                }
                pending.clear();
            }
            const auto answer_offset = answer_offsets[index] - answer_offsets[verification_first];
            const auto probabilities = masked_predict(
                entry.tokens, verifying ? backend_->logits_at(verification_row++) : backend_->logits(),
                backend_->output_token_begin());
            for (const auto& [token, probability] : probabilities) {
                results[unit.source_begin].candidates.emplace_back(
                    entry.characters.at(token), probability);
            }
            const auto prediction = probabilities.front().first;
            next_draft[unit.slot.value()] = prediction;
            if (verifying && answer_offset < continuation.tokens.size() && prediction == continuation.tokens[answer_offset]) {
                ++accepted;
            } else {
                if (verifying && answer_offset < continuation.tokens.size()) {
                    // The current row has the correct prefix. Discard the
                    // wrong draft token and every KV entry depending on it.
                    rewind_cache(base + answer_offset);
                }
                verifying = false;
                pending.push_back(prediction);
            }
        }
        draft_ = std::move(next_draft);
        draft_slots_ = composition.slot_tokens;
    } catch (...) {
        reset();
        throw;
    }

    const auto elapsed = std::chrono::duration<double, std::milli>(
        Clock::now() - start).count();
    logger_->log(
        LogInformation::general,
        std::format("[TIME] predict_ms={:.3f} draft_tokens={} accepted_tokens={} verify_batches={} ar_predictions={}",
            elapsed, drafted, accepted, verify_batches, ar_predictions));
    return results;
}

std::vector<int> PredictionEngine::window_prompt(std::span<const int> context,
    std::span<const int> suffix, std::size_t answer_tokens) {
    const auto capacity = backend_->context_capacity();
    if (capacity == 0 || suffix.size() > capacity - 1 ||
        answer_tokens > capacity - 1 - suffix.size()) {
        throw std::length_error("prompt and answer exceed model context capacity");
    }
    const auto budget = capacity - 1 - suffix.size() - answer_tokens;
    const auto kept = context.last(std::min(context.size(), budget));
    window_.assign(kept.begin(), kept.end());
    std::vector<int> prompt{tokenizer_->bos_token_id()};
    prompt.insert(prompt.end(), window_.begin(), window_.end());
    prompt.insert(prompt.end(), suffix.begin(), suffix.end());
    return prompt;
}

void PredictionEngine::reset() noexcept {
    cached_.clear();
    window_.clear();
    draft_.clear();
    draft_slots_.clear();
    logits_at_cache_end_ = false;
    backend_->clear();
}

std::vector<int> PredictionEngine::aligned_draft(std::span<const int> slots) const {
    std::vector<int> aligned(slots.size(), -1);
    const auto mapping = align_atomic_slots(draft_slots_, slots);
    for (std::size_t index = 0; index < slots.size(); ++index)
        if (mapping[index]) aligned[index] = draft_[*mapping[index]];
    return aligned;
}

void PredictionEngine::align_cache(const std::vector<int>& prompt, std::span<const int> draft,
    std::span<const std::size_t> rows) {
    if (cached_ == prompt && draft.empty() && rows.size() == 1 && rows.front() == 0 && logits_at_cache_end_)
        return;
    std::size_t common = 0;
    while (common < cached_.size() && common < prompt.size() &&
           cached_[common] == prompt[common]) {
        ++common;
    }
    if (common == prompt.size() && (common < cached_.size() || !draft.empty() || !rows.empty()) && common > 0) {
        --common;
    }
    if (common < cached_.size()) {
        logits_at_cache_end_ = false;
        if (!backend_->rewind(common)) {
            backend_->clear();
            common = 0;
        }
        cached_.resize(common);
    }
    if (draft.empty() && rows.empty()) {
        decode(std::span(prompt).subspan(common), false);
        return;
    }
    // Recompute SEP when verification needs it, even for an unchanged prompt.
    // Answer offset zero maps to the SEP input row, which predicts answer token zero.
    decode_draft(std::span(prompt).subspan(common), draft, rows);
}

void PredictionEngine::decode_draft(std::span<const int> prefix, std::span<const int> draft,
    std::span<const std::size_t> rows) {
    if (prefix.empty()) throw std::logic_error("draft verification requires a prefix token");
    std::vector<int> feed(prefix.begin(), prefix.end());
    feed.insert(feed.end(), draft.begin(), draft.end());
    std::vector<std::size_t> input_rows;
    input_rows.reserve(rows.size());
    for (const auto row : rows) input_rows.push_back(prefix.size() - 1 + row);
    backend_->decode_rows(feed, cached_.size(), input_rows);
    logits_at_cache_end_ = !input_rows.empty() && input_rows.back() == feed.size() - 1;
    cached_.insert(cached_.end(), feed.begin(), feed.end());
    last_touch_ = Clock::now();
}

void PredictionEngine::rewind_cache(std::size_t position) {
    logits_at_cache_end_ = false;
    if (backend_->rewind(position)) {
        cached_.resize(position);
        return;
    }
    // Backends may reject a partial rewind. Rebuild only the accepted prefix.
    const std::vector<int> prefix(cached_.begin(), cached_.begin() + static_cast<std::ptrdiff_t>(position));
    backend_->clear();
    cached_.clear();
    decode(prefix, false);
}

void PredictionEngine::decode(std::span<const int> tokens, bool output) {
    if (tokens.empty()) {
        return;
    }
    if (output) backend_->decode(tokens, cached_.size());
    else backend_->decode_rows(tokens, cached_.size(), {});
    logits_at_cache_end_ = output;
    cached_.insert(cached_.end(), tokens.begin(), tokens.end());
    last_touch_ = Clock::now();
}

std::vector<std::pair<int, float>> PredictionEngine::masked_predict(
    std::span<const int> candidates, std::span<const float> logits, std::size_t first_token) {
    float maximum = -INFINITY;
    for (const int token : candidates) {
        if (token < 0 || static_cast<std::size_t>(token) < first_token ||
            static_cast<std::size_t>(token) - first_token >= logits.size()) {
            throw std::runtime_error("candidate token exceeds model vocabulary");
        }
        const auto value = logits[static_cast<std::size_t>(token) - first_token];
        if (!std::isfinite(value)) {
            throw std::runtime_error("model returned non-finite logits");
        }
        maximum = std::max(maximum, value);
    }

    std::vector<std::pair<int, float>> probabilities;
    probabilities.reserve(candidates.size());
    float sum = 0;
    for (const int token : candidates) {
        const auto probability = std::exp(
            logits[static_cast<std::size_t>(token) - first_token] - maximum);
        probabilities.emplace_back(token, probability);
        sum += probability;
    }
    for (auto& [token, probability] : probabilities) {
        static_cast<void>(token);
        probability /= sum;
    }
    std::sort(
        probabilities.begin(),
        probabilities.end(),
        [](const auto& left, const auto& right) {
            if (left.second != right.second) return left.second > right.second;
            return left.first < right.first;
        });
    return probabilities;
}

} // namespace llavon::ime::core::internal
