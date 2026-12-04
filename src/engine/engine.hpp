#pragma once

#include <cstddef>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include <ime-core/core.hpp>

namespace llavon::ime::core::internal {

struct PredictResult {
    std::vector<std::pair<char32_t, float>> candidates;
};

class BackendSession {
public:
    virtual ~BackendSession() = default;

    virtual void ready() = 0;
    virtual void clear() noexcept = 0;
    virtual bool rewind(std::size_t position) = 0;
    // Maximum number of input tokens in this session's sequence.
    virtual std::size_t context_capacity() const noexcept = 0;
    void decode(std::span<const int> tokens, std::size_t position) {
        if (tokens.empty()) throw std::invalid_argument("empty decode input");
        const auto last = tokens.size() - 1;
        decode_rows(tokens, position, std::span(&last, 1));
    }
    // Retain logits for the input suffix [logits_from, tokens.size()).
    // Row zero of logits_at() corresponds to tokens[logits_from].
    void decode_with_logits(
        std::span<const int> tokens, std::size_t position, std::size_t logits_from) {
        if (logits_from >= tokens.size()) throw std::invalid_argument("invalid logits suffix");
        std::vector<std::size_t> rows(tokens.size() - logits_from);
        std::iota(rows.begin(), rows.end(), logits_from);
        decode_rows(tokens, position, rows);
    }
    // Strictly increasing input indices. An empty selection only updates KV.
    // logits_at() indexes compact output rows in the order requested here.
    virtual void decode_rows(std::span<const int> tokens, std::size_t position,
        std::span<const std::size_t> rows) = 0;
    virtual std::size_t output_token_begin() const noexcept { return 0; }
    // Logits are session-owned and valid until the next decode, rewind or clear.
    virtual std::span<const float> logits() const = 0;
    virtual std::span<const float> logits_at(std::size_t row) const = 0;
};

class BackendModel : public std::enable_shared_from_this<BackendModel> {
public:
    virtual ~BackendModel() = default;

    virtual const InferenceRuntimeInfo& runtime_info() const noexcept = 0;
    virtual std::size_t vocabulary_size() const noexcept = 0;
    virtual std::unique_ptr<BackendSession> create_session() = 0;
};

}  // namespace llavon::ime::core::internal
