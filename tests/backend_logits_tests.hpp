#pragma once

#include "engine/engine.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <span>
#include <stdexcept>
#include <vector>

namespace llavon::ime::core::internal::tests {

inline void verify_batch_logits(BackendModel& model, float tolerance, bool compare_distributions = false,
    std::span<const int> sequence = {}, std::span<const int> correction_tokens = {}) {
    const char* stage = "batch versus sequential";
    const auto require_equal = [tolerance, compare_distributions, &stage](std::span<const float> actual, std::span<const float> expected) {
        if (actual.size() != expected.size() || actual.empty()) {
            throw std::runtime_error("incorrect batch logits extent");
        }
        float maximum_error = 0;
        for (std::size_t index = 0; index < actual.size(); ++index) {
            if (!std::isfinite(actual[index]) || !std::isfinite(expected[index])) {
                throw std::runtime_error("backend returned non-finite logits");
            }
            const auto error = std::abs(actual[index] - expected[index]);
            maximum_error = std::max(maximum_error, error);
        }
        if (compare_distributions || maximum_error > tolerance) {
            const auto actual_max = *std::ranges::max_element(actual);
            const auto expected_max = *std::ranges::max_element(expected);
            double actual_sum = 0;
            double expected_sum = 0;
            for (std::size_t index = 0; index < actual.size(); ++index) {
                actual_sum += std::exp(static_cast<double>(actual[index] - actual_max));
                expected_sum += std::exp(static_cast<double>(expected[index] - expected_max));
            }
            double variation = 0;
            for (std::size_t index = 0; index < actual.size(); ++index)
                variation += std::abs(std::exp(static_cast<double>(actual[index] - actual_max)) / actual_sum -
                    std::exp(static_cast<double>(expected[index] - expected_max)) / expected_sum);
            if (compare_distributions && variation / 2 <= tolerance) return;
            throw std::runtime_error(std::format(
                "{}: max_logit_error={} total_variation={} tolerance={} distribution_comparison={}",
                stage, maximum_error, variation / 2, tolerance, compare_distributions));
        }
    };
    auto batch = model.create_session();
    auto sequential = model.create_session();
    auto other = model.create_session();
    const std::vector<int> synthetic_sequence{1, 100, 101, 102, 103, 104, 105};
    const auto prompt = sequence.empty() ? std::span<const int>(synthetic_sequence) : sequence;
    if (prompt.size() < 4) throw std::invalid_argument("batch fixture needs at least four tokens");
    const auto first_output = prompt.size() - 3;
    const auto output_count = prompt.size() - first_output;
    batch->decode_with_logits(prompt, 0, first_output);
    // Another session may reuse the underlying model/context before rows are read.
    other->decode(std::span(prompt).first(2), 0);
    for (std::size_t index = 0; index < prompt.size(); ++index) {
        sequential->decode(std::span(prompt).subspan(index, 1), index);
        if (index >= first_output) require_equal(batch->logits_at(index - first_output), sequential->logits());
    }
    require_equal(batch->logits(), batch->logits_at(output_count - 1));
    bool invalid_row = false;
    try { (void)batch->logits_at(output_count); }
    catch (const std::out_of_range&) { invalid_row = true; }
    if (!invalid_row) throw std::runtime_error("batch accepted an invalid logits row");

    // A rejected draft's suffix must be replaceable without contaminating KV.
    const auto correction_position = first_output + 1;
    if (!batch->rewind(correction_position)) {
        throw std::runtime_error("backend rejected a valid cache rewind");
    }
    const std::vector<int> synthetic_correction{502, 503};
    const auto correction = correction_tokens.empty() ? std::span<const int>(synthetic_correction) : correction_tokens;
    stage = "rewound correction versus fresh prefix";
    batch->decode_with_logits(correction, correction_position, 0);
    // Replay the accepted prefix independently. Both correction calls use the
    // same matrix kernel shape, isolating stale KV from quantization differences.
    sequential->clear();
    sequential->decode_rows(prompt.first(correction_position), 0, {});
    sequential->decode_with_logits(correction, correction_position, 0);
    for (std::size_t index = 0; index < correction.size(); ++index) {
        require_equal(batch->logits_at(index), sequential->logits_at(index));
    }
    batch->clear();
    bool cleared = false;
    try { (void)batch->logits_at(0); }
    catch (const std::out_of_range&) { cleared = true; }
    if (!cleared) throw std::runtime_error("clear retained verification logits");
    bool invalid_extent = false;
    try { batch->decode_with_logits(prompt, 0, prompt.size()); }
    catch (const std::invalid_argument&) { invalid_extent = true; }
    if (!invalid_extent) throw std::runtime_error("batch accepted an empty logits suffix");
    batch->decode(prompt, 0);
    stage = "last row versus all rows";
    other->clear();
    other->decode_with_logits(prompt, 0, 0);
    require_equal(batch->logits(), other->logits_at(prompt.size() - 1));

    // Sparse rows cross fixed literal runs; missing outputs must not change KV.
    batch->clear();
    other->clear();
    const std::vector<std::size_t> sparse{first_output, prompt.size() - 1};
    stage = "sparse versus dense rows";
    batch->decode_rows(prompt, 0, sparse);
    other->decode_with_logits(prompt, 0, first_output);
    require_equal(batch->logits_at(0), other->logits_at(0));
    require_equal(batch->logits_at(1), other->logits());
    batch->clear();
    batch->decode_rows(prompt.first(prompt.size() - 1), 0, {});
    bool no_outputs = false;
    try { (void)batch->logits_at(0); }
    catch (const std::out_of_range&) { no_outputs = true; }
    if (!no_outputs) throw std::runtime_error("KV-only decode retained logits");
    batch->decode(prompt.last(1), prompt.size() - 1);
    stage = "KV-only prefill";
    require_equal(batch->logits(), other->logits());
    for (const auto& invalid : {std::vector<std::size_t>{0, 0}, {1, 0}, {prompt.size()}}) {
        bool rejected = false;
        try { batch->decode_rows(prompt, 0, invalid); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("backend accepted invalid sparse rows");
    }
}

inline void verify_output_projection(BackendModel& full, BackendModel& restricted,
    std::span<const int> prompt, std::size_t first, std::size_t width, float tolerance) {
    if (full.vocabulary_size() != restricted.vocabulary_size())
        throw std::runtime_error("projection changed input vocabulary");
    auto baseline = full.create_session();
    auto projected = restricted.create_session();
    if (projected->output_token_begin() != first)
        throw std::runtime_error("incorrect global output token offset");
    const std::vector<std::size_t> rows{prompt.size() - 3, prompt.size() - 1};
    baseline->decode_rows(prompt, 0, rows);
    projected->decode_rows(prompt, 0, rows);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto actual = projected->logits_at(row);
        const auto expected = baseline->logits_at(row).subspan(first, width);
        if (actual.size() != width) throw std::runtime_error("incorrect restricted output width");
        for (std::size_t column = 0; column < width; ++column)
            if (!std::isfinite(actual[column]) || std::abs(actual[column] - expected[column]) > tolerance)
                throw std::runtime_error("restricted projection differs from full head");
    }
}

} // namespace llavon::ime::core::internal::tests
