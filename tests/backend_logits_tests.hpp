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
    std::span<const int> sequence = {}) {
    const auto require_equal = [tolerance, compare_distributions](std::span<const float> actual, std::span<const float> expected) {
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
                "batch outputs differ from sequential decode: max_logit_error={} total_variation={} tolerance={} distribution_comparison={}",
                maximum_error, variation / 2, tolerance, compare_distributions));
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
    if (!batch->rewind(correction_position) || !sequential->rewind(correction_position)) {
        throw std::runtime_error("backend rejected a valid cache rewind");
    }
    const std::vector<int> correction{502, 503};
    batch->decode_with_logits(correction, correction_position, 0);
    for (std::size_t index = 0; index < correction.size(); ++index) {
        sequential->decode(std::span(correction).subspan(index, 1), correction_position + index);
        require_equal(batch->logits_at(index), sequential->logits());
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
    other->clear();
    other->decode_with_logits(prompt, 0, 0);
    require_equal(batch->logits(), other->logits_at(prompt.size() - 1));
}

} // namespace llavon::ime::core::internal::tests
