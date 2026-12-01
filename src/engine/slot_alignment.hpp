#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace llavon::ime::core::internal {

// Myers' shortest insertion/deletion script on the atomic Chinese slots.
// Literal BPE tokens are deliberately absent from this sequence. A literal
// split/merge therefore cannot move a saved Chinese prediction to another slot.
// Equal alternatives always prefer deletion, making repeated slots deterministic.
inline std::vector<std::optional<std::size_t>> align_atomic_slots(
    std::span<const int> previous, std::span<const int> current) {
    using Index = std::ptrdiff_t;
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<Index>::max() / 2);
    if (previous.size() > limit || current.size() > limit - previous.size())
        throw std::length_error("too many composition slots");
    const auto old_size = static_cast<Index>(previous.size());
    const auto new_size = static_cast<Index>(current.size());
    if (previous.empty() || current.empty())
        return std::vector<std::optional<std::size_t>>(current.size());
    std::vector<std::vector<Index>> trace;
    for (Index distance = 0; distance <= old_size + new_size; ++distance) {
        std::vector<Index> row(static_cast<std::size_t>(distance + 1));
        for (Index diagonal = -distance; diagonal <= distance; diagonal += 2) {
            const auto column = static_cast<std::size_t>((diagonal + distance) / 2);
            Index x = 0;
            if (distance != 0) {
                const auto& prior = trace.back();
                if (diagonal == -distance ||
                    (diagonal != distance && prior[column - 1] < prior[column])) x = prior[column];
                else x = prior[column - 1] + 1;
            }
            Index y = x - diagonal;
            while (x < old_size && y < new_size &&
                previous[static_cast<std::size_t>(x)] == current[static_cast<std::size_t>(y)]) {
                ++x;
                ++y;
            }
            row[column] = x;
            if (x < old_size || y < new_size) continue;

            std::vector<std::optional<std::size_t>> mapping(current.size());
            for (Index depth = distance; depth > 0; --depth) {
                const auto& prior = trace[static_cast<std::size_t>(depth - 1)];
                const auto k = x - y;
                const auto j = static_cast<std::size_t>((k + depth) / 2);
                const bool insertion = k == -depth || (k != depth && prior[j - 1] < prior[j]);
                const auto old_x = insertion ? prior[j] : prior[j - 1];
                const auto old_y = old_x - (insertion ? k + 1 : k - 1);
                while (x > old_x && y > old_y) {
                    --x;
                    --y;
                    mapping[static_cast<std::size_t>(y)] = static_cast<std::size_t>(x);
                }
                x = old_x;
                y = old_y;
            }
            while (x > 0 && y > 0) {
                --x;
                --y;
                mapping[static_cast<std::size_t>(y)] = static_cast<std::size_t>(x);
            }
            return mapping;
        }
        trace.push_back(std::move(row));
    }
    throw std::logic_error("composition slot alignment failed");
}
} // namespace llavon::ime::core::internal
