#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>

namespace llavon::ime::core::internal {

// Global token IDs remain unchanged. Only the output head uses this interval.
struct OutputRange {
    std::size_t first = 0;
    std::size_t count = 0;

    OutputRange resolve(std::size_t vocabulary) const {
        if (first > vocabulary || (count == 0 && first != 0) || count > vocabulary - first)
            throw std::invalid_argument("output range exceeds model vocabulary");
        if (vocabulary == 0) throw std::invalid_argument("model vocabulary is empty");
        return {first, count == 0 ? vocabulary : count};
    }
};

inline void validate_output_rows(std::span<const std::size_t> rows, std::size_t tokens) {
    for (std::size_t index = 0; index < rows.size(); ++index)
        if (rows[index] >= tokens || (index != 0 && rows[index - 1] >= rows[index]))
            throw std::invalid_argument("logits rows must be increasing input indices");
}

} // namespace llavon::ime::core::internal
