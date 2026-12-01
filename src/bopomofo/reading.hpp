#pragma once

#include <string>
#include <string_view>

namespace llavon::ime::core::internal {

// Normalize notation only; spoken tone sandhi remains exactly as entered.
inline std::u16string canonical_reading(std::u16string_view reading) {
    std::u16string result(reading);
    if (!result.empty() && result.back() == u' ') result.pop_back();
    if (!result.empty() && result.front() == u'˙') {
        result.erase(result.begin());
        result.push_back(u'˙');
    }
    return result;
}
} // namespace llavon::ime::core::internal
