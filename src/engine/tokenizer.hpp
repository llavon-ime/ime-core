#pragma once

#include "../utils/core_paths.hpp"
#include "output_range.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace llavon::ime::core::internal {

struct PaddingEntry {
    bool is_chosen;
    char32_t chosen_char = 0;
    std::u16string bpmf;
    bool operator==(const PaddingEntry&) const = default;
};

struct CompositionUnit {
    std::size_t source_begin;
    std::size_t source_end;
    bool is_reading;
    // Readings and selected atomic characters occupy one stable slot. Literal
    // runs have no slot; their variable-length token sequence is always rebuilt.
    std::optional<std::size_t> slot;
    std::vector<int> tokens;
};

struct CompositionPlan {
    std::vector<CompositionUnit> units;
    std::vector<int> slot_tokens;
};

// Immutable after construction; shared by all inference sessions.
class Tokenizer final {
public:
    explicit Tokenizer(const std::filesystem::path& tables_directory);
    explicit Tokenizer(const CorePaths& paths) : Tokenizer(paths.tables_dir()) {}

    // Encode complete literal runs: BPE tokens can span multiple characters.
    std::vector<int> encode_literal(const std::u16string& text) const;
    std::u16string decode(std::span<const int> tokens) const;
    std::vector<int> tokenize_context(const std::u16string& text) const;
    std::vector<int> tokenize(const std::u16string& context,
        const std::vector<PaddingEntry>& padding,
        WordBoundary boundary = WordBoundary::right) const;
    void append_padding(std::vector<int>& tokens, const std::vector<PaddingEntry>& padding,
        WordBoundary boundary = WordBoundary::right) const;
    CompositionPlan encode_composition(const std::vector<PaddingEntry>& padding) const;
    static void append_composition(std::vector<int>& tokens, const CompositionPlan& plan,
        WordBoundary boundary);
    std::u16string detokenize_context(std::span<const int> prompt) const;

    // Only characters in the output sections may be candidate outputs.
    int map_char(char32_t character) const;
    OutputRange output_range() const noexcept { return output_range_; }
    std::size_t vocabulary_size() const noexcept { return token_bytes_.size(); }
    int syllable_token(std::u16string_view reading) const;
    bool tokens_fit_vocabulary(std::int64_t size) const noexcept;
    static constexpr int pad_token_id() noexcept { return 0; }
    static constexpr int bos_token_id() noexcept { return 1; }
    static constexpr int eos_token_id() noexcept { return 2; }
    static constexpr int unknown_token_id() noexcept { return 3; }
    static constexpr int composition_token_id() noexcept { return 11; }

private:
    struct Merge { std::size_t rank; int token; };
    static std::uint64_t pair_key(int left, int right) noexcept;
    void encode_bytes(std::string_view bytes, std::vector<int>& output) const;
    void encode_span(std::u32string_view span, std::vector<int>& output) const;

    std::unordered_map<char32_t, int> characters_;
    std::unordered_map<char32_t, int> output_characters_;
    std::unordered_map<std::u16string, int> syllables_;
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::vector<std::string> token_bytes_;
    std::vector<bool> text_tokens_;
    OutputRange output_range_;
    int byte_base_ = 0;
    std::size_t max_span_chars_ = 0;
    bool split_digits_ = true;
    bool lowercase_ascii_ = true;
};

} // namespace llavon::ime::core::internal
