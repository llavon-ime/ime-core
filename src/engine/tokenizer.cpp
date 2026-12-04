#include "tokenizer.hpp"
#include "unicode_segmentation.hpp"
#include "../bopomofo/reading.hpp"

#include <rfl/json.hpp>
#include <utf8/cpp20.h>

#include <algorithm>
#include <array>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace llavon::ime::core::internal {
namespace {
struct SegmentConfig {
    std::size_t max_span_chars;
    bool split_digits;
    bool lowercase_ascii;
};
struct Section { std::string name; int start; int end; };
struct Token {
    int id;
    std::string text;
    std::string kind;
    std::optional<std::string> hex;
};
struct MergeRule { int left; int right; int token; std::uint64_t pair_frequency; };
struct Vocabulary {
    int format_version;
    std::string policy;
    SegmentConfig segment;
    std::size_t max_token_bytes;
    std::vector<Section> sections;
    std::vector<Token> tokens;
    std::vector<MergeRule> merges;
};

[[noreturn]] void invalid_vocabulary() {
    throw std::runtime_error("invalid tokenizer vocabulary");
}

std::string unhex(std::string_view text) {
    if (text.empty() || text.size() % 2 != 0) invalid_vocabulary();
    const auto nibble = [](char value) -> unsigned {
        if (value >= '0' && value <= '9') return static_cast<unsigned>(value - '0');
        if (value >= 'a' && value <= 'f') return static_cast<unsigned>(value - 'a' + 10);
        invalid_vocabulary();
    };
    std::string bytes;
    bytes.reserve(text.size() / 2);
    for (std::size_t index = 0; index < text.size(); index += 2)
        bytes.push_back(static_cast<char>((nibble(text[index]) << 4) | nibble(text[index + 1])));
    return bytes;
}

segmentation::Class classify(char32_t character, bool split_digits) {
    if (!split_digits && character >= U'0' && character <= U'9') return segmentation::Class::Word;
    const auto found = std::ranges::lower_bound(segmentation::character_classes, character, {}, &segmentation::ClassRange::last);
    return found != segmentation::character_classes.end() && found->first <= character
        ? found->kind : segmentation::Class::Single;
}

bool emoji_extender(char32_t character) {
    return character == 0x200D || (character >= 0xFE0E && character <= 0xFE0F) ||
        (character >= 0x1F3FB && character <= 0x1F3FF) ||
        (character >= 0x20DD && character <= 0x20E3) ||
        (character >= 0xE0020 && character <= 0xE007F);
}
bool regional_indicator(char32_t character) {
    return character >= 0x1F1E6 && character <= 0x1F1FF;
}

constexpr std::u32string_view context_boundaries = U"，。！？；：、,.!?;:\n";

struct Utf8Subpart {
    std::size_t length;
    bool valid;
};

// Consume one scalar or one maximal invalid subpart, matching Rust's
// str::from_utf8 / String::from_utf8_lossy error boundaries.
Utf8Subpart next_utf8_subpart(std::string_view bytes) {
    const auto first = static_cast<unsigned char>(bytes.front());
    if (first < 0x80) return {1, true};
    const std::size_t length = first >= 0xC2 && first <= 0xDF ? 2 :
        first >= 0xE0 && first <= 0xEF ? 3 : first >= 0xF0 && first <= 0xF4 ? 4 : 0;
    if (length == 0) return {1, false};
    for (std::size_t index = 1; index < length; ++index) {
        if (index == bytes.size()) return {index, false};
        const auto byte = static_cast<unsigned char>(bytes[index]);
        const auto minimum = index == 1 && first == 0xE0 ? 0xA0 :
            index == 1 && first == 0xF0 ? 0x90 : 0x80;
        const auto maximum = index == 1 && first == 0xED ? 0x9F :
            index == 1 && first == 0xF4 ? 0x8F : 0xBF;
        if (byte < minimum || byte > maximum) return {index, false};
    }
    return {length, true};
}

std::string decode_utf8_lossy(std::string_view bytes) {
    std::string valid;
    valid.reserve(bytes.size());
    while (!bytes.empty()) {
        const auto unit = next_utf8_subpart(bytes);
        if (unit.valid) valid.append(bytes.substr(0, unit.length));
        else utf8::append(U'\uFFFD', valid);
        bytes.remove_prefix(unit.length);
    }
    return valid;
}
} // namespace

std::uint64_t Tokenizer::pair_key(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32) |
        static_cast<std::uint32_t>(right);
}

Tokenizer::Tokenizer(const std::filesystem::path& tables_directory) {
    const auto parsed = rfl::json::load<Vocabulary>((tables_directory / "tokenizer-v2.json").string());
    if (!parsed) throw std::runtime_error("unable to load tokenizer: " + parsed.error().what());
    const auto& model = parsed.value();
    if (model.format_version != 2 || model.policy != "ime-atomic-char-bytelevel-bpe-v2" ||
        model.segment.max_span_chars == 0 || model.max_token_bytes < 2 ||
        model.tokens.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) invalid_vocabulary();
    max_span_chars_ = model.segment.max_span_chars;
    split_digits_ = model.segment.split_digits;
    lowercase_ascii_ = model.segment.lowercase_ascii;

    constexpr std::array<std::string_view, 8> section_names{
        "special", "output_chars", "output_reserved", "syllables",
        "syllable_reserved", "other_chars", "bytes", "merges"};
    if (model.sections.size() != section_names.size()) invalid_vocabulary();
    int end = 0;
    for (std::size_t index = 0; index < section_names.size(); ++index) {
        const auto& section = model.sections[index];
        if (section.name != section_names[index] || section.start != end || section.end < end ||
            static_cast<std::size_t>(section.end) > model.tokens.size()) invalid_vocabulary();
        end = section.end;
    }
    if (static_cast<std::size_t>(end) != model.tokens.size() || model.sections[0].end != 32 ||
        model.sections[6].end - model.sections[6].start != 256) invalid_vocabulary();
    output_range_ = {static_cast<std::size_t>(model.sections[1].start),
        static_cast<std::size_t>(model.sections[2].end - model.sections[1].start)};
    if (output_range_.count == 0) invalid_vocabulary();
    byte_base_ = model.sections[6].start;
    token_bytes_.resize(model.tokens.size());
    text_tokens_.resize(model.tokens.size(), false);
    std::size_t section_index = 0;
    for (std::size_t index = 0; index < model.tokens.size(); ++index) {
        while (index >= static_cast<std::size_t>(model.sections[section_index].end)) ++section_index;
        const auto& token = model.tokens[index];
        if (token.id != static_cast<int>(index)) invalid_vocabulary();
        const bool output = section_index == 1 || section_index == 2;
        const bool character_section = output || section_index == 5;
        const bool syllable_section = section_index == 3 || section_index == 4;
        if (token.kind == "character" && character_section) {
            const auto characters = utf8::utf8to32(token.text);
            if (characters.size() != 1 || !characters_.emplace(characters.front(), token.id).second)
                invalid_vocabulary();
            if (output) output_characters_.emplace(characters.front(), token.id);
            token_bytes_[index] = token.text;
            text_tokens_[index] = true;
        } else if (token.kind == "syllable" && syllable_section) {
            if (token.text.empty() || !syllables_.emplace(utf8::utf8to16(token.text), token.id).second)
                invalid_vocabulary();
        } else if (token.kind == "byte" && section_index == 6) {
            constexpr std::string_view hex = "0123456789ABCDEF";
            const auto byte = index - static_cast<std::size_t>(byte_base_);
            const std::string expected = std::string("<0x") + hex[byte >> 4] + hex[byte & 15] + ">";
            if (token.text != expected) invalid_vocabulary();
            token_bytes_[index] = std::string(1, static_cast<char>(byte));
            text_tokens_[index] = true;
        } else if (token.kind == "merge" && section_index == 7 && token.hex) {
            token_bytes_[index] = unhex(*token.hex);
            if (token_bytes_[index].size() > model.max_token_bytes) invalid_vocabulary();
            text_tokens_[index] = true;
        } else if (!((token.kind == "special" && section_index == 0) ||
                     (token.kind == "reserved" && (section_index == 2 || section_index == 4)))) {
            invalid_vocabulary();
        }
        if (token.kind != "merge" && token.hex) invalid_vocabulary();
    }
    constexpr std::array<std::string_view, 12> specials{
        "<PAD>", "<BOS>", "<EOS>", "<UNK>", "<SEP_00>", "<SEP_01>",
        "<SEP_10>", "<SEP_11>", "<SEQ>", "<SEP_TRAIN>", "<MASK>", "<BPMF_START>"};
    for (std::size_t index = 0; index < specials.size(); ++index)
        if (model.tokens[index].text != specials[index]) invalid_vocabulary();
    const auto merge_base = model.sections[7].start;
    if (model.merges.size() != model.tokens.size() - static_cast<std::size_t>(merge_base)) invalid_vocabulary();
    for (std::size_t rank = 0; rank < model.merges.size(); ++rank) {
        const auto& rule = model.merges[rank];
        const int target = merge_base + static_cast<int>(rank);
        const auto valid_operand = [&](int token) {
            return token >= byte_base_ && token < target;
        };
        if (rule.token != target || !valid_operand(rule.left) || !valid_operand(rule.right) ||
            token_bytes_[static_cast<std::size_t>(target)] !=
                token_bytes_[static_cast<std::size_t>(rule.left)] + token_bytes_[static_cast<std::size_t>(rule.right)] ||
            !merges_.emplace(pair_key(rule.left, rule.right), Merge{rank, target}).second) invalid_vocabulary();
    }
}

void Tokenizer::encode_bytes(std::string_view bytes, std::vector<int>& output) const {
    // Linked nodes plus a rank heap avoid rescanning the run after every merge.
    // Token IDs in heap entries identify stale neighbours after an earlier merge.
    constexpr auto none = std::numeric_limits<std::size_t>::max();
    struct Node { int token; std::size_t previous; std::size_t next; bool live = true; };
    using Entry = std::tuple<std::size_t, std::size_t, int, int, int>;
    std::vector<Node> nodes;
    nodes.reserve(bytes.size());
    for (std::size_t index = 0; index < bytes.size(); ++index)
        nodes.push_back({byte_base_ + static_cast<unsigned char>(bytes[index]),
            index == 0 ? none : index - 1, index + 1 == bytes.size() ? none : index + 1});
    std::priority_queue<Entry, std::vector<Entry>, std::greater<>> heap;
    const auto push = [&](std::size_t left) {
        if (left == none || nodes[left].next == none) return;
        const auto right = nodes[left].next;
        const auto found = merges_.find(pair_key(nodes[left].token, nodes[right].token));
        if (found != merges_.end()) heap.emplace(found->second.rank, left,
            nodes[left].token, nodes[right].token, found->second.token);
    };
    for (std::size_t index = 0; index < nodes.size(); ++index) push(index);
    while (!heap.empty()) {
        const auto [rank, left, expected_left, expected_right, token] = heap.top();
        static_cast<void>(rank);
        heap.pop();
        if (!nodes[left].live || nodes[left].token != expected_left) continue;
        const auto right = nodes[left].next;
        if (right == none || !nodes[right].live || nodes[right].token != expected_right) continue;
        nodes[left].token = token;
        nodes[left].next = nodes[right].next;
        nodes[right].live = false;
        if (nodes[right].next != none) nodes[nodes[right].next].previous = left;
        push(nodes[left].previous);
        push(left);
    }
    for (const auto& node : nodes) if (node.live) output.push_back(node.token);
}

void Tokenizer::encode_span(std::u32string_view span, std::vector<int>& output) const {
    std::string bytes;
    for (const auto character : span) {
        if (const auto found = characters_.find(character); found != characters_.end()) {
            encode_bytes(bytes, output);
            bytes.clear();
            output.push_back(found->second);
        } else utf8::append(character, bytes);
    }
    encode_bytes(bytes, output);
}

std::vector<int> Tokenizer::encode_literal(const std::u16string& text) const {
    auto characters = utf8::utf8to32(utf8::utf16to8(std::u16string(text)));
    if (lowercase_ascii_) for (auto& character : characters)
        if (character >= U'A' && character <= U'Z') character += U'a' - U'A';
    std::vector<int> output;
    std::size_t start = 0;
    std::size_t count = 0;
    std::size_t regional = 0;
    char32_t previous = 0;
    auto current = segmentation::Class::Single;
    const auto emit = [&](std::size_t end) {
        encode_span(std::u32string_view(characters).substr(start, end - start), output);
    };
    for (std::size_t index = 0; index < characters.size(); ++index) {
        const auto character = characters[index];
        auto next = classify(character, split_digits_);
        if (count > 0 && current == segmentation::Class::Emoji && next == segmentation::Class::Emoji &&
            !(emoji_extender(character) || previous == 0x200D ||
              (regional_indicator(character) && regional_indicator(previous) && regional % 2 == 1))) {
            emit(index);
            count = 0;
        }
        if (next == segmentation::Class::Mark) next = count > 0 && count < max_span_chars_ ? current : segmentation::Class::Single;
        if (count > 0 && (next == segmentation::Class::Single || next != current || count == max_span_chars_)) {
            emit(index);
            count = 0;
        }
        if (next == segmentation::Class::Single) encode_span(std::u32string_view(characters).substr(index, 1), output);
        else {
            if (count == 0) { start = index; current = next; regional = 0; }
            ++count;
            regional += regional_indicator(character) ? 1 : 0;
        }
        previous = character;
    }
    if (count > 0) emit(characters.size());
    return output;
}

std::u16string Tokenizer::decode(std::span<const int> tokens) const {
    std::string bytes;
    for (const auto token : tokens) {
        if (token < 0 || static_cast<std::size_t>(token) >= token_bytes_.size())
            throw std::out_of_range("text token exceeds vocabulary");
        if (token == 3) utf8::append(U'\uFFFD', bytes);
        else if (!text_tokens_[static_cast<std::size_t>(token)])
            throw std::invalid_argument("decode requires text tokens");
        else bytes += token_bytes_[static_cast<std::size_t>(token)];
    }
    return utf8::utf8to16(decode_utf8_lossy(bytes));
}

std::vector<int> Tokenizer::tokenize_context(const std::u16string& text) const {
    const auto characters = utf8::utf8to32(utf8::utf16to8(std::u16string(text)));
    constexpr std::size_t maximum = 1024;
    std::size_t cut = 0;
    if (characters.size() > maximum) {
        cut = characters.size() - maximum;
        // Match the training sampler: a boundary immediately before cut also
        // qualifies, and a final punctuation mark cannot leave empty context.
        for (auto index = cut; index < characters.size(); ++index) {
            if (context_boundaries.find(characters[index - 1]) != std::u32string_view::npos) {
                cut = index;
                break;
            }
        }
    }
    const auto kept = std::u32string_view(characters).substr(cut);
    std::string encoded;
    utf8::utf32to8(kept.begin(), kept.end(), std::back_inserter(encoded));
    return encode_literal(utf8::utf8to16(encoded));
}

int Tokenizer::map_char(char32_t character) const {
    const auto found = output_characters_.find(character);
    return found == output_characters_.end() ? -1 : found->second;
}
int Tokenizer::syllable_token(std::u16string_view reading) const {
    const auto canonical = canonical_reading(reading);
    const auto found = syllables_.find(canonical);
    if (found == syllables_.end()) throw std::invalid_argument("unknown Bopomofo syllable");
    return found->second;
}

bool Tokenizer::tokens_fit_vocabulary(std::int64_t size) const noexcept {
    return size == static_cast<std::int64_t>(token_bytes_.size());
}

std::vector<int> Tokenizer::tokenize(const std::u16string& context,
    const std::vector<PaddingEntry>& padding, WordBoundary boundary) const {
    std::vector<int> tokens{bos_token_id()};
    const auto encoded = tokenize_context(context);
    tokens.insert(tokens.end(), encoded.begin(), encoded.end());
    append_padding(tokens, padding, boundary);
    return tokens;
}

void Tokenizer::append_padding(std::vector<int>& tokens, const std::vector<PaddingEntry>& padding,
    WordBoundary boundary) const {
    append_composition(tokens, encode_composition(padding), boundary);
}

CompositionPlan Tokenizer::encode_composition(const std::vector<PaddingEntry>& padding) const {
    CompositionPlan plan;
    for (std::size_t index = 0; index < padding.size();) {
        const auto& entry = padding[index];
        const auto atomic = entry.is_chosen ? map_char(entry.chosen_char) : syllable_token(entry.bpmf);
        if (atomic >= 0) {
            const auto slot = plan.slot_tokens.size();
            plan.slot_tokens.push_back(atomic);
            plan.units.push_back({index, index + 1, !entry.is_chosen, slot, {atomic}});
            ++index;
            continue;
        }
        const auto first = index;
        std::string literal;
        do {
            utf8::append(padding[index++].chosen_char, literal);
        } while (index < padding.size() && padding[index].is_chosen && map_char(padding[index].chosen_char) < 0);
        plan.units.push_back({first, index, false, std::nullopt, encode_literal(utf8::utf8to16(literal))});
    }
    return plan;
}

void Tokenizer::append_composition(std::vector<int>& tokens, const CompositionPlan& plan,
    WordBoundary boundary) {
    if (static_cast<unsigned>(boundary) > 3) throw std::invalid_argument("invalid word boundary condition");
    tokens.push_back(composition_token_id());
    for (const auto& unit : plan.units) tokens.insert(tokens.end(), unit.tokens.begin(), unit.tokens.end());
    tokens.push_back(4 + static_cast<int>(boundary));
}

std::u16string Tokenizer::detokenize_context(std::span<const int> prompt) const {
    if (prompt.empty() || prompt.front() != bos_token_id()) return {};
    const auto start = std::ranges::find(prompt, composition_token_id());
    if (start == prompt.end()) return {};
    return decode(prompt.subspan(1, static_cast<std::size_t>(start - prompt.begin()) - 1));
}
} // namespace llavon::ime::core::internal
