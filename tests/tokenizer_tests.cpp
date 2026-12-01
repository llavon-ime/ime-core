#include "bopomofo/bopomofo.hpp"
#include "engine/slot_alignment.hpp"
#include "engine/tokenizer.hpp"

#include <rfl/json.hpp>
#include <utf8/cpp20.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace llavon::ime::core;
using namespace llavon::ime::core::internal;
using Entry = llavon::ime::core::internal::PaddingEntry;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

struct Case { std::string text; std::vector<int> ids; std::string decoded; };
struct DecodeCase { std::vector<int> ids; std::optional<std::string> decoded; };
struct ReferenceEntry { std::optional<std::string> reading; std::optional<std::string> literal; };
struct PromptCase {
    std::string context;
    std::vector<ReferenceEntry> padding;
    unsigned boundary;
    std::vector<int> ids;
    std::string answer;
    std::vector<int> answer_ids;
};
struct Cases {
    std::string generator;
    std::vector<Case> cases;
    std::optional<std::vector<DecodeCase>> decode_cases;
    std::optional<std::vector<PromptCase>> prompt_cases;
};

void test_encoding(const Tokenizer& tokenizer, const std::filesystem::path& fixtures) {
    const auto cases = rfl::json::load<Cases>(fixtures.string()).value();
    for (const auto& item : cases.cases) {
        const auto encoded = tokenizer.encode_literal(utf8::utf8to16(item.text));
        require(encoded == item.ids, "encoding differs from the training reference");
        require(utf8::utf16to8(tokenizer.decode(encoded)) == item.decoded,
            "decoding differs from the training reference");
        require(std::ranges::all_of(encoded, [](int id) { return id >= 32; }),
            "text encoding produced a control or reserved token");
    }
    if (cases.decode_cases) for (const auto& item : *cases.decode_cases) {
        std::optional<std::string> decoded;
        try { decoded = utf8::utf16to8(tokenizer.decode(item.ids)); }
        catch (const std::invalid_argument&) {}
        catch (const std::out_of_range&) {}
        if (decoded != item.decoded) throw std::runtime_error(std::format(
            "decoding differs from training: {} tokens, first={}", item.ids.size(),
            item.ids.empty() ? -1 : item.ids.front()));
    }
    if (cases.prompt_cases) for (const auto& item : *cases.prompt_cases) {
        std::vector<Entry> padding;
        for (const auto& entry : item.padding) {
            require(entry.literal.has_value() != entry.reading.has_value(), "invalid reference composition entry");
            if (entry.reading) padding.push_back({false, 0, utf8::utf8to16(*entry.reading)});
            else {
                const auto text = utf8::utf8to32(*entry.literal);
                require(text.size() == 1, "reference literal must be one source scalar");
                padding.push_back({true, text.front(), {}});
            }
        }
        require(tokenizer.tokenize(utf8::utf8to16(item.context), padding, static_cast<WordBoundary>(item.boundary)) == item.ids,
            "prompt differs from training Vocab::sample / context_start");
        const auto answer = utf8::utf8to32(item.answer);
        require(answer.size() == padding.size(), "invalid reference answer length");
        std::vector<int> projected_answer;
        for (const auto& unit : tokenizer.encode_composition(padding).units) {
            if (unit.is_reading) projected_answer.push_back(tokenizer.map_char(answer[unit.source_begin]));
            else projected_answer.insert(projected_answer.end(), unit.tokens.begin(), unit.tokens.end());
        }
        projected_answer.push_back(tokenizer.eos_token_id());
        require(projected_answer == item.answer_ids,
            "forced literal / atomic answer projection differs from training");
    }
    std::cout << "[reference] encode=" << cases.cases.size()
        << " decode=" << (cases.decode_cases ? cases.decode_cases->size() : 0)
        << " prompt=" << (cases.prompt_cases ? cases.prompt_cases->size() : 0) << '\n';
    require(tokenizer.encode_literal(u"").empty(), "empty text produced tokens");
    require(tokenizer.tokens_fit_vocabulary(32768) && !tokenizer.tokens_fit_vocabulary(18548),
        "incompatible vocabulary was accepted");
    require(tokenizer.map_char(U'你') >= 32 && tokenizer.map_char(U'a') == -1 &&
        tokenizer.map_char(U'，') == -1 && tokenizer.map_char(U'\U0010ffff') == -1,
        "candidate lookup escaped the output sections");
    require(tokenizer.syllable_token(u"ㄇㄚ ") == tokenizer.syllable_token(u"ㄇㄚ") &&
        tokenizer.syllable_token(u"˙ㄍㄜ") == tokenizer.syllable_token(u"ㄍㄜ˙"),
        "tone notation was not canonicalized");
    require(tokenizer.syllable_token(u"ㄟ ") != tokenizer.syllable_token(u"ㄟˋ"),
        "obsolete reading alias remains active");
    bool rejected = false;
    try { (void)tokenizer.syllable_token(u"invalid"); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "unknown syllable was accepted");
}

void test_context(const Tokenizer& tokenizer) {
    require(tokenizer.tokenize_context(u"A\nB") == tokenizer.encode_literal(u"A\nB"),
        "newline or original context was lost");
    const std::u16string prefix(200, u'前');
    const std::u16string tail(1000, u'文');
    require(tokenizer.tokenize_context(prefix + u"，" + tail) == tokenizer.encode_literal(tail),
        "context did not cut at the first eligible punctuation");
    require(tokenizer.tokenize_context(std::u16string(1500, u'文')) ==
        tokenizer.encode_literal(std::u16string(1024, u'文')), "context limit is not 1024 scalars");
    const auto emoji = utf8::utf8to16(utf8::utf32to8(std::u32string(1100, U'😂')));
    require(tokenizer.tokenize_context(emoji) == tokenizer.encode_literal(emoji.substr(152)),
        "context counted UTF-16 units instead of Unicode scalars");
    const auto exactly = std::u16string(1024, u'文');
    require(tokenizer.tokenize_context(exactly) == tokenizer.encode_literal(exactly),
        "short context was truncated");
}

void test_composition(const Tokenizer& tokenizer) {
    std::vector<Entry> padding{{false, 0, u"ㄋㄧˇ"}};
    for (const auto character : U"iPhone") if (character != 0) padding.push_back({true, character, {}});
    padding.push_back({false, 0, u"ㄏㄠˇ"});
    padding.push_back({true, U'好', {}});
    const auto plan = tokenizer.encode_composition(padding);
    require(plan.units.size() == 4 && plan.slot_tokens.size() == 3,
        "composition did not separate atomic Chinese slots from literal runs");
    require(!plan.units[1].slot && plan.units[1].source_begin == 1 && plan.units[1].source_end == 7 &&
        plan.units[1].tokens == tokenizer.encode_literal(u"iPhone") && plan.units[1].tokens.size() < 6,
        "composition English was not encoded as a complete BPE run");
    require(plan.units[3].tokens == std::vector<int>{tokenizer.map_char(U'好')},
        "manual Chinese choice is not atomic");
    const auto prompt = tokenizer.tokenize(u"ABC\n你好", padding);
    require(prompt.front() == 1 && prompt.back() == 5 &&
        tokenizer.detokenize_context(prompt) == u"abc\n你好", "prompt boundaries or context decode are incorrect");
    for (unsigned condition = 0; condition != 4; ++condition) {
        const auto current = tokenizer.tokenize(u"ABC\n你好", padding, static_cast<WordBoundary>(condition));
        require(current.back() == 4 + static_cast<int>(condition) &&
            std::equal(current.begin(), current.end() - 1, prompt.begin()), "SEP switching changed composition tokens");
    }
}

void test_slot_alignment() {
    std::uint64_t random = 17;
    const auto next = [&]() { random = random * 6364136223846793005ULL + 1; return random >> 32; };
    for (int sample = 0; sample < 2500; ++sample) {
        std::vector<int> before(static_cast<std::size_t>(next() % 24));
        std::vector<int> after(static_cast<std::size_t>(next() % 24));
        for (auto& token : before) token = static_cast<int>(next() % 4);
        for (auto& token : after) token = static_cast<int>(next() % 4);
        const auto mapping = align_atomic_slots(before, after);
        require(mapping == align_atomic_slots(before, after), "slot alignment is not deterministic");
        std::size_t matched = 0;
        std::optional<std::size_t> previous;
        for (std::size_t index = 0; index < mapping.size(); ++index) {
            if (!mapping[index]) continue;
            require(before[*mapping[index]] == after[index] && (!previous || *mapping[index] > *previous),
                "slot mapping crossed or matched different tokens");
            previous = mapping[index];
            ++matched;
        }
        // Independent dynamic-programming LCS oracle checks optimality.
        std::vector<std::vector<std::size_t>> lengths(before.size() + 1,
            std::vector<std::size_t>(after.size() + 1));
        for (std::size_t i = 0; i < before.size(); ++i)
            for (std::size_t j = 0; j < after.size(); ++j)
                lengths[i + 1][j + 1] = before[i] == after[j] ? lengths[i][j] + 1 :
                    std::max(lengths[i][j + 1], lengths[i + 1][j]);
        require(matched == lengths.back().back(), "slot mapping is not a shortest edit script");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2) throw std::invalid_argument("usage: ime-core-tokenizer-tests [REFERENCE_CASES.json]");
        const Tokenizer tokenizer(IME_CORE_TEST_TABLES_DIR);
        test_encoding(tokenizer, argc == 2 ? std::filesystem::path(argv[1]) : std::filesystem::path(IME_CORE_TEST_CASES));
        test_context(tokenizer);
        test_composition(tokenizer);
        test_slot_alignment();
        const HanziMapEngine candidates(IME_CORE_TEST_TABLES_DIR);
        require(candidates.lookup_all(u"ㄟ") == candidates.lookup_all(u"ㄟ ") &&
            candidates.lookup_all(u"˙ㄍㄜ") == candidates.lookup_all(u"ㄍㄜ˙"),
            "canonical tone notation changed the candidate family");
        require(candidates.lookup_all(u"ㄟ ") == std::vector<char32_t>{U'ㄟ'} &&
            candidates.lookup_all(u"ㄟˋ") == std::vector<char32_t>{U'欸'}, "candidate readings were changed");
        require(std::ranges::count(candidates.lookup_all(u"ㄓ "), U'脂') == 1 &&
            std::ranges::count(candidates.lookup_all(u"ㄓˇ"), U'脂') == 1, "脂 lost a supported reading");
        std::cout << "[ok] tokenizer reference vectors, context, composition and atomic slot alignment\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
