#include "bopomofo/bopomofo.hpp"
#include "engine/prediction_engine.hpp"
#include "engine/tokenizer.hpp"

#include <ime-core/logger.hpp>
#include <utf8/cpp20.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace llavon::ime::core;
using namespace llavon::ime::core::internal;
using TestPaddingEntry = llavon::ime::core::internal::PaddingEntry;

class QuietLogger final : public Logger {
public:
    using Logger::log;
    void log(std::string) noexcept override {}
    void log(MessageFactory) noexcept override {}
};

class FakeBackend;

struct FakeModel final : BackendModel {
    struct Decode { std::size_t position; std::vector<int> tokens; std::size_t logits_from; std::vector<std::size_t> rows; };
    std::vector<Decode> calls;
    std::vector<std::size_t> rewinds;
    int clears = 0;
    int warmups = 0;
    bool fail_decode = false;
    bool reject_rewind = false;
    std::size_t capacity = std::numeric_limits<std::size_t>::max();
    std::function<void(std::span<const int>, std::span<float>)> score;
    InferenceRuntimeInfo runtime;
    const InferenceRuntimeInfo& runtime_info() const noexcept override { return runtime; }
    std::size_t vocabulary_size() const noexcept override { return 65536; }
    std::unique_ptr<BackendSession> create_session() override;
};

class FakeBackend final : public BackendSession {
public:
    explicit FakeBackend(std::shared_ptr<FakeModel> model) : model_(std::move(model)) {
        static const Tokenizer tokenizer(IME_CORE_TEST_TABLES_DIR);
        ni_ = static_cast<std::size_t>(tokenizer.map_char(U'你'));
        hao_ = static_cast<std::size_t>(tokenizer.map_char(U'好'));
    }
    void ready() override { ++model_->warmups; }
    std::size_t context_capacity() const noexcept override { return model_->capacity; }
    void clear() noexcept override { ++model_->clears; prefix_.clear(); values_.clear(); }
    bool rewind(std::size_t position) override {
        model_->rewinds.push_back(position);
        if (model_->reject_rewind) return false;
        if (position > prefix_.size()) throw std::logic_error("rewind exceeds cache");
        prefix_.resize(position);
        values_.clear();
        return true;
    }
    void decode_rows(std::span<const int> tokens, std::size_t position,
        std::span<const std::size_t> rows) override {
        if (position != prefix_.size()) throw std::logic_error("incorrect cache position");
        if (tokens.empty()) throw std::invalid_argument("invalid logits extent");
        if (position > context_capacity() || tokens.size() > context_capacity() - position)
            throw std::invalid_argument("fake backend context capacity exceeded");
        validate_output_rows(rows, tokens.size());
        model_->calls.push_back({position, {tokens.begin(), tokens.end()},
            rows.empty() ? tokens.size() : rows.front(), {rows.begin(), rows.end()}});
        const auto vocabulary = model_->vocabulary_size();
        values_.assign(rows.size() * vocabulary, 0);
        std::size_t output = 0;
        for (std::size_t index = 0; index < tokens.size(); ++index) {
            prefix_.push_back(tokens[index]);
            if (output == rows.size() || index != rows[output]) continue;
            auto row = std::span(values_).subspan(output++ * vocabulary, vocabulary);
            row[ni_] = 10;
            row[hao_] = 9;
            if (model_->score) model_->score(prefix_, row);
        }
        if (std::exchange(model_->fail_decode, false)) throw std::runtime_error("partial decode failure");
    }
    std::span<const float> logits() const override {
        if (values_.empty()) throw std::logic_error("missing logits");
        return std::span(values_).last(model_->vocabulary_size());
    }
    std::span<const float> logits_at(std::size_t row) const override {
        if (row >= values_.size() / model_->vocabulary_size()) throw std::out_of_range("invalid logits row");
        return std::span(values_).subspan(row * model_->vocabulary_size(), model_->vocabulary_size());
    }
private:
    std::shared_ptr<FakeModel> model_;
    std::vector<float> values_;
    std::vector<int> prefix_;
    std::size_t ni_ = 0;
    std::size_t hao_ = 0;
};

std::unique_ptr<BackendSession> FakeModel::create_session() {
    return std::make_unique<FakeBackend>(
        std::static_pointer_cast<FakeModel>(shared_from_this()));
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void require_equal(const std::vector<PredictResult>& actual, const std::vector<PredictResult>& expected) {
    require(actual.size() == expected.size(), "prediction count differs from AR");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        require(actual[index].candidates == expected[index].candidates,
            "candidate order or probabilities differ from AR");
    }
}

struct PredictionFixture {
    std::shared_ptr<Tokenizer> tokenizer = std::make_shared<Tokenizer>(IME_CORE_TEST_TABLES_DIR);
    std::shared_ptr<HanziMapEngine> family = std::make_shared<HanziMapEngine>(IME_CORE_TEST_TABLES_DIR);
    std::shared_ptr<QuietLogger> logger = std::make_shared<QuietLogger>();
    std::shared_ptr<FakeModel> model = std::make_shared<FakeModel>();
    PredictionEngine engine{model->create_session(), tokenizer, family, logger};

    std::vector<PredictResult> reference(
        const std::u16string& context, const std::vector<TestPaddingEntry>& padding, WordBoundary boundary = WordBoundary::right) const {
        const auto reference_model = std::make_shared<FakeModel>();
        reference_model->score = model->score;
        reference_model->capacity = model->capacity;
        // A fresh engine has no draft and follows the ordinary AR path.
        PredictionEngine reference_engine(reference_model->create_session(), tokenizer, family, logger);
        return reference_engine.predict(context, padding, boundary);
    }
};

void test_speculative_acceptance() {
    PredictionFixture fixture;
    std::vector<TestPaddingEntry> padding;
    for (std::size_t count = 1; count <= 8; ++count) {
        padding.push_back({false, 0, count % 2 == 0 ? u"ㄏㄠˇ" : u"ㄋㄧˇ"});
        const auto before = fixture.model->calls.size();
        require_equal(fixture.engine.predict(u"前文", padding), fixture.reference(u"前文", padding));
        require(fixture.model->calls.size() == before + 1, "accepted draft used multiple decodes");
        if (count > 1) {
            const auto& call = fixture.model->calls.back();
            require(call.logits_from == 1 && call.tokens.size() == count + 1,
                "append did not fuse the new reading, SEP and draft");
        }
    }
    const auto before = fixture.model->calls.size();
    require_equal(fixture.engine.predict(u"前文", padding), fixture.reference(u"前文", padding));
    require(fixture.model->calls.size() == before + 1 && fixture.model->calls.back().logits_from == 0,
        "unchanged prompt did not refresh verification rows");

    padding[1].bpmf = u"ㄋㄧˇ";
    const auto before_edit = fixture.model->calls.size();
    require_equal(fixture.engine.predict(u"前文", padding), fixture.reference(u"前文", padding));
    const auto& batch = fixture.model->calls[before_edit];
    for (auto index = batch.logits_from + 1; index < batch.tokens.size(); ++index) {
        const auto position = index - batch.logits_from - 1;
        const auto candidates = fixture.family->lookup_all(padding[position].bpmf);
        require(std::ranges::any_of(candidates, [&](char32_t character) {
            return fixture.tokenizer->map_char(character) == batch.tokens[index];
        }), "draft outside the edited candidate set was fed to the model");
    }
}

void test_draft_realignment() {
    PredictionFixture fixture;
    std::vector<TestPaddingEntry> padding;
    for (std::size_t count = 0; count < 6; ++count) {
        padding.push_back({false, 0, count % 2 == 0 ? u"ㄋㄧˇ" : u"ㄏㄠˇ"});
    }
    (void)fixture.engine.predict(u"前文", padding);

    auto inserted = padding;
    inserted.insert(inserted.begin() + 2, {false, 0, u"ㄏㄠˇ"});
    auto before = fixture.model->calls.size();
    require_equal(fixture.engine.predict(u"前文", inserted), fixture.reference(u"前文", inserted));
    require(fixture.model->calls.size() == before + 2,
        "middle insertion did not reuse the shifted draft");

    before = fixture.model->calls.size();
    require_equal(fixture.engine.predict(u"前文", padding), fixture.reference(u"前文", padding));
    require(fixture.model->calls.size() == before + 1,
        "middle deletion did not reuse the shifted draft");
}

struct RejectionFixture : PredictionFixture {
    std::vector<int> tokens;
    std::vector<std::size_t> flips;

    RejectionFixture() {
        for (const auto character : family->lookup_all(u"ㄋㄧˇ")) {
            if (const auto token = tokenizer->map_char(character); token >= 0) tokens.push_back(token);
        }
        require(tokens.size() >= 2, "rejection fixture requires two candidates");
        const auto sep = tokenizer->tokenize(u"", {}).back();
        model->score = [this, sep](std::span<const int> prefix, std::span<float> logits) {
            std::ranges::fill(logits, 0.0F);
            std::uint32_t hash = 17;
            for (const auto token : prefix) hash = hash * 31 + static_cast<std::uint32_t>(token);
            const auto separator = std::ranges::find(prefix, sep);
            const auto step = static_cast<std::size_t>(prefix.end() - separator - 1);
            for (const auto token : tokens) {
                logits[static_cast<std::size_t>(token)] =
                    static_cast<float>((hash ^ static_cast<std::uint32_t>(token)) % 31) / 32.0F;
            }
            const auto preferred = tokens[std::ranges::contains(flips, step) ? 1 : 0];
            logits[static_cast<std::size_t>(preferred)] += 5.0F;
        };
    }
};

void test_speculative_rejection(bool reject_rewind) {
    // Row values depend on every input token, so retaining any row after a
    // rejected draft token changes probabilities even if its top-1 agrees.
    for (std::size_t mismatch = 0; mismatch < 4; ++mismatch) {
        RejectionFixture fixture;
        const std::vector<TestPaddingEntry> padding(5, {false, 0, u"ㄋㄧˇ"});
        (void)fixture.engine.predict(u"", padding);
        fixture.flips = {mismatch};
        fixture.model->reject_rewind = reject_rewind;
        const auto before = fixture.model->calls.size();
        require_equal(fixture.engine.predict(u"", padding), fixture.reference(u"", padding));
        const auto prompt_size = fixture.tokenizer->tokenize(u"", padding).size();
        require(fixture.model->rewinds.back() == prompt_size + mismatch,
            "rejected draft was rewound to the wrong position");
        require(fixture.model->calls.size() - before == 2 + (reject_rewind ? 1 : 0),
            "rejection did not resubmit the remaining draft in one batch");
        fixture.model->reject_rewind = false;
        const auto before_repeat = fixture.model->calls.size();
        require_equal(fixture.engine.predict(u"", padding), fixture.reference(u"", padding));
        require(fixture.model->calls.size() == before_repeat + 1,
            "rejection left stale draft or KV state");
    }
}

void test_speculative_resubmission() {
    RejectionFixture fixture;
    const std::vector<TestPaddingEntry> padding(6, {false, 0, u"ㄋㄧˇ"});
    (void)fixture.engine.predict(u"", padding);
    fixture.flips = {0, 2, 3};
    const auto before = fixture.model->calls.size();
    const auto rewinds = fixture.model->rewinds.size();
    require_equal(fixture.engine.predict(u"", padding), fixture.reference(u"", padding));
    require(fixture.model->calls.size() - before == 4,
        "each rejection did not resubmit the remaining draft");
    const auto prompt_size = fixture.tokenizer->tokenize(u"", padding).size();
    require(std::ranges::equal(std::span(fixture.model->rewinds).subspan(rewinds + 1),
                std::vector{prompt_size, prompt_size + 2, prompt_size + 3}),
        "resubmitted drafts were rewound to the wrong positions");
    const auto& last = fixture.model->calls.back();
    require(last.position == prompt_size + 3 && last.logits_from == 0 && last.tokens.size() == 2,
        "row-zero rejection did not resubmit the following draft");
}

void test_speculative_edits_and_failures() {
    PredictionFixture fixture;
    fixture.model->score = [](std::span<const int> prefix, std::span<float> logits) {
        std::uint32_t hash = 17;
        for (const auto token : prefix) hash = hash * 31 + static_cast<std::uint32_t>(token);
        for (std::size_t token = 0; token < logits.size(); ++token) {
            const auto mixed = hash ^ (static_cast<std::uint32_t>(token) * 2654435761U);
            logits[token] = static_cast<float>(mixed % 1021) / 128.0F;
        }
    };
    const std::vector<std::vector<TestPaddingEntry>> requests{
        {{false, 0, u"ㄋㄧˇ"}, {true, U'好', {}}, {false, 0, u"ㄟ "},
            {true, U'\U0010ffff', {}}, {false, 0, u"ㄋㄧˇ"}, {true, U'好', {}}},
        {{false, 0, u"ㄋㄧˇ"}, {true, U'好', {}}, {false, 0, u"ㄟ "},
            {true, U'\U0010ffff', {}}, {false, 0, u"ㄋㄧˇ"}, {false, 0, u"ㄏㄠˇ"}},
        {{true, U'好', {}}, {false, 0, u"ㄋㄧˇ"}, {false, 0, u"ㄏㄠˇ"}},
        {{false, 0, u"ㄋㄧˇ"}, {false, 0, u"ㄏㄠˇ"}},
        {}, {{true, U'好', {}}}, {{false, 0, u"ㄟ "}},
        {{false, 0, u"ㄋㄧˇ"}, {false, 0, u"ㄏㄠˇ"}, {false, 0, u"ㄋㄧˇ"}},
    };
    for (const auto& padding : requests) {
        for (const auto& context : {u"前文", u"修改"}) {
            require_equal(fixture.engine.predict(context, padding), fixture.reference(context, padding));
            require_equal(fixture.engine.predict(context, padding), fixture.reference(context, padding));
        }
    }

    const std::u16string context(180, u'前');
    fixture.engine.prefill(context);
    require_equal(fixture.engine.predict(context, requests.front()), fixture.reference(context, requests.front()));
    fixture.engine.prefill(context + u"文");
    require_equal(fixture.engine.predict(context + u"文", requests[1]), fixture.reference(context + u"文", requests[1]));

    const auto& padding = requests.back();
    (void)fixture.engine.predict(u"修改", padding);
    fixture.model->fail_decode = true;
    bool failed = false;
    try { (void)fixture.engine.predict(u"修改", padding); }
    catch (const std::runtime_error&) { failed = true; }
    require(failed, "failed verification was swallowed");
    const auto before = fixture.model->calls.size();
    require_equal(fixture.engine.predict(u"修改", padding), fixture.reference(u"修改", padding));
    require(fixture.model->calls.size() == before + padding.size() &&
        fixture.model->calls[before].position == 0, "failed verification retained its draft or cache");

    fixture.model->score = [](std::span<const int>, std::span<float> logits) {
        std::ranges::fill(logits, 0.0F);
    };
    const auto tied = fixture.engine.predict(u"", padding);
    require_equal(tied, fixture.reference(u"", padding));
    for (const auto& result : tied) {
        require(std::ranges::is_sorted(result.candidates, {}, [&](const auto& candidate) {
            return fixture.tokenizer->map_char(candidate.first);
        }), "tied probabilities were not ordered by token ID");
    }
}

void test() {
    const auto tokenizer = std::make_shared<Tokenizer>(IME_CORE_TEST_TABLES_DIR);
    const auto family = std::make_shared<HanziMapEngine>(IME_CORE_TEST_TABLES_DIR);
    const auto logger = std::make_shared<QuietLogger>();
    const auto model = std::make_shared<FakeModel>();
    PredictionEngine engine(model->create_session(), tokenizer, family, logger);
    engine.ready(); engine.ready();
    require(model->warmups == 1 && model->calls.empty(), "warmup touched prediction state");

    const std::vector<llavon::ime::core::internal::PaddingEntry> pair{{false, 0, u"ㄋㄧˇ"}, {false, 0, u"ㄏㄠˇ"}};
    const auto prompt = tokenizer->tokenize(u"", pair);
    auto results = engine.predict(u"", pair);
    require(results.size() == 2 && results[0].candidates.front().first == U'你' &&
        results[1].candidates.front().first == U'好', "masked ranking changed");
    require(model->calls.size() == 2 && model->calls[0].tokens == prompt &&
        model->calls[1].tokens == std::vector<int>{tokenizer->map_char(U'你')}, "incorrect decode batching");
    require(model->calls[1].position == prompt.size(), "incorrect guess position");

    (void)engine.predict(u"", pair);
    require(model->rewinds.back() == prompt.size() - 1 &&
        model->calls.size() == 3 && model->calls[2].logits_from == 0 &&
        model->calls[2].tokens == std::vector<int>{prompt.back(), tokenizer->map_char(U'你')},
        "repeat did not verify the draft with SEP in one decode");
    const std::vector<llavon::ime::core::internal::PaddingEntry> singleton{{false, 0, u"ㄋㄧˇ"}};
    (void)engine.predict(u"", singleton);
    const auto unchanged = model->calls.size();
    (void)engine.predict(u"", singleton);
    require(model->calls.size() == unchanged, "unchanged prompt was unnecessarily decoded");

    (void)engine.predict(u"新", singleton);
    require(model->calls.back().position == 1, "fresh context reused a stale suffix");
    model->reject_rewind = true;
    (void)engine.predict(u"", singleton);
    require(model->clears > 0 && model->calls.back().position == 0, "rewind rejection did not rebuild cache");
    model->reject_rewind = false;

    model->fail_decode = true;
    bool failed = false;
    try { (void)engine.predict(u"失敗", singleton); } catch (const std::runtime_error&) { failed = true; }
    require(failed, "decode failure was swallowed");
    (void)engine.predict(u"", singleton);
    require(model->calls.back().position == 0 && model->calls.back().tokens == tokenizer->tokenize(u"", singleton),
        "failed decode left reusable partial cache");

    const std::vector<llavon::ime::core::internal::PaddingEntry> chosen{{true, U'好', {}}, {false, 0, u"ㄋㄧˇ"}};
    const auto chosen_prompt = tokenizer->tokenize(u"", chosen);
    const auto before_chosen = model->calls.size();
    results = engine.predict(u"", chosen);
    require(results[0].candidates.empty() && results[1].candidates.front().first == U'你', "manual choice was replaced");
    auto fused = std::vector<int>(chosen_prompt.begin() + 2, chosen_prompt.end());
    fused.push_back(tokenizer->map_char(U'好'));
    require(model->calls.size() == before_chosen + 1 && model->calls.back().tokens == fused &&
        model->calls.back().rows == std::vector<std::size_t>{fused.size() - 1},
        "chosen-only continuation was not fused with the prompt");

    results = engine.predict(u"", {{false, 0, u"ㄟ "}});
    require(results.size() == 1 && results[0].candidates.size() == 1 &&
        results[0].candidates.front().first == U'ㄟ', "first-tone candidate family changed");
    require(model->calls.back().tokens.back() == 5, "final prediction was unnecessarily decoded");
}

void test_window() {
    RejectionFixture fixture;
    const std::vector<TestPaddingEntry> singleton{{false, 0, u"ㄋㄧˇ"}};
    for (std::size_t length : {100U, 1024U, 1025U, 1200U, 800U}) {
        std::u16string text(length, u'前');
        if (length > 1024) text[length - 900] = u'，';
        fixture.engine.prefill(text);
        require_equal(fixture.engine.predict(text, singleton), fixture.reference(text, singleton));
        const auto before = fixture.model->calls.size();
        fixture.engine.prefill(text);
        require(before == fixture.model->calls.size(), "unchanged prefill decoded its context again");
    }
}

std::vector<TestPaddingEntry> mixed_padding(const std::u16string& first,
    const std::u16string& second, bool leading = false) {
    std::vector<TestPaddingEntry> result;
    const auto literal = [&](const std::u16string& text) {
        for (const auto character : utf8::utf8to32(utf8::utf16to8(text)))
            result.push_back({true, character, {}});
    };
    if (leading) literal(first);
    result.push_back({false, 0, u"ㄋㄧˇ"});
    literal(first);
    result.push_back({false, 0, u"ㄏㄠˇ"});
    literal(second);
    result.push_back({false, 0, u"ㄋㄧˇ"});
    result.push_back({true, U'好', {}});
    result.push_back({false, 0, u"ㄋㄧˇ"});
    literal(u"。");
    return result;
}

void test_literal_edit_alignment() {
    RejectionFixture fixture;
    const std::vector<std::pair<std::u16string, std::u16string>> edits{
        {u"iphone", u"hello"}, {u"iphXone", u"hello"}, {u"iphone", u"hello"},
        {u"iphone", u"hellXo"}, {u"iphne", u"hellXo"}, {u"iphone", u"hello"},
        {u"IPHONE", u"HELLO"}, {u"hello", u"hello"}, {u"abcabc", u"abcabc"}, {u"abcXabc", u"abcYabc"},
        {u"iPhone4.9%", u"😂😂"}, {u"😂", u"😮‍💨"}, {u"", u""}, {u"iphone", u"hello"},
    };
    bool grew = false;
    bool shrank = false;
    bool replaced_same_length = false;
    std::size_t previous = 0;
    std::vector<int> previous_tokens;
    for (bool leading : {false, true}) {
        for (std::size_t index = 0; index < edits.size(); ++index) {
            const auto& [first, second] = edits[index];
            const auto encoded = fixture.tokenizer->encode_literal(first);
            const auto count = encoded.size();
            if (index > 0) {
                grew |= count > previous;
                shrank |= count < previous;
                replaced_same_length |= count == previous && encoded != previous_tokens;
            }
            previous = count;
            previous_tokens = encoded;
            const auto padding = mixed_padding(first, second, leading);
            if (index % 3 == 1) {
                fixture.flips.resize(128);
                for (std::size_t step = 0; step < fixture.flips.size(); ++step) fixture.flips[step] = step;
            } else fixture.flips.clear();
            for (const auto& context : {u"使用者正在輸入OpenAI", u"使用者正在輸入OpenXAI"}) {
                require_equal(fixture.engine.predict(context, padding), fixture.reference(context, padding));
                require_equal(fixture.engine.predict(context, padding), fixture.reference(context, padding));
            }
        }
    }
    require(grew && shrank && replaced_same_length,
        "literal edits did not exercise BPE growth, shrinkage and equal-length replacement");

    auto padding = mixed_padding(u"iphone", u"hello");
    for (unsigned condition = 0; condition < 4; ++condition) {
        const auto boundary = static_cast<WordBoundary>(condition);
        require_equal(fixture.engine.predict(u"", padding, boundary), fixture.reference(u"", padding, boundary));
    }
    // Edit multiple Chinese slots around repeated literal runs.
    padding.insert(padding.begin() + 2, {false, 0, u"ㄋㄧˇ"});
    padding.erase(padding.end() - 3);
    require_equal(fixture.engine.predict(u"", padding), fixture.reference(u"", padding));
    fixture.model->reject_rewind = true;
    require_equal(fixture.engine.predict(u"changed", padding), fixture.reference(u"changed", padding));
}

void test_sparse_output_rows() {
    for (const bool leading : {false, true}) {
        PredictionFixture fixture;
        fixture.engine.prefill(u"前文");
        require(fixture.model->calls.size() == 1 && fixture.model->calls.front().rows.empty(),
            "context prefill requested an unused output head");
        const auto padding = mixed_padding(u"iphone", u"hello", leading);
        (void)fixture.engine.predict(u"前文", padding);
        const auto before = fixture.model->calls.size();
        require_equal(fixture.engine.predict(u"前文", padding), fixture.reference(u"前文", padding));
        require(fixture.model->calls.size() == before + 1, "valid mixed draft was not fused");
        const auto& call = fixture.model->calls.back();
        const auto first = fixture.tokenizer->encode_literal(u"iphone").size();
        const auto second = fixture.tokenizer->encode_literal(u"hello").size();
        const auto start = leading ? first : 0;
        const std::vector<std::size_t> expected{
            start, start + 1 + first, start + 2 + first + second, start + 4 + first + second};
        require(call.rows == expected, "fixed BPE or chosen-character outputs still requested logits");
        require(call.rows.back() == call.tokens.size() - 1, "final Chinese prediction row was omitted");
    }
}

void test_context_capacity() {
    const auto padding = mixed_padding(u"iphone", u"\U0010ffff\U0010ffff", true);
    const std::vector<std::u16string> contexts{
        std::u16string(900, u'前') + u"最近的前文",
        // Each scalar falls back to several byte tokens, despite the short text.
        utf8::utf8to16(utf8::utf32to8(std::u32string(200, U'\U0010ffff')))};
    for (const auto& context : contexts) {
        for (const std::size_t extra : {0U, 9U, 512U}) {
            RejectionFixture fixture;
            const auto composition = fixture.tokenizer->encode_composition(padding);
            const auto empty_prompt = fixture.tokenizer->tokenize(u"", padding);
            // All readings in this request have candidates. The last reading
            // and trailing literals are never fed as answer inputs.
            std::size_t answer_tokens = 0;
            std::size_t last_prediction_offset = 0;
            for (const auto& unit : composition.units) {
                if (unit.is_reading) last_prediction_offset = answer_tokens;
                answer_tokens += unit.tokens.size();
            }
            const auto required = empty_prompt.size() + last_prediction_offset;
            fixture.model->capacity = extra == 512 ? 512 : required + extra;
            const auto encoded = fixture.tokenizer->tokenize_context(context);
            const auto budget = fixture.model->capacity - required;
            require(encoded.size() > budget, "capacity regression did not require truncation");
            const auto kept = std::span(encoded).last(budget);
            std::vector<int> expected_prompt{Tokenizer::bos_token_id()};
            expected_prompt.insert(expected_prompt.end(), kept.begin(), kept.end());
            expected_prompt.insert(expected_prompt.end(), empty_prompt.begin() + 1, empty_prompt.end());

            require_equal(fixture.engine.predict(context, padding), fixture.reference(context, padding));
            const auto& first = fixture.model->calls.front();
            require(first.position == 0 && first.tokens.size() >= expected_prompt.size() &&
                std::equal(expected_prompt.begin(), expected_prompt.end(), first.tokens.begin()),
                "prediction did not retain the newest context tokens within its budget");
            require(fixture.model->calls.back().position + fixture.model->calls.back().tokens.size() ==
                fixture.model->capacity, "answer reservation did not exactly fill the available capacity");

            // Repeat with an accepted draft, then reject several drafted slots
            // and rebuild after a backend refuses the partial rewind.
            require_equal(fixture.engine.predict(context, padding), fixture.reference(context, padding));
            fixture.flips = {0, 2};
            fixture.model->reject_rewind = true;
            require_equal(fixture.engine.predict(context, padding), fixture.reference(context, padding));
            fixture.model->reject_rewind = false;
            fixture.engine.prefill(context);
            require_equal(fixture.engine.predict(context, padding), fixture.reference(context, padding));
        }
    }

    PredictionFixture fixture;
    fixture.model->capacity = 512;
    const std::u16string context(900, u'前');
    fixture.engine.prefill(context);
    const auto encoded = fixture.tokenizer->tokenize_context(context);
    std::vector<int> expected{Tokenizer::bos_token_id()};
    const auto kept = std::span(encoded).last(511);
    expected.insert(expected.end(), kept.begin(), kept.end());
    require(fixture.model->calls.front().tokens == expected,
        "prefill did not reserve BOS and retain the newest context tokens");
    const auto before = fixture.model->calls.size();
    fixture.engine.prefill(context);
    require(fixture.model->calls.size() == before, "bounded prefill lost cache reuse");

    const std::vector<TestPaddingEntry> oversized(256, {false, 0, u"ㄋㄧˇ"});
    bool rejected = false;
    try { (void)fixture.engine.predict(context, oversized); }
    catch (const std::length_error&) { rejected = true; }
    require(rejected && fixture.model->calls.size() == before,
        "oversized composition reached the backend");
    const std::vector<TestPaddingEntry> singleton{{false, 0, u"ㄋㄧˇ"}};
    require_equal(fixture.engine.predict(context, singleton), fixture.reference(context, singleton));
}
} // namespace

int main() {
    try {
        test();
        test_window();
        test_literal_edit_alignment();
        test_sparse_output_rows();
        test_context_capacity();
        test_speculative_acceptance();
        test_draft_realignment();
        test_speculative_rejection(false);
        test_speculative_rejection(true);
        test_speculative_resubmission();
        test_speculative_edits_and_failures();
        std::cout << "[ok] prediction/cache/alias/window/speculative verification policies\n";
        return EXIT_SUCCESS;
    }
    catch (const std::exception& error) { std::cerr << "[FAIL] " << error.what() << '\n'; return EXIT_FAILURE; }
}
