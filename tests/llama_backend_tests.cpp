#include "backend_logits_tests.hpp"
#include "bopomofo/bopomofo.hpp"
#include "engine/llama_backend.hpp"
#include "engine/prediction_engine.hpp"
#include "engine/tokenizer.hpp"

#include <ime-core/logger.hpp>

#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace llavon::ime::core;
using namespace llavon::ime::core::internal;

class QuietLogger final : public Logger {
public:
    using Logger::log;
    void log(std::string) noexcept override {}
    void log(MessageFactory) noexcept override {}
};

void run(const std::filesystem::path& model_path, bool gpu) {
    const auto paths = std::make_shared<CorePaths>(model_path, IME_CORE_TEST_TABLES_DIR,
        std::filesystem::path{}, 128, 4, gpu ? -2 : 0, InferenceDeviceSelection{}, 4);
    const auto model = std::make_shared<LlamaModel>(paths);
    if (gpu && !model->runtime_info().gpu_offload) {
        throw std::runtime_error("requested GPU backend is unavailable");
    }
    const auto tokenizer = std::make_shared<Tokenizer>(*paths);
    auto probe = tokenizer->tokenize(u"", {
        {false, 0, u"ㄋㄧˇ"}, {false, 0, u"ㄏㄠˇ"}, {false, 0, u"ㄋㄧˇ"}});
    probe.push_back(tokenizer->map_char(U'你'));
    probe.push_back(tokenizer->map_char(U'好'));
    // All three requested rows predict Chinese. A completed answer predicts EOS,
    // whose global ID lies outside the restricted head.
    // Q4 CPU matrix/vector kernels quantize activations differently. Compare
    // the complete vocabulary distributions (total variation <= 1%); raw
    // logits may also differ by an irrelevant additive constant. Candidate
    // probabilities below still have the separate 0.025 bound.
    const std::vector<int> correction{tokenizer->map_char(U'妳'), tokenizer->map_char(U'好')};
    tests::verify_batch_logits(*model, 0.01F, true, probe, correction);
    const auto restricted = std::make_shared<LlamaModel>(paths, tokenizer->output_range());
    tests::verify_output_projection(*model, *restricted, probe,
        tokenizer->output_range().first, tokenizer->output_range().count, 0.0001F);
    tests::verify_batch_logits(*restricted, 0.01F, true, probe, correction);
    const auto family = std::make_shared<HanziMapEngine>(*paths);
    const auto logger = std::make_shared<QuietLogger>();
    PredictionEngine engine(restricted->create_session(), tokenizer, family, logger);
    using Entry = llavon::ime::core::internal::PaddingEntry;
    const auto compare = [&](const std::vector<Entry>& entries, const std::u16string& context = u"") {
        PredictionEngine reference(model->create_session(), tokenizer, family, logger);
        const auto expected = reference.predict(context, entries);
        const auto actual = engine.predict(context, entries);
        for (std::size_t index = 0; index < actual.size(); ++index) {
            if (actual[index].candidates.size() != expected[index].candidates.size())
                throw std::runtime_error("speculation changed candidate mask");
            for (const auto& [character, probability] : actual[index].candidates) {
                const auto found = std::ranges::find(expected[index].candidates, character,
                    &std::pair<char32_t, float>::first);
                if (found == expected[index].candidates.end() || std::abs(probability - found->second) > 0.025F)
                    throw std::runtime_error("speculative probabilities differ from AR");
            }
        }
    };
    std::vector<Entry> padding;
    for (const auto& reading : {u"ㄋㄧˇ", u"ㄏㄠˇ", u"ㄕˋ", u"ㄐㄧㄝˋ", u"ㄋㄧˇ", u"ㄏㄠˇ"}) {
        padding.push_back({false, 0, reading});
        compare(padding);
    }
    for (const auto& literal : {U"iphone", U"iphXone", U"iphone", U"iphne", U"IPHONE"}) {
        padding = {{false, 0, u"ㄋㄧˇ"}};
        for (const auto* character = literal; *character != 0; ++character)
            padding.push_back({true, *character, {}});
        padding.push_back({false, 0, u"ㄏㄠˇ"});
        padding.push_back({false, 0, u"ㄋㄧˇ"});
        compare(padding);
        compare(padding);
    }
    // Exercise the real per-sequence capacity in the shared llama context,
    // including prefill followed by a smaller prediction context budget.
    const std::u16string long_context(700, u'前');
    engine.prefill(long_context);
    compare(padding, long_context);
    compare(padding, long_context);
}
} // namespace

int main(int argc, char** argv) {
    if ((argc != 2 && argc != 3) || (argc == 3 && std::string_view(argv[2]) != "--gpu")) {
        std::cerr << "usage: ime-core-llama-backend-tests MODEL [--gpu]\n";
        return EXIT_FAILURE;
    }
    try {
        run(argv[1], argc == 3 && std::string_view(argv[2]) == "--gpu");
        std::cout << "[ok] llama batch logits/cache/speculative verification\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
