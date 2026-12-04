#include "core_state.hpp"

#include "../bopomofo/bopomofo.hpp"
#include "../utils/core_paths.hpp"
#include "backend_factory.hpp"
#include "tokenizer.hpp"

#include <ime-core/logger.hpp>

#include <cstdint>
#include <future>
#include <stdexcept>
#include <utility>

namespace llavon::ime::core::internal {

CoreState::CoreState(CoreConfig config) : logger_(std::move(config.logger)) {
    if (!logger_) {
        throw std::invalid_argument("ime-core logger dependency is required");
    }
    const auto paths = std::make_shared<CorePaths>(
        config.model_path,
        config.tables_dir,
        config.vulkan_pipeline_cache_dir,
        config.context_length,
        config.threads,
        config.gpu_layers,
        config.inference_device,
        config.sessions_per_context);
    // The tokenizer defines the output projection before any backend graph is
    // prepared. Candidate tables can still load concurrently with the model.
    tokenizer_ = std::make_shared<Tokenizer>(*paths);
    auto hanzi_loading = std::async(std::launch::async, [paths] {
        return std::make_shared<HanziMapEngine>(*paths);
    });
    model_ = create_backend_model(config.inference_provider, paths,
        tokenizer_->output_range(), tokenizer_->vocabulary_size());
    hanzi_map_ = hanzi_loading.get();
    if (!tokenizer_->tokens_fit_vocabulary(
            static_cast<std::int64_t>(model_->vocabulary_size()))) {
        throw ModelVocabularyMismatch(model_->vocabulary_size(), tokenizer_->vocabulary_size());
    }
}

CoreState::~CoreState() = default;

PredictionEngine CoreState::create_engine() const {
    return PredictionEngine(
        model_->create_session(), tokenizer_, hanzi_map_, logger_);
}

const InferenceRuntimeInfo& CoreState::runtime_info() const noexcept {
    return model_->runtime_info();
}

} // namespace llavon::ime::core::internal
