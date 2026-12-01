#pragma once

#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace llavon::ime::core {

class Logger;

class ModelVocabularyMismatch final : public std::runtime_error {
public:
    ModelVocabularyMismatch(std::size_t model_tokens, std::size_t tokenizer_tokens);
    std::size_t model_tokens() const noexcept { return model_tokens_; }
    std::size_t tokenizer_tokens() const noexcept { return tokenizer_tokens_; }

private:
    std::size_t model_tokens_;
    std::size_t tokenizer_tokens_;
};

enum class InferenceProvider : std::uint8_t {
    llama_cpp,
    mlx,
};

enum class InferenceBackend : std::uint8_t {
    automatic,
    cpu,
    cuda,
    vulkan,
    metal,
};

enum class InferenceDeviceType : std::uint8_t {
    cpu,
    gpu,
    integrated_gpu,
};

struct InferenceDeviceSelection {
    InferenceBackend backend = InferenceBackend::automatic;
    std::string device_id;
};

struct InferenceDeviceInfo {
    InferenceBackend backend = InferenceBackend::cpu;
    InferenceDeviceType type = InferenceDeviceType::cpu;
    std::string device_id;
    std::string name;
    std::string description;
    std::uint64_t memory_free = 0;
    std::uint64_t memory_total = 0;
};

struct InferenceRuntimeInfo {
    InferenceProvider provider = InferenceProvider::llama_cpp;
    InferenceDeviceInfo device;
    bool gpu_offload = false;
    bool fell_back_to_cpu = false;
};

InferenceProvider default_inference_provider() noexcept;
bool inference_provider_available(InferenceProvider provider) noexcept;
std::vector<InferenceProvider> available_inference_providers();

struct CoreConfig {
    std::filesystem::path model_path;
    std::filesystem::path tables_dir;
    // Empty disables persistent Vulkan pipeline caching. The host owns the
    // platform-specific location policy and must pass a directory explicitly.
    std::filesystem::path vulkan_pipeline_cache_dir;
    std::uint32_t context_length = 0;
    std::uint32_t sessions_per_context = 1;
    std::uint32_t threads = 8;
    int gpu_layers = -2;
    InferenceProvider inference_provider = default_inference_provider();
    InferenceDeviceSelection inference_device;
    std::shared_ptr<Logger> logger;
};

std::vector<InferenceDeviceInfo> enumerate_inference_devices(
    InferenceProvider provider = default_inference_provider());

struct PaddingEntry {
    bool chosen = false;
    char32_t chosen_char = 0;
    std::u16string bopomofo;
};

enum class WordBoundary : std::uint8_t {
    unrestricted = 0,
    right = 1,
    left = 2,
    both = 3,
};

struct Prediction {
    std::vector<std::pair<char32_t, float>> candidates;
};

class Session final {
public:
    ~Session();

    Session(Session&&) noexcept;
    Session& operator=(Session&&) noexcept;

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    void ready();
    void prefill(const std::u16string& context);
    std::vector<Prediction> predict(
        const std::u16string& context,
        const std::vector<PaddingEntry>& padding,
        WordBoundary boundary = WordBoundary::right);

private:
    class Impl;

    explicit Session(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> impl_;

    friend class Core;
};

class Core final {
public:
    explicit Core(CoreConfig config);
    ~Core();

    Core(Core&&) noexcept;
    Core& operator=(Core&&) noexcept;

    Core(const Core&) = delete;
    Core& operator=(const Core&) = delete;

    std::unique_ptr<Session> create_session() const;
    InferenceRuntimeInfo inference_runtime_info() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace llavon::ime::core
