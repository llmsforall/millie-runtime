#pragma once

#import <Foundation/Foundation.h>
#include <mach/mach.h>
#include <set>

#include "FixedKV.hpp"
#include "engine/BenchmarkState.hpp"
#include "../ReleaseSampling.hpp"
#if TARGET_OS_OSX
#include "../MacQ3.hpp"
#endif
#if TARGET_OS_IOS || defined(MILLIE_MAC_CHAT)
#include "../ExpertDecodeLanes.hpp"
#include "../ChunkGDNPrefill.hpp"
#endif

namespace millie_apple {

// Owned by a serial chat session. A model is reused only when restoring
// an explicit checkpoint for the same weights and expert configuration.
struct WarmSession {
    std::unique_ptr<nm::Model> model;
    std::filesystem::path weights, assets, prefix;
    int residents = 0;
    float bias = 0;
    std::optional<millie2::Checkpoint> checkpoint;
};

struct VisionPrompt {
    static constexpr size_t embeddingWidth = 2560;
    nm::RopePositions positions;
    std::map<int, std::vector<float>> embeddings;
};

inline nm::J generate(const std::filesystem::path &modelPath,
                      const std::filesystem::path &resources,
                      const std::filesystem::path &scratchParent,
                      const nm::J &request,
                      const std::function<void(const char *)> &progress = [](const char *) {},
                      const std::function<void(int)> &emitToken = [](int) {},
                      WarmSession *warm = nullptr, const VisionPrompt *vision = nullptr) {
    const auto quant = request.value("quant", std::string("q3"));
    if (quant != "q3" && quant != "ternary") {
        throw std::runtime_error("quant must be q3 or ternary");
    }
    const bool ternary = quant == "ternary";
#if TARGET_OS_OSX && !defined(MILLIE_MAC_CHAT)
    if (!ternary && !vision) return generateMacQ3(modelPath, resources, scratchParent, request, progress, emitToken);
#endif
    const auto assets = resources / (ternary ? "assets-ternary" : "assets");
    const bool streamAttention = request.value("stream_attention", false);
    const auto kvProfile = request.contains("kv_profile")
        ? FixedKVProfile::fromJSON(request.at("kv_profile")) : FixedKVProfile{};
    const auto factor = request.value("yarn_factor", nm::J(1));
    if (!factor.is_number_integer() || (factor != 1 && factor != 2 && factor != 4)) {
        throw std::runtime_error("yarn_factor must be 1, 2 or 4");
    }
    const auto yarnFactor = factor.get<int>();
    const size_t contextLimit = std::min<size_t>(1000000, 262144 * yarnFactor);
    const auto prefixName = request.value("load_prefix", std::string());
    const auto saveName = request.value("save_prefix", std::string());
    const auto prefixPath = [&](const std::string &name) {
        if (name.empty() || name == "." || name == ".." ||
            !std::all_of(name.begin(), name.end(), [](unsigned char byte) {
                return std::isalnum(byte) || byte == '-' || byte == '_' || byte == '.';
            })) {
            throw std::runtime_error("Use a single directory name for the prefix");
        }
        return scratchParent / "prefixes" / name;
    };
    if ((!prefixName.empty() || !saveName.empty()) && !streamAttention) {
        throw std::runtime_error("Prefix reuse requires stream_attention");
    }
    const int maxTokens = request.value("max_tokens", 8);
    if (maxTokens < 0 || maxTokens > 262144 || (maxTokens == 0 && saveName.empty() && prefixName.empty())) {
        throw std::runtime_error("max_tokens must be between 1 and 262144, or zero when saving a prefix");
    }
    if (!std::filesystem::is_regular_file(modelPath)) {
        throw std::runtime_error("Missing Millie 2 GGUF at " + modelPath.string());
    }
    // Model creation and generation are serialized by each Apple frontend.
    // Restore the request's flags before a second model is opened in the app.
    struct Environment {
        std::map<std::string, std::optional<std::string>> previous;
        void set(const std::string &name, const std::string &value) {
            const char *old = getenv(name.c_str());
            previous.try_emplace(name, old ? std::optional<std::string>(old) : std::nullopt);
            setenv(name.c_str(), value.c_str(), 1);
        }
        ~Environment() {
            for (const auto &[name, value] : previous) {
                if (value) setenv(name.c_str(), value->c_str(), 1);
                else unsetenv(name.c_str());
            }
        }
    } environment;
    nm::mx::set_default_device(nm::mx::Device::gpu);
    nm::mx::set_cache_limit(32 * 1024 * 1024);
    environment.set("BENCH_DIRECT_SLAB", "1");
    environment.set("BENCH_TIGHT_ROUTER", "1");
    const auto policyFile = ternary ? "ternary-sampling-policy.json" : "release-sampling-policy.json";
    auto policy = nm::json((resources / policyFile).string());
    const auto prompt = request.contains("prompt_ids")
        ? request.at("prompt_ids").get<std::vector<int>>()
        : nm::json((resources / "assets/smoke-prompt.json").string())
            .at("prompt_ids").get<std::vector<int>>();
    if (prompt.empty() || prompt.size() + maxTokens > contextLimit ||
        (!streamAttention && prompt.size() + maxTokens > 4096) ||
        std::any_of(prompt.begin(), prompt.end(), [](int id) { return id < 0 || id >= 248077; })) {
        throw std::runtime_error("Invalid prompt token IDs or context length");
    }
    nm::requestYarnFactor() = static_cast<float>(yarnFactor);
    if (streamAttention) {
        environment.set("KV_INDEX_Q8", "1");
        environment.set("KV_PAGED_INDEX", "1");
        environment.set("SWE_EXPERT_TILE", "16");
        environment.set("SWE_PREFILL_TENSOR", "0");
        environment.set("Q3_GPU_Q8_BF16", "1");
    }
#if TARGET_OS_IOS
    if (ternary) {
        environment.set("BENCH_PARALLEL_PLE", "1");
        environment.set("Q3_SPLIT_SLAB_READS", "1");
    }
    for (auto flag : {"BENCH_MAP_DENSE", "BENCH_EXPERT_SLAB", "LAYER_FILE_PREFETCH",
                      "LAYER_GPU_FILE_MAP", "LAYER_DENSE_CACHE", "SWE_WEIGHTED_GATHER",
                      "SWE_EXPERT_SIMD_BANK", "SWE_EXPERT_STAGE_EVAL"}) {
        environment.set(flag, "1");
    }
#endif
    int prefillChunk = 64;
#if TARGET_OS_IOS || defined(MILLIE_MAC_CHAT)
    if (!ternary) {
#if TARGET_OS_IOS
        const char *profileName = "phone-validated-profile.json";
#else
        const char *profileName = "mac-optimized-profile.json";
#endif
        const auto profile = nm::json((resources / profileName).string());
        for (const auto &[name, value] : profile.at("environment").items()) {
            environment.set(name, value.get<std::string>());
        }
        prefillChunk = profile.at("prefill_chunk");
#ifdef MILLIE_MAC_CHAT
        nm::mx::set_cache_limit(64 * 1024 * 1024);
        const auto &info = nm::mx::device_info(nm::mx::Device::gpu);
        nm::mx::set_wired_limit(std::get<size_t>(info.at("max_recommended_working_set_size")));
#endif
    }
#endif
    progress("validating_model");
    const auto loadStart = std::chrono::steady_clock::now();
    millie2::validateHeader(modelPath.string(), nm::json((assets / "manifest.json").string()));
    const int residents = request.value("resident_experts", ternary ? 48 : 32);
    if (residents < 10 || residents > 512) {
        throw std::runtime_error("resident_experts must be between 10 and 512");
    }
    progress("allocating_model");
    const float expertBias = request.value("expert_bias", 1.5f);
    if (!std::isfinite(expertBias) || expertBias < 0) throw std::runtime_error("Invalid expert_bias");
    const float prefixBias = request.value("load_prefix_expert_bias", expertBias);
    if (!std::isfinite(prefixBias) || prefixBias < 0)
        throw std::runtime_error("Invalid load_prefix_expert_bias");
    if (request.contains("load_prefix_expert_bias") && prefixName.empty())
        throw std::runtime_error("load_prefix_expert_bias requires a saved prefix");
    if (prefixBias != expertBias && !saveName.empty())
        throw std::runtime_error("Saving a mixed expert-bias prefix is unsupported");
    WarmSession local;
    auto &session = warm ? *warm : local;
    const bool reuseModel = session.model && !prefixName.empty() && session.weights == modelPath &&
                            session.assets == assets && session.residents == residents && session.bias == prefixBias;
    if (!reuseModel) {
        session = {};
        session.weights = modelPath;
        session.assets = assets;
        session.residents = residents;
        session.bias = prefixBias;
        session.model = std::make_unique<nm::Model>(modelPath.string(), assets.string(), residents, prefixBias, true, false, false);
    }
    auto &model = *session.model;
    struct ClearVision {
        nm::Model &model;
        ~ClearVision() {
            model.ropePositions.clear();
            model.imageEmbeddings.clear();
        }
    } clearVision{model};
    if (vision) {
        if (!saveName.empty() || vision->positions.size() != prompt.size()) {
            throw std::runtime_error("Invalid vision positions or image checkpoint request");
        }
        model.ropePositions = vision->positions;
        for (const auto &[position, embedding] : vision->embeddings) {
            if (position < 0 || size_t(position) >= prompt.size() ||
                embedding.size() != VisionPrompt::embeddingWidth) {
                throw std::runtime_error("Invalid Millie 2 image embedding");
            }
            model.imageEmbeddings.emplace(position, nm::bf(nm::A(embedding.data(),
                {int(VisionPrompt::embeddingWidth)}, nm::mx::float32)));
        }
    }

    if (model.w.manifest.at("model_sha256") != policy.at("model_sha256")) {
        throw std::runtime_error("Sampling policy and model identity differ");
    }
#if TARGET_OS_IOS || defined(MILLIE_MAC_CHAT)
    if (!ternary && !reuseModel) {
        model.decodeReuseIDs = true;
        installQ3ExpertDecodeLanes(model, assets.string(), std::stoi(getenv("Q3_EXPERT_UP_LANES")),
                                   std::stoi(getenv("Q3_EXPERT_DOWN_LANES")));
        installChunkGDNPrefill(model, assets.string());
    }
#endif
    // A request without sampling fields keeps the release sampler unchanged.
    std::optional<RequestSampling> sampling;
    for (const char *name : {"temperature", "top_k", "top_p", "min_p", "presence_penalty"}) {
        if (request.contains(name)) sampling.emplace();
    }
    if (sampling) {
        sampling->temperature = request.value("temperature", sampling->temperature);
        sampling->topK = request.value("top_k", sampling->topK);
        sampling->topP = request.value("top_p", sampling->topP);
        sampling->minP = request.value("min_p", sampling->minP);
        sampling->presencePenalty = request.value("presence_penalty", sampling->presencePenalty);
    }
    ReleaseSampler sampler(policy, request.value("seed", uint32_t(42)), sampling);
    struct ScratchDirectory {
        std::filesystem::path path;
        ~ScratchDirectory() {
            if (!path.empty()) {
                std::error_code error;
                std::filesystem::remove_all(path, error);
            }
        }
    } scratch;
    std::unique_ptr<FixedKV> kv;
    if (streamAttention) {
        scratch.path = scratchParent / NSUUID.UUID.UUIDString.UTF8String;
        kv = std::make_unique<FixedKV>(model, scratch.path.string(), kvProfile);
        model.nativeGDNCore = true;
    }
    progress("prefill");
    const auto prefillStart = std::chrono::steady_clock::now();
    nm::A logits(0.f);
    nm::J identity;
    if (!prefixName.empty() || !saveName.empty()) {
        identity = millie2::benchmarkIdentity(model, modelPath.string());
        identity.erase("model");
        identity.erase("mtime_sec");
        identity.erase("mtime_nsec");
        identity["model_sha256"] = model.w.manifest.at("model_sha256");
        identity["selector_format"] = "q8-row128-fp16scale-v1";
        identity["mode"] = "fixed-prefix-q8-v1";
    }
    const auto savePrefixTokens = saveName.empty() ? prompt.size()
        : request.value("save_prefix_tokens", prompt.size());
    if (savePrefixTokens > prompt.size()) {
        throw std::runtime_error("Saved prefix extent does not match the request");
    }
    size_t loadedPrefixTokens = 0;
    if (!prefixName.empty()) {
        const auto source = prefixPath(prefixName);
        const auto metadata = nm::json((source / "complete.json").string());
        const bool storedOnDisk = metadata.at("format") == "fixed-prefix-q8-v1";
        if (!metadata.at("complete").get<bool>() ||
            (!storedOnDisk && metadata.at("format") != "fixed-prefix-memory-v1") ||
            metadata.at("recurrent_core_math") != "native-source-v1") {
            throw std::runtime_error("Incompatible saved prefix format");
        }

        const auto state = warm && session.prefix == source && session.checkpoint
            ? *session.checkpoint : millie2::loadBenchmarkState((source / "state.safetensors").string(), identity);
        if (warm && maxTokens == 0) {
            session.prefix = source;
            session.checkpoint = state;
        }
        loadedPrefixTokens = state.history.size();
        if (loadedPrefixTokens > prompt.size() ||
            !std::equal(state.history.begin(), state.history.end(), prompt.begin())) {
            throw std::runtime_error("Saved prefix tokens do not match the prompt");
        }
        if (metadata.contains("kv_profile")) {
            FixedKVProfile::fromJSON(metadata.at("kv_profile"));
        }
        if (metadata.contains("resident_blocks")) {
            auto logical = metadata.at("resident_blocks").get<std::vector<std::vector<int>>>();
            if (logical.size() != kv->logical.size()) {
                throw std::runtime_error("Invalid saved attention layer count");
            }
            for (auto &layer : logical) {
                if (std::any_of(layer.begin(), layer.end(), [&](int id) {
                        return id < 0 || size_t(id) >= loadedPrefixTokens / 4;
                    }) || std::set<int>(layer.begin(), layer.end()).size() != layer.size()) {
                    throw std::runtime_error("Invalid saved attention residency");
                }
                if (layer.size() > size_t(kvProfile.blocks())) {
                    layer.erase(layer.begin(), layer.end() - kvProfile.blocks());
                }
            }
            kv->logical = std::move(logical);
        }
        if (storedOnDisk) {
            for (int layer = 3; layer < 48; layer += 4) {
                const auto file = "layer-" + std::to_string(layer) + ".kv";
                FixedKV::copy((source / "kv" / file).string(), (std::filesystem::path(kv->working) / file).string());
            }
        }
        millie2::restore(model, state);
        model.bias = expertBias;
        kv->disk = storedOnDisk;
        kv->attach();
        if (state.logits) {
            logits = *state.logits;
        }
        if (loadedPrefixTokens == savePrefixTokens && !state.logits) {
            throw std::runtime_error("The saved prefix has no logits. Supply a prompt suffix.");
        }
    }
    if (savePrefixTokens < loadedPrefixTokens) {
        throw std::runtime_error("Saved prefix extent does not match the request");
    }
    if (loadedPrefixTokens < savePrefixTokens) {
        std::vector<int> suffix(prompt.begin() + loadedPrefixTokens, prompt.begin() + savePrefixTokens);
        bool useDiskPrefill = bool(kv);
#ifdef MILLIE_MAC_CHAT
        // Before the first disk attachment there is no backing file to stage.
        // Decode still attaches the streamed cache if the response crosses the threshold.
        if (kv && !kv->disk && model.pos + suffix.size() < size_t(kv->attachFloor)) {
            useDiskPrefill = false;
        }
#endif
        logits = useDiskPrefill ? kv->prefill(suffix) : model.prefill(suffix, prefillChunk);
    }
    if (!saveName.empty()) {
        const auto destination = prefixPath(saveName);
        if (std::filesystem::exists(destination)) {
            throw std::runtime_error("Saved prefix already exists");
        }
        kv->detach();
        const auto stage = scratch.path / "prefix-stage";
        std::filesystem::create_directories(stage);
        if (kv->disk) {
            std::filesystem::create_directories(stage / "kv");
            for (int layer = 3; layer < 48; layer += 4) {
                const auto file = "layer-" + std::to_string(layer) + ".kv";
                FixedKV::copy((std::filesystem::path(kv->working) / file).string(), (stage / "kv" / file).string());
            }
        }
        auto saved = millie2::checkpoint(model, logits);
        millie2::saveBenchmarkState((stage / "state.safetensors").string(), saved, identity);
        if (warm && maxTokens == 0) {
            session.prefix = destination;
            session.checkpoint = std::move(saved);
        }
        const nm::J metadata = {
            {"complete", true}, {"format", kv->disk ? "fixed-prefix-q8-v1" : "fixed-prefix-memory-v1"}, {"recurrent_core_math", "native-source-v1"},
            {"tokens", savePrefixTokens}, {"kv_profile", kvProfile.json()}, {"resident_blocks", kv->logical},
        };
        std::ofstream output(stage / "complete.json");
        output << metadata.dump(2) << '\n';
        output.close();
        if (!output) {
            throw std::runtime_error("Could not write prefix metadata");
        }
        std::filesystem::create_directories(destination.parent_path());
        std::filesystem::rename(stage, destination);
        kv->attach();
    }
    if (savePrefixTokens < prompt.size()) {
        std::vector<int> suffix(prompt.begin() + savePrefixTokens, prompt.end());
        logits = kv->prefill(suffix);
    }
    nm::mx::eval(logits);
    progress("decoding");
    const bool profileDecode = request.value("profile_decode", false);
    auto kvCounters = [&]() -> std::map<std::string, double> {
        if (!profileDecode || !kv || !kv->stream) return {};
        const auto &stream = *kv->stream;
        auto counters = stream.timings;
        counters["backing_read_bytes"] = stream.readBytes;
        counters["backing_read_calls"] = stream.readCalls;
        counters["exposed_read_wait_seconds"] = stream.exposed;
        counters["backing_write_bytes"] = stream.writeBytes;
        return counters;
    };
    const auto beforeDecode = kvCounters();
    const auto weightBytesBefore = profileDecode ? model.w.bytes.load() : 0;
    const auto thermalBefore = profileDecode ? NSProcessInfo.processInfo.thermalState : NSProcessInfoThermalStateNominal;
    const auto decodeStart = std::chrono::steady_clock::now();
    std::vector<int> tokens;
    const int thinkingBudget=request.value("thinking_budget",0);
    const int closeToken=request.value("thinking_close_token",-1);
    bool thinking=thinkingBudget>0 && closeToken>=0,forcedClose=false;
    for (int i = 0; i < maxTokens; ++i) {
        forcedClose |= thinking && i>=thinkingBudget;
        auto token = thinking && forcedClose ? closeToken : sampler.next(logits);
        if(thinking && (token==248044 || token==248046)){token=closeToken;forcedClose=true;}
        if(token==closeToken)thinking=false;
        if (token == 248044 || token == 248046) {
            break;
        }
        tokens.push_back(token);
        emitToken(token);
        if (i + 1 < maxTokens) {
            logits = kv ? kv->step(token) : model.step(token);
        }
    }
    const auto end = std::chrono::steady_clock::now();
    const bool usedDisk = kv && kv->disk;
    auto counters = kvCounters();
    for (const auto &[name, value] : beforeDecode) counters[name] -= value;
    if (kv) {
        kv->abandon();
    }
    auto seconds = [](auto duration) { return std::chrono::duration<double>(duration).count(); };
    nm::J result = {
        {"complete", true},
        {"thinking_forced_closed", forcedClose},
        {"tokens", tokens},
        {"prompt_tokens", prompt.size()},
        {"restored_prefix_tokens", loadedPrefixTokens},
        {"attention_streamed", usedDisk},
        {"kv_profile", kvProfile.json()},
        {"yarn_factor", yarnFactor},
        {"context_limit", streamAttention ? contextLimit : size_t(4096)},
        {"quant", quant},
        {"resident_experts", residents},
        {"expert_bias", expertBias},
        {"model_sha256", model.w.manifest.at("model_sha256")},
        {"load_seconds", seconds(prefillStart - loadStart)},
        {"prefill_seconds", seconds(decodeStart - prefillStart)},
        {"decode_seconds", seconds(end - decodeStart)},
    };
    if (!prefixName.empty()) result["loaded_prefix_expert_bias"] = prefixBias;
    if (profileDecode) {
        result["decode_kv_counters"] = counters;
        result["decode_weight_read_bytes"] = model.w.bytes.load() - weightBytesBefore;
        result["thermal_state_before_decode"] = static_cast<int>(thermalBefore);
        result["thermal_state_after_decode"] = static_cast<int>(NSProcessInfo.processInfo.thermalState);
    }
    task_vm_info_data_t memory = {};
    mach_msg_type_number_t fields = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&memory), &fields) == KERN_SUCCESS) {
        result["peak_physical_footprint_bytes"] = memory.ledger_phys_footprint_peak;
    }
    return result;
}

}
