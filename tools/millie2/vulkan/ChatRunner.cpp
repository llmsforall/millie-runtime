#include "../ChatProtocol.hpp"
#include <random>
#include "ChatGeneration.hpp"
#include <atomic>
#include "Tokenizer.hpp"
#include "cpp-httplib/httplib.h"
#include <iostream>

using millie2::Json;

using millie2::readText;
using millie2::respond;

int main(int argc, char **argv) {
    try {
        if (argc != 12 && argc != 14) {
            std::cerr << "Usage: millie-serve DEVICE MODEL ASSETS SHADERS TOKENIZER_ASSETS TEMPLATE POLICY CONTEXT BATCH DRAFT_TOKENS PORT [RESIDENT_TOKENS BIAS_STD]\n";
            return 2;
        }
        const std::string model = argv[2], assets = argv[3];
        const auto tokenizerAssets = std::filesystem::path(argv[5]);
        const auto chatTemplate = readText(argv[6]);
        const auto policy = Json::parse(readText(argv[7]));
        const auto manifest = Json::parse(readText(std::filesystem::path(assets) / "manifest.json"));
        if (manifest.at("model_sha256") != policy.at("model_sha256"))
            throw std::invalid_argument("Model manifest and sampling policy differ");
        const auto policy_id = policy.at("policy_id").get<std::string>();
        std::string alias;
        if (policy_id == "millie-2-q3-sampling") alias = "millie-2-q3";
        else if (policy_id == "millie-2-ternary-sampling") alias = "millie-2-ternary";
        else throw std::invalid_argument("Unrecognized release sampling policy");
        const int device = std::stoi(argv[1]), context = std::stoi(argv[8]);
        const int batch = std::stoi(argv[9]), drafts = std::stoi(argv[10]), port = std::stoi(argv[11]);
        if (device < 0 || context < 1 || uint32_t(context) > millie_vk::Model::context_limit() || batch < 1 || batch > 8192 ||
            drafts < 1 || drafts > 4 || port < 1 || port > 65535)
            throw std::invalid_argument("Invalid device, context, batch, draft length, or port");
        const int resident = argc == 14 ? std::stoi(argv[12]) : 0;
        const float bias = argc == 14 ? std::stof(argv[13]) : 0;
        if (argc == 14 && (resident < 2048 || resident > 262144 || resident % 4 ||
                           !std::isfinite(bias) || bias < 0 || bias > 8))
            throw std::invalid_argument("Invalid streamed attention profile");
        millie_vk::ChatGeneration engine(device, model, assets, argv[4], context, batch, drafts, policy, resident, bias);
        DemoTokenizer tokenizer((tokenizerAssets / "demo-tokenizer.json").string());
        const auto vocab = millie2::readTokenBytes(tokenizerAssets);
        std::mutex inference;
        std::random_device random;
        const auto requestPrefix = std::to_string(random()) + "-" + std::to_string(random()) + "-";
        std::atomic<uint64_t> requestNumber{0};
        httplib::Server server;
        millie2::chatMetadata(server, alias, manifest.at("model_sha256"), context, engine.configuration());
        server.Post("/tokenize", [&](const httplib::Request &request, httplib::Response &response) {
            try {
                const auto body = Json::parse(request.body);
                respond(response, {{"tokens", tokenizer.encode(body.value("content", body.value("prompt", std::string()))) }});
            } catch (const std::exception &error) {
                respond(response, {{"error", {{"message", error.what()}}}}, 400);
            }
        });
        auto responses=millie2::responseRoutes(server);
        server.Post(R"(/v1/(chat/completions|responses))", [&](const httplib::Request &request, httplib::Response &response) {
            try {
                millie2::ChatProtocol protocol(request,responses);
                auto body = std::move(protocol.body);
                const bool thinking = millie2::prepareThinking(body);
                const auto tools = body.value("tools", Json::array());
                auto ids = tokenizer.encode(millie2::render(body, chatTemplate));
                int maxTokens = millie2::completionBudget(body, 4096);
                if (!maxTokens && ids.size() < size_t(context)) maxTokens = int(std::min<size_t>(4096, size_t(context) - ids.size()));
                if (ids.empty()
                    || ids.size() + maxTokens > size_t(context)) {
                    throw std::invalid_argument("Invalid prompt or output budget");
                }
                const auto seed = body.value("seed", policy.at("default_seed").get<uint32_t>());
                millie2::serveChatReply(request,response,std::move(protocol),requestPrefix+std::to_string(++requestNumber),
                    alias,thinking,tools,maxTokens,[&,ids=std::move(ids),maxTokens,seed](const auto &emit,const auto &stop){
                        std::lock_guard lock(inference);
                        auto result=engine.generate(ids,maxTokens,seed,[&]{
                            if(stop())throw std::runtime_error("Client disconnected");
                        },[&](uint32_t token){emit(vocab.at(token));});
                        return millie2::ChatUsage{ids.size(),result.generated,result.cached};
                    });
            } catch (const millie2::PreviousResponseNotFound &error) {
                respond(response, {{"error", {{"message", error.what()}}}}, 404);
            } catch (const std::exception &error) {
                respond(response, {{"error", {{"message", error.what()}}}}, 400);
            }
        });
        if (!server.listen("127.0.0.1", port)) throw std::runtime_error("Could not bind local port");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
