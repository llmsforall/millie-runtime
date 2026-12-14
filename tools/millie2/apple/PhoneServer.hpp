#include "../ChatProtocol.hpp"
#pragma once

#import <Foundation/Foundation.h>
#include "PhoneConversation.hpp"
#include "../ChatHTTP.hpp"
#include <arpa/inet.h>
#include <ifaddrs.h>

namespace millie2::phone {
using Emit = std::function<void(const std::string &)>;
using Stop = std::function<bool()>;

inline std::string wifiAddress() {
    struct ifaddrs *interfaces = nullptr;
    if (getifaddrs(&interfaces) != 0) return {};
    std::unique_ptr<ifaddrs, decltype(&freeifaddrs)> list(interfaces, freeifaddrs);
    for (auto *entry = interfaces; entry; entry = entry->ifa_next) {
        if (!entry->ifa_addr || entry->ifa_addr->sa_family != AF_INET || std::string(entry->ifa_name) != "en0") continue;
        const auto *ip = reinterpret_cast<const sockaddr_in *>(entry->ifa_addr);
        char address[INET_ADDRSTRLEN];
        if (inet_ntop(AF_INET, &ip->sin_addr, address, sizeof(address))) return address;
    }
    return {};
}

struct Routes {
    std::function<ChatUsage(const Json &, const Emit &, const Stop &)> reply;
    std::function<bool(const std::string &)> has;
    std::function<void(const std::string &)> clear;
    std::function<void()> clearSystem;
};

class Server {
    std::mutex gate;
    std::shared_ptr<httplib::Server> server;
    std::shared_ptr<std::atomic_bool> stopped;
public:
    ~Server() { stop(); }

    int start(const std::string &address, const std::string &token, const std::string &model, const Routes &routes,
              std::shared_ptr<httplib::Server> listener = nullptr, int requestedPort = 0, bool browser = false) {
        std::lock_guard hold(gate);
        if (server) throw std::runtime_error("Already serving");
        if (!listener) {
            if (address != "127.0.0.1" && address != "::1")
                throw std::runtime_error("Wi-Fi serving requires a paired HTTPS listener");
            listener = std::make_shared<httplib::Server>();
        }
        auto stopping = std::make_shared<std::atomic_bool>(false);
        listener->new_task_queue = [] { return new httplib::ThreadPool(4, 8); };
        listener->set_payload_max_length(16 * 1024 * 1024);
        listener->set_pre_routing_handler([token, stopping, browser](const auto &req, auto &res) {
            using Response = httplib::Server::HandlerResponse;
            if (stopping->load()) {
                respond(res, {{"error", {{"message", "Serving stopped"}}}}, 503);
                return Response::Handled;
            }
            if (browser && req.method == "GET" && req.path == "/") return Response::Unhandled;
            // The browser and API clients use the same explicit bearer key.
            if (req.has_header("Origin")) {
                res.set_header("Access-Control-Allow-Origin", "*");
                if (req.method == "OPTIONS" && req.path.rfind("/v1/", 0) == 0) {
                    res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
                    if (auto headers = req.get_header_value("Access-Control-Request-Headers"); !headers.empty())
                        res.set_header("Access-Control-Allow-Headers", headers);
                    res.status = 204;
                    return Response::Handled;
                }
            }
            if (req.get_header_value("Authorization") == "Bearer " + token) return Response::Unhandled;
            respond(res, {{"error", {{"message", "Invalid Serve API key"}}}}, 401);
            return Response::Handled;
        });
        if (browser) listener->Get("/", [](const auto &, auto &res) {
            res.set_header("Cache-Control", "no-store");
            res.set_header("Referrer-Policy", "no-referrer");
            res.set_header("X-Content-Type-Options", "nosniff");
            res.set_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'");
            res.set_content(R"millie(<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Millie</title>
<style>
  html { color-scheme: light dark; }
  body { max-width: 42rem; margin: 3rem auto; padding: 0 1rem; font: 17px system-ui; }
  textarea { box-sizing: border-box; width: 100%; font: inherit; margin: .5rem 0; padding: .75rem; }
  button { font: inherit; padding: .4rem 1rem; }
  details { margin: 1.5rem 0; }
  details button { margin: .5rem .25rem 0 0; }
  article { white-space: pre-wrap; overflow-wrap: anywhere; margin: 1.5rem 0; }
</style>
<main><h1>Millie</h1>
<section id="conversation" aria-live="polite"></section>
<form id="prompt" hidden>
  <label for="message">Message</label>
  <textarea id="message" rows="3" required></textarea>
  <button>Send</button>
</form>
<details id="client" hidden>
  <summary>Connect another app</summary>
  <p>Set a custom OpenAI base URL and API key in your agent.</p>
  <button id="copy-endpoint">Copy API URL</button>
  <button id="copy-key">Copy API key</button>
</details>
<p id="status" role="status"></p></main>
<script>
  const form = document.getElementById('prompt');
  const message = document.getElementById('message');
  const status = document.getElementById('status');
  const conversation = document.getElementById('conversation');
  const key = location.hash.slice(1) || sessionStorage.getItem('millie-serve-key');
  const messages = [];
  if (key) {
    sessionStorage.setItem('millie-serve-key', key);
    history.replaceState(null, '', location.pathname);
    form.hidden = false;
    document.getElementById('client').hidden = false;
    const copy = async (value, label) => {
      try {
        await navigator.clipboard.writeText(value);
        status.textContent = label + ' copied.';
      } catch {
        status.textContent = 'The browser could not copy ' + label + '.';
      }
    };
    document.getElementById('copy-endpoint').onclick = () => copy(location.origin + '/v1', 'API URL');
    document.getElementById('copy-key').onclick = () => copy(key, 'API key');
  } else {
    status.textContent = 'Open the link shared by Millie on your iPhone.';
  }
  function addMessage(text) {
    const entry = document.createElement('article');
    entry.textContent = text;
    conversation.append(entry);
    return entry;
  }
  form.addEventListener('submit', async event => {
    event.preventDefault();
    const content = message.value.trim();
    if (!content) return;
    const button = form.querySelector('button');
    button.disabled = true;
    status.textContent = 'Generating…';
    const prompt = {role: 'user', content};
    const input = addMessage(content);
    const output = addMessage('');
    try {
      const response = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'},
        body: JSON.stringify({messages: [...messages, prompt], stream: true})
      });
      if (response.status === 401) throw new Error('Open a fresh link from your iPhone.');
      if (!response.ok) throw new Error('Millie could not complete the request.');
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let pending = '';
      let completed = false;
      while (!completed) {
        const {value, done} = await reader.read();
        if (done) break;
        pending += decoder.decode(value, {stream: true});
        const lines = pending.split('\n');
        pending = lines.pop();
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const data = line.slice(6).trim();
          if (data === '[DONE]') { completed = true; break; }
          output.textContent += JSON.parse(data).choices?.[0]?.delta?.content || '';
        }
      }
      if (!completed) throw new Error('The connection closed before Millie finished.');
      messages.push(prompt, {role: 'assistant', content: output.textContent});
      message.value = '';
      status.textContent = '';
    } catch (error) {
      input.remove();
      output.remove();
      status.textContent = error.message;
    } finally {
      button.disabled = false;
      message.focus();
    }
  });
</script>)millie", "text/html; charset=utf-8");
        });
        const Json modelInfo = {{"id", model}, {"object", "model"}, {"created", chatCreated()}, {"owned_by", "millie"}};
        listener->Get("/v1/models", [modelInfo,model](const auto &req, auto &res) {
            if(req.has_param("client_version"))return respond(res,codexModelList(model,1048576));
            respond(res, {{"object", "list"}, {"data", Json::array({modelInfo})}});
        });
        listener->Get(R"(/v1/models/(.+))", [model, modelInfo](const auto &req, auto &res) {
            if (req.matches[1].str() == model) respond(res, modelInfo);
            else respond(res, {{"error", {{"message", "Model not found"}}}}, 404);
        });
        auto responses=responseRoutes(*listener);
        listener->Post(R"(/v1/(chat/completions|responses))", [reply = routes.reply, model, stopping, responses](const auto &req, auto &res) { @autoreleasepool {
            try {
                ChatProtocol protocol(req,responses);
                auto body=std::move(protocol.body);
                if (body.value("model", model) != model) throw std::invalid_argument("Select the active model");
                if (body.value("n", 1) != 1) throw std::invalid_argument("Only one choice per request is supported");
                cacheMode(body);
                const auto id = conversation(body);
                body["conversation_id"] = id;
                const auto tools = body.value("tools", Json::array());
                if (!tools.is_array()) throw std::invalid_argument("Expected a tools array");
                const auto budget = completionBudget(body, 1048576);
                const bool thinking = body.value("thinking_budget", body.value("vllm_xargs", Json::object()).value("thinking_budget", 0)) > 0;
                const std::string requestId = NSUUID.UUID.UUIDString.UTF8String;
                res.set_header("Cache-Control", "no-cache");
                res.set_header("X-Millie-Conversation-ID", id);
                serveChatReply(req,res,std::move(protocol),requestId,model,thinking,tools,budget,
                    [reply,body=std::move(body),stopping](const EmitReply &emit,const StopReply &disconnected){ @autoreleasepool {
                        return reply(body,emit,[&]{return stopping->load() || disconnected();});
                    }});
            } catch (const PreviousResponseNotFound &error) {
                respond(res, {{"error", {{"message", error.what()}}}}, 404);
            } catch (const std::exception &error) {
                respond(res, {{"error", {{"message", error.what()}}}}, 400);
            }
        }});
        if (routes.has) listener->Get(R"(/v1/conversations/([^/]+))", [has = routes.has](const auto &req, auto &res) { @autoreleasepool {
            respond(res, {{"cached", has(req.matches[1].str())}});
        }});
        if (routes.clear) listener->Delete(R"(/v1/conversations/([^/]+))", [clear = routes.clear](const auto &req, auto &res) { @autoreleasepool {
            clear(req.matches[1].str());
            respond(res, {{"deleted", true}});
        }});
        if (routes.clearSystem) listener->Delete("/v1/cache/system", [clear = routes.clearSystem](const auto &, auto &res) { @autoreleasepool {
            clear();
            respond(res, {{"deleted", true}});
        }});
        const int port = requestedPort
            ? (listener->bind_to_port(address, requestedPort) ? requestedPort : -1)
            : listener->bind_to_any_port(address);
        if (port <= 0) throw std::runtime_error("Could not listen on the iPhone serving address");
        std::thread([listener] { listener->listen_after_bind(); }).detach();
        listener->wait_until_ready();
        server = std::move(listener);
        stopped = std::move(stopping);
        return port;
    }

    void stop() {
        std::lock_guard hold(gate);
        if (!server) return;
        stopped->store(true);
        server->stop();
        server.reset();
        stopped.reset();
    }
};
}
