#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include <cpr/cpr.h>
#include <nlohmann/json.hpp>

namespace {

using json = nlohmann::json;
using namespace std::string_view_literals;

constexpr auto kDefaultBaseUrl = "https://openrouter.ai/api/v1"sv;
constexpr auto kModel          = "anthropic/claude-haiku-4.5"sv;

[[nodiscard]] std::optional<std::string> get_env(const char* name) {
    if (const char* value = std::getenv(name); value && *value) {
        return std::string{value};
    }
    return std::nullopt;
}

[[nodiscard]] json read_tool_spec() {
    return {
        {"type", "function"},
        {"function", {
            {"name", "Read"},
            {"description", "Read and return the contents of a file"},
            {"parameters", {
                {"type", "object"},
                {"properties", {
                    {"file_path", {
                        {"type", "string"},
                        {"description", "The path to the file to read"}
                    }}
                }},
                {"required", json::array({"file_path"})}
            }}
        }}
    };
}

[[nodiscard]] std::optional<std::string> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return std::nullopt;
    }

    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) {
        return std::string{std::istreambuf_iterator<char>(file), {}};
    }

    std::string contents(static_cast<std::size_t>(size), '\0');
    file.read(contents.data(), static_cast<std::streamsize>(size));
    contents.resize(static_cast<std::size_t>(file.gcount()));
    return contents;
}

[[nodiscard]] int execute_tool_call(const json& tool_call) {
    const auto& function = tool_call.at("function");
    const auto name      = function.at("name").get<std::string>();
    const auto args      = json::parse(function.at("arguments").get<std::string>());

    if (name == "Read") {
        const auto file_path = args.at("file_path").get<std::string>();
        if (auto contents = read_file(file_path)) {
            std::cout << *contents;
            return 0;
        }
        std::cerr << std::format("Failed to read file: {}\n", file_path);
        return 1;
    }

    std::cerr << std::format("Unknown tool: {}\n", name);
    return 1;
}

[[nodiscard]] cpr::Response post_chat_completion(std::string_view base_url,
                                                 std::string_view api_key,
                                                 const json& body) {
    return cpr::Post(
        cpr::Url{std::string{base_url} + "/chat/completions"},
        cpr::Header{
            {"Authorization", std::format("Bearer {}", api_key)},
            {"Content-Type", "application/json"}
        },
        cpr::Body{body.dump()}
    );
}

} // namespace

int main(int argc, char* argv[]) {
    const std::span<char*> args{argv, static_cast<std::size_t>(argc)};

    if (args.size() < 3 || std::string_view{args[1]} != "-p"sv) {
        std::cerr << "Expected first argument to be '-p'\n";
        return 1;
    }

    const std::string_view prompt{args[2]};
    if (prompt.empty()) {
        std::cerr << "Prompt must not be empty\n";
        return 1;
    }

    const auto api_key = get_env("OPENROUTER_API_KEY");
    if (!api_key) {
        std::cerr << "OPENROUTER_API_KEY is not set\n";
        return 1;
    }
    const auto base_url = get_env("OPENROUTER_BASE_URL").value_or(std::string{kDefaultBaseUrl});

    const json request_body = {
        {"model", kModel},
        {"messages", json::array({
            {{"role", "user"}, {"content", prompt}}
        })},
        {"tools", json::array({read_tool_spec()})}
    };

    const auto response = post_chat_completion(base_url, *api_key, request_body);
    if (response.status_code != 200) {
        std::cerr << std::format("HTTP error: {}\n", response.status_code);
        return 1;
    }

    const auto result = json::parse(response.text);
    if (!result.contains("choices") || result["choices"].empty()) {
        std::cerr << "No choices in response\n";
        return 1;
    }

    const auto& message = result["choices"][0]["message"];

    if (message.contains("tool_calls") && !message["tool_calls"].empty()) {
        return execute_tool_call(message["tool_calls"][0]);
    }

    if (message.contains("content") && !message["content"].is_null()) {
        std::cout << message["content"].get<std::string>();
    }

    return 0;
}
