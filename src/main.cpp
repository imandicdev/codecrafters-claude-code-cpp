// === Standard library headers ============================================
#include <array>        // std::array<T,N>: fixed-size buffer used for fgets reads from the shell pipe.
#include <cstdio>       // popen / pclose / fgets: POSIX pipe-to-shell helpers used to run Bash tool calls.
#include <cstdlib>      // std::getenv: portable wrapper to read OS environment variables.
#include <filesystem>   // std::filesystem::path / file_size: portable filesystem utilities (C++17).
#include <format>       // std::format: type-safe printf-style formatting (C++20, akin to Python f-strings).
#include <fstream>      // std::ifstream: input file streams (RAII; closes the FD in the destructor).
#include <iostream>     // std::cout / std::cerr: standard out + error streams.
#include <optional>     // std::optional<T>: holds either a T or "no value" — replaces magic-value sentinels.
#include <span>         // std::span<T>: non-owning view over a contiguous range (C++20). We use it to wrap argv.
#include <string>       // std::string: dynamic, owning string type used everywhere we need owned text.
#include <string_view>  // std::string_view: non-owning, cheap-to-copy view over string-like data.

// === Third-party headers (resolved via vcpkg on the CodeCrafters runner) =
#include <cpr/cpr.h>            // cpr: C++ "Requests"-style wrapper around libcurl.
#include <nlohmann/json.hpp>    // nlohmann::json: header-only JSON parser/serializer with ergonomic Pythonic syntax.

// Anonymous namespace gives every name inside *internal linkage* — the modern replacement for `static` at file scope.
namespace {

using json = nlohmann::json;                 // Alias so we type "json" instead of the long namespace path everywhere.
using namespace std::string_view_literals;   // Brings the "..."sv suffix into scope (creates a constexpr string_view literal).

// Build-time constants. constexpr + string_view = no runtime allocation, no static-init-order problems.
constexpr auto kDefaultBaseUrl = "https://openrouter.ai/api/v1"sv;  // Endpoint used when OPENROUTER_BASE_URL is unset.
constexpr auto kModel          = "anthropic/claude-haiku-4.5"sv;    // Model OpenRouter routes the request to.

// Wraps std::getenv into something that distinguishes "unset / empty" from "set to a value" via std::optional.
// [[nodiscard]] makes the compiler warn if a caller throws away the return — meaningful for env reads.
[[nodiscard]] std::optional<std::string> get_env(const char* name) {
    // Init-statement form `if (decl; cond)` (C++17) — `value` exists only inside the if-block.
    // getenv returns nullptr if the variable is unset; we also treat "" as "missing" because it's almost always a misconfig.
    if (const char* value = std::getenv(name); value && *value) {
        return std::string{value};   // Take an owning copy — environment storage is process-global but not guaranteed stable.
    }
    return std::nullopt;             // Sentinel "no value" — caller decides how to react (default, error, etc.).
}

// Returns the JSON tool spec we advertise to the LLM each turn. Isolated in its own function so additional tools
// in later stages can be slotted in without touching the request-building code.
[[nodiscard]] json read_tool_spec() {
    return {
        {"type", "function"},                                              // OpenAI-compatible APIs require this discriminator.
        {"function", {                                                     // Nested object: the actual function definition.
            {"name", "Read"},                                              // The identifier the model uses when invoking the tool.
            {"description", "Read and return the contents of a file"},    // Plain-English hint that helps the model decide *when* to call this.
            {"parameters", {                                               // JSON Schema describing the call signature.
                {"type", "object"},                                        // The argument bag is a JSON object.
                {"properties", {                                           // Each property = one named parameter.
                    {"file_path", {                                        // Single parameter, named "file_path".
                        {"type", "string"},                                // Must be a JSON string (we feed it to std::ifstream).
                        {"description", "The path to the file to read"}   // Helps the model populate the argument with a sensible value.
                    }}
                }},
                {"required", json::array({"file_path"})}                   // Mark file_path as mandatory; json::array(...) disambiguates from object init.
            }}
        }}
    };
}

// Tool spec for Bash. The model passes a single shell command string; we run it and return merged stdout+stderr.
[[nodiscard]] json bash_tool_spec() {
    return {
        {"type", "function"},
        {"function", {
            {"name", "Bash"},
            {"description", "Execute a shell command and return its combined stdout and stderr output"},  // Be explicit about what's captured so the model knows error text comes back too.
            {"parameters", {
                {"type", "object"},
                {"properties", {
                    {"command", {
                        {"type", "string"},
                        {"description", "The shell command to execute"}
                    }}
                }},
                {"required", json::array({"command"})}
            }}
        }}
    };
}

// Tool spec for Write. Two required params (file_path + content) — order in "required" is informational only.
[[nodiscard]] json write_tool_spec() {
    return {
        {"type", "function"},
        {"function", {
            {"name", "Write"},
            {"description", "Write content to a file (creates it if missing, overwrites if it exists)"},  // Be explicit about overwrite semantics so the model doesn't hesitate.
            {"parameters", {
                {"type", "object"},
                {"properties", {
                    {"file_path", {
                        {"type", "string"},
                        {"description", "The path of the file to write to"}
                    }},
                    {"content", {
                        {"type", "string"},
                        {"description", "The content to write to the file"}
                    }}
                }},
                {"required", json::array({"file_path", "content"})}        // Both args mandatory — no point creating a file with no content target.
            }}
        }}
    };
}

// Reads the entire file at `path` into a std::string. Returns nullopt on open failure (missing file, no permission, etc.).
// Uses filesystem::file_size to pre-size the buffer so we allocate exactly once instead of growing repeatedly.
[[nodiscard]] std::optional<std::string> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);   // Binary mode: skip Windows \r\n translation; we want raw bytes.
    if (!file) {
        return std::nullopt;                      // Stream is in fail state — the file probably doesn't exist or isn't readable.
    }

    std::error_code ec;                                            // Non-throwing overload of file_size signals errors via ec instead of exceptions.
    const auto size = std::filesystem::file_size(path, ec);        // Cheap stat() call; gives us the exact buffer size.

    if (ec) {
        // Fallback: file_size failed (e.g. FIFO, /proc, or other non-regular file). Read byte-by-byte via streambuf iterators.
        return std::string{std::istreambuf_iterator<char>(file), {}};
    }

    std::string contents(static_cast<std::size_t>(size), '\0');    // Pre-allocate exactly `size` bytes filled with NULs.
    file.read(contents.data(), static_cast<std::streamsize>(size));// Single read() into our buffer — fastest path.
    contents.resize(static_cast<std::size_t>(file.gcount()));      // Trim if the read returned fewer bytes than requested.
    return contents;
}

// Writes `content` to `path`, creating any missing parent directories. Returns false on any I/O failure
// so the caller can surface a structured error to the model instead of crashing.
[[nodiscard]] bool write_file(const std::filesystem::path& path, std::string_view content) {
    if (const auto parent = path.parent_path(); !parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);              // No-op if the directory already exists; ignores spurious errors via ec.
        if (ec) {
            return false;                                              // Refuse to silently write to the wrong place if mkdir genuinely failed.
        }
    }

    // std::ios::trunc gives us "create-or-overwrite" semantics in one call (default for ofstream, but explicit > implicit).
    // Binary mode keeps the bytes we write byte-identical to what the model produced — no \n → \r\n translation on Windows.
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        return false;                                                  // Open failed — permissions, read-only filesystem, etc.
    }

    file.write(content.data(), static_cast<std::streamsize>(content.size()));  // Single write() — content is already in memory, no need to chunk.
    return file.good();                                                // Check the stream state *after* the write to catch partial-write failures (e.g. disk full).
}

// Runs `command` through the system shell and returns its merged stdout+stderr as a string.
// Uses POSIX popen — fine for the Linux runner. We don't expose the exit code separately because any
// failure message from the command itself ends up in stderr, which we already capture via `2>&1`.
[[nodiscard]] std::string run_shell_command(std::string_view command) {
    // Build "<cmd> 2>&1" so a single pipe captures both streams. Shell-level merge is simpler than
    // wiring up a second pipe with pipe()/fork()/dup2() and gives identical semantics for our purposes.
    const std::string full_command = std::string{command} + " 2>&1";

    // popen forks /bin/sh -c <full_command> and connects its stdout to us via a read-end FILE*.
    // Inherits our cwd, env, and file descriptors — which is exactly what the task requires
    // ("execute the command in the same directory as your program").
    std::FILE* pipe = ::popen(full_command.c_str(), "r");
    if (!pipe) {
        return std::format("Error: failed to spawn shell for command '{}'", command);
    }

    std::string output;
    std::array<char, 4096> buffer{};                                              // 4 KiB chunks — pipe-friendly and avoids touching the heap inside the read loop.
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe)) {    // fgets reads up to N-1 bytes or a newline, NUL-terminates the buffer.
        output.append(buffer.data());                                             // .append on a NUL-terminated C-string copies bytes up to the NUL — handles partial-line reads naturally.
    }

    ::pclose(pipe);   // Reaps the child and closes the FILE*. We deliberately ignore the exit code: the spec wants the output, and any error text is already in `output`.
    return output;
}

// Dispatches one tool_call from the LLM's response to the right handler and returns the result *as text*.
// In an agent loop we return the result instead of printing it, so it can be appended to the transcript and sent back to the model.
[[nodiscard]] std::string execute_tool_call(const json& tool_call) {
    const auto& function = tool_call.at("function");                                    // .at() throws on missing keys (operator[] would silently insert null).
    const auto name      = function.at("name").get<std::string>();                      // Tool identifier — must match a name we advertised.
    const auto args      = json::parse(function.at("arguments").get<std::string>());    // Per the OpenAI schema, "arguments" is a JSON-encoded *string*, not a nested object — parse it.

    if (name == "Read") {
        const auto file_path = args.at("file_path").get<std::string>();
        if (auto contents = read_file(file_path)) {
            return *contents;                                                            // Success: feed file contents back to the model as the tool result.
        }
        // Surface failure to the model rather than crashing — the model can read the error and decide how to recover.
        return std::format("Error: failed to read file '{}'", file_path);
    }

    if (name == "Write") {
        const auto file_path = args.at("file_path").get<std::string>();
        const auto content   = args.at("content").get<std::string>();
        if (write_file(file_path, content)) {
            // Short, machine-readable success string — the model uses this to confirm the write before responding to the user.
            return std::format("Wrote {} bytes to '{}'", content.size(), file_path);
        }
        return std::format("Error: failed to write file '{}'", file_path);
    }

    if (name == "Bash") {
        const auto command = args.at("command").get<std::string>();
        // run_shell_command always returns a string — even an empty one for silent successes (rm, mv, etc.).
        // We hand that back verbatim so the model sees exactly what the shell printed.
        return run_shell_command(command);
    }

    return std::format("Error: unknown tool '{}'", name);                                // Defensive: model hallucinated a tool we never advertised.
}

// One-shot helper that POSTs a chat-completion request and returns the raw cpr::Response.
// Centralising it lets the agent loop call it on every iteration without duplicating the URL/header boilerplate.
[[nodiscard]] cpr::Response post_chat_completion(std::string_view base_url,
                                                 std::string_view api_key,
                                                 const json& body) {
    return cpr::Post(
        cpr::Url{std::string{base_url} + "/chat/completions"},        // OpenRouter mirrors the OpenAI /chat/completions path.
        cpr::Header{                                                  // HTTP headers as a name→value map.
            {"Authorization", std::format("Bearer {}", api_key)},     // Standard Bearer-token auth scheme.
            {"Content-Type", "application/json"}                      // Tell the server we're sending JSON in the body.
        },
        cpr::Body{body.dump()}                                        // .dump() serialises the json object to a compact string.
    );
}

} // namespace

int main(int argc, char* argv[]) {
    // Wrap argv in a span so we get bounds-checked, range-friendly access instead of raw pointer arithmetic.
    const std::span<char*> args{argv, static_cast<std::size_t>(argc)};

    // Expected invocation: `<program> -p "<prompt>"`. Anything else is a usage error.
    if (args.size() < 3 || std::string_view{args[1]} != "-p"sv) {
        std::cerr << "Expected first argument to be '-p'\n";
        return 1;
    }

    const std::string_view prompt{args[2]};   // string_view: no copy — just a (pointer, length) view into argv[2]'s storage.
    if (prompt.empty()) {
        std::cerr << "Prompt must not be empty\n";
        return 1;
    }

    const auto api_key = get_env("OPENROUTER_API_KEY");
    if (!api_key) {
        std::cerr << "OPENROUTER_API_KEY is not set\n";
        return 1;
    }
    // value_or returns the contained value if present, otherwise the fallback — concise alternative to ternary.
    const auto base_url = get_env("OPENROUTER_BASE_URL").value_or(std::string{kDefaultBaseUrl});

    // ─── Agent loop state ───────────────────────────────────────────────
    // Conversation transcript: grows on every iteration. The model receives the entire history each turn,
    // which is how it "remembers" prior tool calls and their results across iterations.
    json messages = json::array({
        {{"role", "user"}, {"content", prompt}}    // Seed turn: the user's original prompt.
    });

    // Tools advertised every turn. Built once because the toolset is constant for the whole loop.
    const json tools = json::array({read_tool_spec(), write_tool_spec(), bash_tool_spec()});

    // ─── Agent loop ─────────────────────────────────────────────────────
    // Each iteration: send transcript → get assistant reply → either return final text, or execute tool(s) and continue.
    while (true) {
        // Rebuild the request body each turn so it reflects the latest transcript.
        const json request_body = {
            {"model", kModel},
            {"messages", messages},
            {"tools", tools}
        };

        const auto response = post_chat_completion(base_url, *api_key, request_body);
        if (response.status_code != 200) {
            std::cerr << std::format("HTTP error: {}\n", response.status_code);
            std::cerr << response.text << '\n';   // Echo the body — invaluable when the API rejects our schema.
            return 1;
        }

        const auto result = json::parse(response.text);
        if (!result.contains("choices") || result["choices"].empty()) {
            std::cerr << "No choices in response\n";
            return 1;
        }

        // The assistant's message for this turn — we need it both for inspection *and* for echoing back into the transcript.
        const auto& assistant_message = result["choices"][0]["message"];

        // Append the assistant turn to history. Without this, the next request would not include the model's
        // previous tool_calls, and the API would reject our subsequent "tool" messages as orphans.
        messages.push_back(assistant_message);

        // Termination check: no tool_calls means the model has produced final user-facing text and is done.
        const bool has_tool_calls = assistant_message.contains("tool_calls")
                                    && !assistant_message["tool_calls"].empty();
        if (!has_tool_calls) {
            // content can legitimately be null when the model decides to say nothing — guard against that.
            if (assistant_message.contains("content") && !assistant_message["content"].is_null()) {
                std::cout << assistant_message["content"].get<std::string>();
            }
            return 0;   // Normal exit — agent has finished its task.
        }

        // The schema permits the model to batch multiple tool calls in one turn — execute every one before responding.
        for (const auto& tool_call : assistant_message["tool_calls"]) {
            std::string tool_result = execute_tool_call(tool_call);

            // Append a "tool" message linking back to its tool_call_id. The API uses tool_call_id to correlate
            // results with the assistant's earlier tool_calls — required by the OpenAI message schema.
            messages.push_back({
                {"role", "tool"},
                {"tool_call_id", tool_call.at("id").get<std::string>()},
                {"content", tool_result}
            });
        }
        // Fall through to the next iteration: the augmented transcript now contains tool results, and the model
        // will react to them on the next call (further tool calls, or final text → loop exits).
    }
}
