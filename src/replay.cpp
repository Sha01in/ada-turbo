#include <ada_turbo/prompt_index.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#include <cwchar>
#endif

using namespace ada_turbo;
using Tokens = std::vector<Token>;
using Clock = std::chrono::steady_clock;

// Windows CRT narrow argv can silently map two distinct file names to the
// same string. FTLC's POSIX runtime handles UTF-8 argv and paths natively.
#ifdef _WIN32
using PathChar = wchar_t;
#else
using PathChar = char;
#endif

static Tokens read_tokens(const PathChar* path) {
#ifdef _WIN32
    std::FILE* f = nullptr;
    _wfopen_s(&f, path, L"rb");
#else
    auto* f = std::fopen(path, "rb");
#endif
    if (!f) throw std::runtime_error("cannot open token file");
#ifdef _WIN32
    const auto bytes = _fseeki64(f, 0, SEEK_END) == 0 ? _ftelli64(f) : -1;
#else
    const auto bytes = std::fseek(f, 0, SEEK_END) == 0 ? std::ftell(f) : -1;
#endif
    if (bytes < 0 || std::fseek(f, 0, SEEK_SET) != 0) {
        std::fclose(f);
        throw std::runtime_error("token input must be seekable");
    }
    if (bytes % sizeof(Token)) {
        std::fclose(f);
        throw std::runtime_error("token files need whole little-endian uint32 IDs");
    }
    Tokens ids(static_cast<std::size_t>(bytes) / sizeof(Token));
    const auto count = ids.empty() ? 0 : std::fread(ids.data(), sizeof(Token), ids.size(), f);
    std::fclose(f);
    if (count != ids.size()) throw std::runtime_error("could not read complete token file");
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    for (auto& id : ids) id = __builtin_bswap32(id);
#endif
    return ids;
}

struct Totals {
    std::size_t steps = 0;
    std::size_t proposed = 0;
    std::size_t accepted = 0;
};

static Totals replay(const PromptIndex& index, const Tokens& answer) {
    Totals r;
    std::size_t pos = 0;
    while (pos < answer.size()) {
        // The proposer sees only the committed prefix. The held-out answer
        // stands in for greedy target verification, including its bonus token.
        auto p = index.propose({answer.data(), pos}, 16);
        r.proposed += p.tokens.size();
        std::size_t keep = 0;
        while (keep < p.tokens.size() && keep < answer.size() - pos &&
               p.tokens[keep] == answer[pos + keep]) ++keep;
        r.accepted += keep;
        pos += keep;
        if (pos < answer.size()) ++pos;
        ++r.steps;
    }
    return r;
}

static double us_since(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

static int finish_output() {
    if (std::fflush(stdout) || std::ferror(stdout))
        throw std::runtime_error("could not write JSON output");
    return 0;
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
    bool predict = argc > 1 && std::wcscmp(argv[1], L"--predict") == 0;
#else
int main(int argc, char** argv) try {
    bool predict = argc > 1 && std::strcmp(argv[1], "--predict") == 0;
#endif
    int first = predict ? 2 : 1;
    if (argc < first + 2) {
#ifdef _WIN32
        std::fprintf(stderr, "usage: %ls [--predict] answer.ids raw.ids [view.ids ...]\n", argv[0]);
#else
        std::fprintf(stderr, "usage: %s [--predict] answer.ids raw.ids [view.ids ...]\n", argv[0]);
#endif
        return 2;
    }
    Tokens answer = read_tokens(argv[first]);
    std::vector<Tokens> views;
    for (int i = first + 1; i < argc; ++i) views.push_back(read_tokens(argv[i]));
    if (predict) {
        PromptIndex index(std::move(views));
        auto p = index.propose(answer, 16);
        std::printf("{\"matched\":%zu,\"view\":", p.matched);
        if (p.matched) std::printf("%zu", p.view);
        else std::printf("null");
        std::printf(",\"draft\":[");
        for (std::size_t i = 0; i < p.tokens.size(); ++i)
            std::printf("%s%u", i ? "," : "", static_cast<unsigned>(p.tokens[i]));
        std::puts("]}");
        return finish_output();
    }
    constexpr int rounds = 21;
    std::vector<double> build, lookup;
    Totals expected;
    for (int i = -1; i < rounds; ++i) {
        auto input = views;
        auto start = Clock::now();
        PromptIndex index(std::move(input));
        auto built = us_since(start);
        start = Clock::now();
        auto result = replay(index, answer);
        auto elapsed = us_since(start);
        if (i < 0) { expected = result; continue; }
        if (result.steps != expected.steps || result.proposed != expected.proposed ||
            result.accepted != expected.accepted) throw std::runtime_error("non-deterministic replay");
        build.push_back(built);
        lookup.push_back(elapsed);
    }
    std::sort(build.begin(), build.end());
    std::sort(lookup.begin(), lookup.end());
    std::printf("{\"tokens\":%zu,\"steps\":%zu,\"proposed\":%zu,\"accepted\":%zu,"
                "\"rounds\":%d,\"index_median_us\":%.3f,\"replay_median_us\":%.3f}\n",
                answer.size(), expected.steps, expected.proposed, expected.accepted,
                rounds, build[rounds/2], lookup[rounds/2]);
    return finish_output();
} catch (const std::exception& e) {
    std::fprintf(stderr, "ada-turbo: %s\n", e.what());
    return 1;
}
