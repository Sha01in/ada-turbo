#include <ada_turbo/prompt_index.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace ada_turbo;
using Tokens = std::vector<Token>;
using Clock = std::chrono::steady_clock;

static Tokens read_tokens(const char* path) {
    auto* f = std::fopen(path, "rb");
    if (!f) throw std::runtime_error("cannot open token file");
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        throw std::runtime_error("token input must be seekable");
    }
    long bytes = std::ftell(f);
    if (bytes < 0 || bytes % sizeof(Token)) {
        std::fclose(f);
        throw std::runtime_error("token files need whole little-endian uint32 IDs");
    }
    std::rewind(f);
    Tokens ids(static_cast<std::size_t>(bytes) / sizeof(Token));
    const auto count = std::fread(ids.data(), sizeof(Token), ids.size(), f);
    std::fclose(f);
    if (count != ids.size()) throw std::runtime_error("could not read complete token file");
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

int main(int argc, char** argv) try {
    bool predict = argc > 1 && std::strcmp(argv[1], "--predict") == 0;
    int first = predict ? 2 : 1;
    if (argc < first + 2) {
        std::fprintf(stderr, "usage: ada-replay [--predict] answer.ids raw.ids [view.ids ...]\n");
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
        return 0;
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
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "ada-replay: %s\n", e.what());
    return 1;
}
