#include <ada_turbo/prompt_index.hpp>
#include <cstdio>
#include <cstdlib>

using namespace ada_turbo;
using Tokens = std::vector<Token>;
using Views = std::vector<Tokens>;

static void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "failed at line %d\n", line);
        std::exit(1);
    }
}
#define CHECK(x) check((x), __LINE__)

static Proposal reference(const Views& views, const Tokens& history, std::size_t width,
                          std::size_t depth) {
    Proposal best;
    if (!width) return best;
    for (std::size_t id = 0; id < views.size(); ++id) {
        const auto& v = views[id];
        for (std::size_t end = v.size(); end > 1;) {
            --end;
            std::size_t n = 0;
            while (n < depth && n < end && n < history.size()
                   && history[history.size()-1-n] == v[end-1-n]) ++n;
            if (n >= 4 && n > best.matched)
                best = {id, n, {v.data() + end, std::min(width, v.size() - end)}};
        }
    }
    return best;
}

static std::uint32_t next_number() {
    static std::uint32_t seed = 431293;
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}

int main() {
    Tokens query = {0, 1, 2, 3, 4};
    PromptIndex empty({});
    CHECK(empty.propose(query, 3).tokens.empty());
    PromptIndex index({{}, {1,2,3,4}, {1,2,3,4,5,1,2,3,4,6}, {0,1,2,3,4,7,8}});
    auto p = index.propose(query, 5);
    CHECK(p.view == 3 && p.matched == 5 && p.tokens.size() == 2 && p.tokens[1] == 8);
    p = index.propose(query, 1, 4);
    CHECK(p.view == 2 && p.tokens.size() == 1 && p.tokens[0] == 6);
    CHECK(index.propose(query, 0).tokens.empty());
    CHECK(index.propose(query, 1, 3).tokens.empty());
    CHECK(index.propose(query, 1, 4, 0).tokens.empty());
    PromptIndex split({{0,1,2}, {3,4,5}});
    CHECK(split.propose(query, 4).tokens.empty());
    PromptIndex full_range({{0xffffffffu,0x80000000u,0,1,0xffffffffu}});
    Tokens high = {0xffffffffu,0x80000000u,0,1};
    CHECK(full_range.propose(high, 2).tokens[0] == 0xffffffffu);
    PromptIndex tied({{0,1,2,3,4,6}, {0,1,2,3,4,7}});
    CHECK(tied.propose(query, 4).tokens[0] == 6);
    // With only one probe the newest four-token match hides an older, longer one.
    PromptIndex bounded({{0,1,2,3,4,7,1,2,3,4,8}});
    p = bounded.propose(query, 1, 64, 1);
    CHECK(p.matched == 4 && p.tokens[0] == 8);
    p = bounded.propose(query, 1, 64, 2);
    CHECK(p.matched == 5 && p.tokens[0] == 7);
    PromptIndex per_view({{1,2,3,4,6}, {0,1,2,3,4,7}});
    p = per_view.propose(query, 1, 64, 1);
    CHECK(p.view == 1 && p.matched == 5 && p.tokens[0] == 7);
    // All views are shorter than the probe budget. Exhaustive comparison
    // covers collisions, short prompts, repeated IDs and partial drafts.
    for (int trial = 0; trial < 5000; ++trial) {
        Views v(1 + next_number() % 5);
        for (auto& row : v) {
            row.resize(next_number() % 60);
            for (auto& t : row) t = next_number() % 4;
        }
        Tokens history(next_number() % 32);
        for (auto& t : history) t = next_number() % 4;
        const auto width = next_number() % 17;
        const auto depth = next_number() % 25;
        PromptIndex candidate(v);
        auto actual = candidate.propose(history, width, depth);
        auto expected = reference(v, history, width, depth);
        CHECK(actual.matched == expected.matched && actual.view == expected.view);
        CHECK(std::equal(actual.tokens.begin(), actual.tokens.end(), expected.tokens.begin(), expected.tokens.end()));
    }
    std::puts("prompt index: edge cases and 5000 reference comparisons passed");
}
