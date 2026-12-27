#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ada_turbo {

using Token = std::uint32_t;

struct Proposal {
    std::size_t view = 0;
    std::size_t matched = 0;
    std::span<const Token> tokens;
};

// Immutable after construction. Each view is one independently tokenized
// rendering of the prompt. Proposals borrow storage from the index.
class PromptIndex {
    static constexpr std::uint32_t missing = std::numeric_limits<std::uint32_t>::max();
    static constexpr std::size_t anchor = 4;

    struct Head {
        std::uint32_t position = missing;
    };

    struct View {
        std::vector<Token> tokens;
        std::vector<Head> heads;
        std::vector<std::uint32_t> previous;

        // Collisions consume the probe budget but cannot cause false hits.
        std::size_t bucket(const Token* p) const {
            std::uint32_t hash = p[0];
            for (std::size_t i = 1; i < anchor; ++i)
                hash = (hash * 0x9e3779b1u) ^ p[i];
            hash ^= hash >> 16;
            return hash & (heads.size() - 1);
        }

        explicit View(std::vector<Token> input) : tokens(std::move(input)) {
            if (tokens.size() <= anchor) return;
            if (tokens.size() > missing) throw std::length_error("view exceeds 32-bit position range");
            std::size_t capacity = 1;
            while (capacity < tokens.size()) capacity *= 2;
            heads.resize(capacity);
            previous.resize(tokens.size() - anchor);
            // A candidate must have at least one following token.
            for (std::size_t pos = 0; pos < previous.size(); ++pos) {
                Head& head = heads[bucket(tokens.data() + pos)];
                previous[pos] = head.position;
                head.position = static_cast<std::uint32_t>(pos);
            }
        }
    };

    std::vector<View> views_;

public:
    explicit PromptIndex(std::vector<std::vector<Token>> views) {
        views_.reserve(views.size());
        for (auto& view : views) views_.emplace_back(std::move(view));
    }

    // Longest suffix among the inspected candidates wins. Ties favor the first
    // view, then the newest position within that view. Budget is per view.
    Proposal propose(std::span<const Token> history, std::size_t width,
                     std::size_t search_depth = 64, std::size_t probes = 64) const {
        Proposal best;
        const auto depth = std::min(history.size(), search_depth);
        if (!width || depth < anchor) return best;
        const Token* tail = history.data() + history.size() - anchor;
        for (std::size_t id = 0; id < views_.size(); ++id) {
            const View& v = views_[id];
            if (v.heads.empty()) continue;
            auto pos = v.heads[v.bucket(tail)].position;
            for (std::size_t seen = 0; pos != missing && seen < probes; ++seen, pos = v.previous[pos]) {
                // A tie cannot displace the current proposal. Test the first
                // token needed to beat it before walking a repetitive suffix.
                const std::size_t start = pos + anchor;
                if (best.matched && (start <= best.matched ||
                    v.tokens[start - 1 - best.matched] != history[history.size() - 1 - best.matched]))
                    continue;
                const Token* candidate = v.tokens.data() + pos;
                if (!std::equal(tail, tail + anchor, candidate)) continue;
                std::size_t length = anchor;
                while (length < depth && length - anchor < pos &&
                       history[history.size() - 1 - length] == v.tokens[pos - 1 - (length - anchor)])
                    ++length;
                if (length <= best.matched) continue;
                best = {id, length, {candidate + anchor, std::min(width, v.tokens.size() - start)}};
                if (length == depth) return best;
            }
        }
        return best;
    }
};

} // namespace ada_turbo
