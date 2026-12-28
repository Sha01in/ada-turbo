// Included by llama.cpp's common/speculative.cpp after common_speculative_impl.
#pragma once

#include <ada_turbo/prompt_index.hpp>
#include "json.h"

#include <array>
#include <optional>

struct ada_prompt_draft final : common_speculative_impl {
    using Tokens = std::vector<ada_turbo::Token>;

    struct Slot {
        std::optional<ada_turbo::PromptIndex> index;
        size_t prompt_size = 0;
    };

    const llama_vocab * vocab;
    std::vector<Slot> slots;

    ada_prompt_draft(const common_params_speculative & params, uint32_t count)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_ADA, count, params.ada_n_max),
          vocab(llama_model_get_vocab(llama_get_model(params.draft.ctx_tgt))), slots(count) {
        SPC_INF("adding speculative implementation 'ada-turbo', max draft = %d\n", n_max);
    }

    void begin(llama_seq_id id, const llama_tokens & prompt) override {
        if (id < 0 || static_cast<size_t>(id) >= slots.size()) {
            return;
        }
        auto & slot = slots[id];
        slot.index.reset();
        slot.prompt_size = prompt.size();

        // Token boundaries can move at every quote or newline. Tokenize each
        // rendering independently without interpreting special-token strings.
        const auto text = common_detokenize(vocab, prompt, false);
        const auto quoted = common_json::make(text).dump_safe();
        const auto escaped = quoted.substr(1, quoted.size() - 2);
        std::vector<Tokens> views;
        auto add = [&](const std::string & rendering) {
            const auto ids = common_tokenize(vocab, rendering, false, false);
            views.emplace_back(ids.begin(), ids.end());
        };
        add(text);
        if (escaped != text) {
            add(escaped);
        }
        slot.index.emplace(std::move(views));
    }

    void draft(common_speculative_draft_params_vec & requests) override {
        for (size_t i = 0; i < std::min(requests.size(), slots.size()); ++i) {
            auto & req = requests[i];
            const auto & slot = slots[i];
            if (!req.drafting || !slot.index || n_max <= 0 || req.prompt->size() < slot.prompt_size) {
                continue;
            }

            // The server owns rollback. Use its committed suffix each time.
            // id_last is sampled but has not yet entered the KV cache.
            std::array<ada_turbo::Token, 64> history;
            const size_t count = std::min(history.size() - 1, req.prompt->size() - slot.prompt_size);
            std::copy_n(req.prompt->end() - count, count, history.begin());
            history[count] = static_cast<ada_turbo::Token>(req.id_last);
            const int width = req.n_max > 0 ? std::min(req.n_max, n_max) : n_max;
            const auto proposal = slot.index->propose({history.data(), count + 1}, width);
            if (!proposal.tokens.empty()) {
                req.result->assign(proposal.tokens.begin(), proposal.tokens.end());
            }
        }
    }

    bool process(const common_batch &) override { return true; }
    void accept(llama_seq_id, uint16_t, bool) override {}
};
