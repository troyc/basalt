// src/program/serve/prompt_handles.cpp - prompts held by handle, and what the idle slots hold of them (the slots).
#include "prefix_anchor.hpp"
#include "state.hpp"

namespace basalt::program::serve {

const std::vector<int32_t>* Runtime::idle_ids(int b) const {
    if (b < 0 || (size_t) b >= bs.size() || bs[(size_t) b].active) return nullptr;
    // slot 0 beside a solo session holds that session's conversation in place
    if (b == 0 && slot0_solo() && live_ok && !live.empty()) return &live;
    return bs[(size_t) b].cached && !bs[(size_t) b].ids.empty() ? &bs[(size_t) b].ids : nullptr;
}

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media) const {
    std::vector<SlotMeet> out(bs.size());
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        out[b].held = (int64_t) h->size();
        const int64_t n = (int64_t) prompt.size();
        const int64_t shared = shared_start(prompt.data(), n, h->data(), (int64_t) h->size());
        int64_t match = slot_cover(prompt.data(), n, h->data(), (int64_t) h->size(), shared,
                                   !media && text_tokenizer_note.empty(), bytes);
        // a checkpoint the prompt continues: the slot's canonical history, past the reply the model wrote in tokens
        // the client never sends back (its thinking), so the ids part but the bytes of the reply do not.  Counted only
        // inside what the slot's ids share, so a system prompt both conversations start with names neither.
        const auto& cks = b == 0 && slot0_solo() && live_ok && !live.empty() ? checks : bs[b].checks;
        for (const ConvCheckpoint& c : cks) {
            const int64_t cl = (int64_t) c.ids.size();
            if (cl > match && cl <= shared && cl < n &&
                basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), prompt.data()))
                match = cl;
        }
        out[b].match = match;
    }
    return out;
}

uint64_t Runtime::hold_prompt(HeldPrompt&& p) {
    std::lock_guard<std::mutex> lk(gent_mu);
    const uint64_t handle = ++gent_seq;
    while (prompts.size() >= prompts_cap()) prompts.erase(prompts.begin());   // a request that never freed its prompt
    prompts[handle] = std::move(p);
    return handle;
}

void Runtime::take_prompt_ids(const std::string& cmd) {
    HeldPrompt p;
    const char* at = cmd.c_str() + 7;
    for (;;) {
        while (*at == ' ') ++at;
        if (std::strncmp(at, "img", 3) == 0 && (at[3] == ' ' || at[3] == '\0')) {
            p.media = true;
            at += 3;
            continue;
        }
        if (std::strncmp(at, "pin=", 4) == 0) {
            at += 4;
            const char* end = at;
            while (*end != '\0' && *end != ' ') ++end;
            std::string pin_str(at, (size_t) (end - at));
            std::string pe;
            if (!cli::parse_i64_list(pin_str.c_str(), p.pins, pe)) {
                std::printf("PROMPT ERR bad pin list: %s\n", pe.c_str());
                std::fflush(stdout);
                return;
            }
            at = end;
            continue;
        }
        break;
    }
    std::vector<int64_t> v;
    std::string pe;
    if (!cli::parse_i64_list(at, v, pe)) {
        std::printf("PROMPT ERR bad request: %s\n", pe.c_str());
        std::fflush(stdout);
        return;
    }
    for (int64_t t : p.pins) {
        if (t < 1 || t >= (int64_t) v.size()) {
            std::printf("PROMPT ERR pin_past_end token=%lld prompt=%zu: cache_prefix tokens (%lld) must be less than prompt length (%zu)\n",
                        (long long) t, v.size(), (long long) t, v.size());
            std::fflush(stdout);
            return;
        }
    }
    p.ids.assign(v.begin(), v.end());
    const size_t n = p.ids.size();
    const uint64_t handle = hold_prompt(std::move(p));
    std::printf("PROMPT %llu %zu\n", (unsigned long long) handle, n);
    std::fflush(stdout);
}

void Runtime::prompt_command(const std::string& cmd) {
    const uint64_t handle = std::strtoull(cmd.c_str() + 6, nullptr, 10);
    if (cmd.rfind("PFREE ", 0) == 0) {
        std::lock_guard<std::mutex> lk(gent_mu);
        prompts.erase(handle);
        return;
    }
    HeldPrompt p;
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = prompts.find(handle);
        if (it == prompts.end()) {
            std::printf("ERR the held prompt is gone\n");
            std::fflush(stdout);
            return;
        }
        p = it->second;
    }
    std::string reply = "PMATCH " + std::to_string((unsigned long long) handle);
    for (const SlotMeet& m : slot_meets(p.ids, p.media))
        reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held);
    if (!p.media && pins.enabled()) {
        const std::vector<ImgKey> no_imgs;
        const int64_t pm = pins.best(p.ids, no_imgs, cvec_cached).tokens;
        if (pm > 0) reply += " pin=" + std::to_string((long long) pm);
    }
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
