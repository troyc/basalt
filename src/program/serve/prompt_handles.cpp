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

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media,
                                                   const std::vector<ImgKey>& imgs, bool has_imgs,
                                                   bool cvec) const {
    std::vector<SlotMeet> out(bs.size());
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        const bool solo0 = b == 0 && slot0_solo() && live_ok && !live.empty();
        const auto& himgs = solo0 ? live_imgs : bs[b].imgs;
        const auto& cks = solo0 ? checks : bs[b].checks;
        const bool hcvec = solo0 ? cvec_cached : bs[b].cvec;
        out[b].held = (int64_t) h->size();
        out[b].match = slot_match_tokens(prompt, media, imgs, has_imgs, cvec, *h, himgs, cks, hcvec,
                                         text_tokenizer_note.empty(), bytes);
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
    std::string emb_path;
    const char* at = cmd.c_str() + 7;
    for (;;) {
        while (*at == ' ') ++at;
        if (std::strncmp(at, "img", 3) == 0 && (at[3] == ' ' || at[3] == '\0')) {
            p.media = true;
            at += 3;
            continue;
        }
        if (std::strncmp(at, "emb=", 4) == 0) {
            at += 4;
            const char* end = at;
            while (*end != '\0' && *end != ' ') ++end;
            emb_path.assign(at, (size_t) (end - at));
            p.media = true;
            at = end;
            continue;
        }
        if (std::strncmp(at, "cvec=", 5) == 0 && (at[5] == '0' || at[5] == '1') && (at[6] == ' ' || at[6] == '\0')) {
            p.cvec = at[5] != '0';
            at += 6;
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
            if (p.pins.size() > basalt::core::kMaxPinsPerRequest) {
                std::printf("PROMPT ERR cache_prefix allows at most %zu boundaries per request\n",
                            basalt::core::kMaxPinsPerRequest);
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
    // Both embeddings formats are resolved on the command thread (PMATCH): the reader thread answers STOP and other
    // PROMPT lines at once, and never waits on a file read or a hash.
    if (!emb_path.empty()) p.emb_path = std::move(emb_path);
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
    if (!p.has_imgs && !p.emb_path.empty()) {
        if (std::FILE* ef = basalt::platform::open_file_utf8(p.emb_path, "rb")) {
            const EmbeddingsFileKind kind = detect_embeddings_kind(ef);
            bool ok = false;
            if (kind == EmbeddingsFileKind::evs1) {
                ok = hash_evs1_stream(ef, p.ids, o.image_pad_id, o.video_pad_id, p.imgs);
            } else if (kind == EmbeddingsFileKind::svm1) {
                ok = resolve_svm1_stream(ef, p.ids, o.image_pad_id, o.video_pad_id,
                                         [this](const std::string& h, int& nr, uint64_t& hash) {
                                             return lookup_media_handle(h, nr, hash);
                                         },
                                         p.imgs);
            }
            std::fclose(ef);
            if (ok) {   // the path stays: the request's image load takes these keys for the same file (held_imgs)
                p.has_imgs = true;
                std::lock_guard<std::mutex> lk(gent_mu);
                if (const auto it = prompts.find(handle); it != prompts.end()) {
                    it->second.imgs = p.imgs;
                    it->second.has_imgs = true;
                }
            }
        }
    }
    std::string reply = "PMATCH " + std::to_string((unsigned long long) handle);
    for (const SlotMeet& m : slot_meets(p.ids, p.media, p.imgs, p.has_imgs, p.cvec))
        reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held);
    if (pins.enabled()) {
        int64_t pm = 0;
        if (!p.media || p.has_imgs) {
            pm = std::max(pins.best(p.ids, p.imgs, p.cvec).tokens, best_pending_pin_match(p.ids, p.imgs, p.cvec));
        } else {
            // Without resolved image keys, text-only pins before the first media pad token are still valid.
            const int64_t vpad = o.video_pad_id;
            const auto is_pad = [&](int32_t id) {
                return (o.image_pad_id >= 0 && id == o.image_pad_id) || (vpad >= 0 && id == vpad);
            };
            size_t first_media = p.ids.size();
            for (size_t i = 0; i < p.ids.size(); ++i)
                if (is_pad(p.ids[i])) { first_media = i; break; }
            const size_t limit = std::min(first_media + 1, p.ids.size());
            const std::vector<int32_t> pre(p.ids.begin(), p.ids.begin() + (std::ptrdiff_t) limit);
            const std::vector<ImgKey> no_imgs;
            pm = std::max(pins.best(pre, no_imgs, p.cvec).tokens, best_pending_pin_match(pre, no_imgs, p.cvec));
        }
        if (pm > 0) reply += " pin=" + std::to_string((long long) pm);
    }
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
