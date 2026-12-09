// src/program/serve/prompt_handles.cpp - prompts held by handle, and what the idle slots hold of them (the slots).
#include "prefix_anchor.hpp"
#include "state.hpp"

#include <limits>

namespace basalt::program::serve {

const std::vector<int32_t>* Runtime::idle_ids(int b) const {
    if (b < 0 || (size_t) b >= bs.size() || bs[(size_t) b].active) return nullptr;
    // slot 0 beside a solo session holds that session's conversation in place
    if (b == 0 && slot0_solo() && live_ok && !live.empty()) return &live;
    return bs[(size_t) b].cached && !bs[(size_t) b].ids.empty() ? &bs[(size_t) b].ids : nullptr;
}

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media,
                                                   const std::vector<ImgKey>& imgs, bool has_imgs) const {
    std::vector<SlotMeet> out(bs.size());
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    // Image identity is exact for text-only prompts (no images) and for multimodal prompts whose embeddings were hashed.
    const bool check_imgs = !media || has_imgs;
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        const bool solo0 = b == 0 && slot0_solo() && live_ok && !live.empty();
        const auto& himgs = solo0 ? live_imgs : bs[b].imgs;
        const auto& cks = solo0 ? checks : bs[b].checks;
        out[b].held = (int64_t) h->size();
        const int64_t n = (int64_t) prompt.size();
        const int64_t shared = shared_start(prompt.data(), n, h->data(), (int64_t) h->size());
        int64_t match = slot_cover(prompt.data(), n, h->data(), (int64_t) h->size(), shared,
                                   !media && text_tokenizer_note.empty(), bytes);
        if (match > 0 && check_imgs && imgs_below(imgs, match) != imgs_below(himgs, match)) match = 0;
        // a checkpoint the prompt continues: the slot's canonical history, past the reply the model wrote in tokens
        // the client never sends back (its thinking), so the ids part but the bytes of the reply do not.  Counted only
        // inside what the slot's ids share, so a system prompt both conversations start with names neither.
        for (const ConvCheckpoint& c : cks) {
            const int64_t cl = (int64_t) c.ids.size();
            if (cl > match && cl <= shared && cl < n &&
                basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), prompt.data()) &&
                (!check_imgs || imgs_below(imgs, cl) == c.imgs))
                match = cl;
        }
        out[b].match = match;
    }
    return out;
}

bool Runtime::hash_embeddings_keys(const std::string& emb_path, const std::vector<int32_t>& ids,
                                   std::vector<ImgKey>& out) const {
    out.clear();
    if (emb_path.empty() || o.image_pad_id < 0) return false;
    std::FILE* ef = basalt::platform::open_file_utf8(emb_path, "rb");
    if (ef == nullptr) return false;
    const int64_t n = (int64_t) ids.size();
    const int64_t vpad = o.video_pad_id;
    const auto is_pad = [&](int32_t id) { return id == o.image_pad_id || (vpad >= 0 && id == vpad); };
    bool ok = true;
    uint8_t buf[65536];
    for (int64_t i = 0; ok && i < n;) {
        if (!is_pad(ids[(size_t) i])) { ++i; continue; }
        int32_t hdr[5];
        if (std::fread(hdr, sizeof(int32_t), 5, ef) != 5 || hdr[0] != kEmbeddingsMagic || hdr[1] < 1 || hdr[4] < 1) {
            ok = false;
            break;
        }
        int64_t run = 0;
        while (i + run < n && run < hdr[1] && ids[(size_t) (i + run)] == ids[(size_t) i]) ++run;
        if (hdr[1] != run || (i + run < n && ids[(size_t) (i + run)] == ids[(size_t) i])) {
            ok = false;
            break;
        }
        if ((uint64_t) hdr[1] > (std::numeric_limits<size_t>::max)() / sizeof(float) / (uint64_t) hdr[4]) {
            ok = false;
            break;
        }
        const int64_t grid[3] = {hdr[1], hdr[2], hdr[3]};
        uint64_t h = fnv1a(grid, sizeof grid);
        size_t rem = (size_t) hdr[1] * (size_t) hdr[4] * sizeof(float);
        while (rem > 0) {
            const size_t want = std::min(rem, sizeof buf);
            if (std::fread(buf, 1, want, ef) != want) { ok = false; break; }
            h = fnv1a(buf, want, h);
            rem -= want;
        }
        if (!ok) break;
        out.push_back({i, h});
        i += run;
    }
    std::fclose(ef);
    if (!ok) out.clear();
    return ok;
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
    if (!emb_path.empty()) p.has_imgs = hash_embeddings_keys(emb_path, p.ids, p.imgs);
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
    for (const SlotMeet& m : slot_meets(p.ids, p.media, p.imgs, p.has_imgs))
        reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held);
    if (pins.enabled()) {
        int64_t pm = 0;
        if (!p.media || p.has_imgs) {
            pm = pins.best(p.ids, p.imgs, cvec_cached).tokens;
        } else {
            // Without hashed image keys, text-only pins before the first media pad token are still guaranteed valid.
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
            pm = pins.best(pre, no_imgs, cvec_cached).tokens;
        }
        if (pm > 0) reply += " pin=" + std::to_string((long long) pm);
    }
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
