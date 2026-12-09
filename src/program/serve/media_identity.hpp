// src/program/serve/media_identity.hpp - image/video identity keys and slot matching (header-only, CPU).
#pragma once

#include "prefix_anchor.hpp"
#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace basalt::program::serve {

inline constexpr int32_t kEmbeddingsMagic = 0x31455653;

inline uint64_t fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull) {
    const auto* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

inline std::vector<basalt::core::ConversationImageKey> filter_imgs_below(
    const std::vector<basalt::core::ConversationImageKey>& all, int64_t limit) {
    std::vector<basalt::core::ConversationImageKey> out;
    for (const auto& k : all)
        if (k.start < limit) out.push_back(k);
    return out;
}

/// Format detected at the start of an embeddings file.
enum class EmbeddingsFileKind { invalid, evs1, svm1 };

/// Inspects the first 5 bytes of `ef` to classify the file format.
/// Leaves `ef` right after `"SVM1\n"` for manifests and rewound to offset 0 otherwise.
inline EmbeddingsFileKind detect_embeddings_kind(std::FILE* ef) {
    if (ef == nullptr) return EmbeddingsFileKind::invalid;
    char magic[5] = {};
    const size_t got = std::fread(magic, 1, 5, ef);
    if (got == 5 && std::memcmp(magic, "SVM1\n", 5) == 0) return EmbeddingsFileKind::svm1;
    std::rewind(ef);
    if (got < 4) return EmbeddingsFileKind::invalid;
    int32_t m = 0;
    std::memcpy(&m, magic, sizeof m);
    return m == kEmbeddingsMagic ? EmbeddingsFileKind::evs1 : EmbeddingsFileKind::invalid;
}

/// Stream-hashes each EVS1 record in `ef` (positioned at byte 0) against pad runs in `ids`.
/// Produces keys identical to SessionRequest::prepare_image().
inline bool hash_evs1_stream(std::FILE* ef, const std::vector<int32_t>& ids, int64_t image_pad_id,
                             int64_t video_pad_id, std::vector<basalt::core::ConversationImageKey>& out) {
    out.clear();
    if (ef == nullptr || (image_pad_id < 0 && video_pad_id < 0)) return false;
    const int64_t n = (int64_t) ids.size();
    const auto is_pad = [&](int32_t id) {
        return (image_pad_id >= 0 && id == image_pad_id) || (video_pad_id >= 0 && id == video_pad_id);
    };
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
    if (!ok) out.clear();
    return ok;
}

/// Resolves each handle in an SVM1 manifest (`ef` positioned right after "SVM1\n") via `lookup(handle, n_rows, hash)`
/// against pad runs in `ids`.
template <class Lookup>
inline bool resolve_svm1_stream(std::FILE* ef, const std::vector<int32_t>& ids, int64_t image_pad_id,
                                int64_t video_pad_id, Lookup&& lookup,
                                std::vector<basalt::core::ConversationImageKey>& out) {
    out.clear();
    if (ef == nullptr || (image_pad_id < 0 && video_pad_id < 0)) return false;
    const int64_t n = (int64_t) ids.size();
    const auto is_pad = [&](int32_t id) {
        return (image_pad_id >= 0 && id == image_pad_id) || (video_pad_id >= 0 && id == video_pad_id);
    };
    bool ok = true;
    for (int64_t i = 0; ok && i < n;) {
        if (!is_pad(ids[(size_t) i])) { ++i; continue; }
        std::string handle;
        for (int c; (c = std::fgetc(ef)) != EOF && c != '\n';) {
            if (handle.size() >= 256) { ok = false; break; }
            handle.push_back((char) c);
        }
        if (!ok || handle.empty()) { ok = false; break; }
        int n_rows = 0;
        uint64_t hash = 0;
        if (!lookup(handle, n_rows, hash) || n_rows < 1) { ok = false; break; }
        int64_t run = 0;
        while (i + run < n && run < n_rows && ids[(size_t) (i + run)] == ids[(size_t) i]) ++run;
        if (n_rows != run || (i + run < n && ids[(size_t) (i + run)] == ids[(size_t) i])) {
            ok = false;
            break;
        }
        out.push_back({i, hash});
        i += run;
    }
    if (ok && std::fgetc(ef) != EOF) ok = false;
    if (!ok) out.clear();
    return ok;
}

/// Prompt tokens covered by one idle slot (`held`, `held_imgs`, `checks`, `held_cvec`), checking image identities
/// whenever `check_imgs` is true (text-only prompts and resolved multimodal prompts) and requiring matching `cvec`.
template <class Bytes>
inline int64_t slot_match_tokens(const std::vector<int32_t>& prompt, bool media,
                                 const std::vector<basalt::core::ConversationImageKey>& imgs, bool has_imgs,
                                 bool cvec, const std::vector<int32_t>& held,
                                 const std::vector<basalt::core::ConversationImageKey>& held_imgs,
                                 const std::vector<basalt::core::ConversationCheckpoint>& checks, bool held_cvec,
                                 bool allow_respell, Bytes bytes) {
    if (held.empty() || held_cvec != cvec) return 0;
    const bool check_imgs = !media || has_imgs;
    const int64_t n = (int64_t) prompt.size();
    const int64_t shared = shared_start(prompt.data(), n, held.data(), (int64_t) held.size());
    int64_t match = slot_cover(prompt.data(), n, held.data(), (int64_t) held.size(), shared,
                               !media && allow_respell, bytes);
    if (match > 0 && check_imgs && filter_imgs_below(imgs, match) != filter_imgs_below(held_imgs, match)) match = 0;
    for (const basalt::core::ConversationCheckpoint& c : checks) {
        const int64_t cl = (int64_t) c.ids.size();
        if (cl > match && cl <= shared && cl < n &&
            basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), prompt.data()) &&
            (!check_imgs || filter_imgs_below(imgs, cl) == c.imgs))
            match = cl;
    }
    return match;
}

}  // namespace basalt::program::serve
