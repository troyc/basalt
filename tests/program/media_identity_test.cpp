#include "program/serve/media_cache.hpp"
#include "program/serve/media_identity.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

using basalt::core::ConversationCheckpoint;
using basalt::core::ConversationImageKey;
using basalt::program::serve::EmbeddingsFileKind;
using basalt::program::serve::MediaCache;
using basalt::program::serve::detect_embeddings_kind;
using basalt::program::serve::fnv1a;
using basalt::program::serve::hash_evs1_stream;
using basalt::program::serve::kEmbeddingsMagic;
using basalt::program::serve::resolve_svm1_stream;
using basalt::program::serve::slot_match_tokens;

struct TestBlock {
    std::shared_ptr<const std::vector<float>> rows;
    int n_rows = 0;
    uint64_t hash = 0;
};

uint64_t expected_hash(int n_rows, int nx, int ny, const std::vector<float>& rows) {
    const int64_t dims[3] = {n_rows, nx, ny};
    uint64_t h = fnv1a(dims, sizeof dims);
    return fnv1a(rows.data(), rows.size() * sizeof(float), h);
}

void write_evs1_record(std::FILE* f, int n_rows, int nx, int ny, int width, const std::vector<float>& rows) {
    const int32_t hdr[5] = {kEmbeddingsMagic, n_rows, nx, ny, width};
    std::fwrite(hdr, sizeof hdr, 1, f);
    std::fwrite(rows.data(), sizeof(float), rows.size(), f);
}

}  // namespace

int run_media_identity_test() {
    int failures = 0;
    const auto check = [&](bool ok, const char* text) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", text);
        if (!ok) ++failures;
    };

    // 1. EVS1 stream hashing matches SessionRequest::prepare_image formula and detects mismatches.
    {
        const std::vector<float> rows_a = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        const std::vector<float> rows_b = {9.0f, 8.0f, 7.0f, 6.0f};
        std::FILE* f = std::tmpfile();
        write_evs1_record(f, 2, 2, 1, 4, rows_a);
        write_evs1_record(f, 1, 1, 1, 4, rows_b);
        std::rewind(f);

        check(detect_embeddings_kind(f) == EmbeddingsFileKind::evs1, "detects EVS1 magic and rewinds");
        const std::vector<int32_t> ids = {10, 11, 999, 999, 12, 998, 13};
        std::vector<ConversationImageKey> keys;
        const bool ok = hash_evs1_stream(f, ids, /*image_pad_id=*/999, /*video_pad_id=*/998, keys);
        std::fclose(f);
        check(ok && keys.size() == 2 &&
              keys[0] == ConversationImageKey{2, expected_hash(2, 2, 1, rows_a)} &&
              keys[1] == ConversationImageKey{5, expected_hash(1, 1, 1, rows_b)},
              "EVS1 stream hash matches image and video pad runs");
    }
    {
        // Pad run length mismatch fails cleanly.
        const std::vector<float> rows = {1.0f, 2.0f, 3.0f, 4.0f};
        std::FILE* f = std::tmpfile();
        write_evs1_record(f, 2, 2, 1, 2, rows);
        std::rewind(f);
        const std::vector<int32_t> bad_ids = {10, 999, 999, 999, 11};
        std::vector<ConversationImageKey> keys;
        const bool ok = hash_evs1_stream(f, bad_ids, 999, -1, keys);
        std::fclose(f);
        check(!ok && keys.empty(), "EVS1 rejects mismatched pad run length");
    }
    {
        // Truncated EVS1 payload fails cleanly.
        const std::vector<float> rows = {1.0f, 2.0f};
        std::FILE* f = std::tmpfile();
        const int32_t hdr[5] = {kEmbeddingsMagic, 2, 2, 1, 4};
        std::fwrite(hdr, sizeof hdr, 1, f);
        std::fwrite(rows.data(), sizeof(float), rows.size(), f);
        std::rewind(f);
        const std::vector<int32_t> ids = {10, 999, 999, 11};
        std::vector<ConversationImageKey> keys;
        const bool ok = hash_evs1_stream(f, ids, 999, -1, keys);
        std::fclose(f);
        check(!ok && keys.empty(), "EVS1 rejects truncated payload");
    }

    // 2. SVM1 manifest resolution against MediaCache.
    {
        MediaCache<TestBlock> cache(4096);
        const std::vector<float> rows_a = {1.0f, 2.0f, 3.0f, 4.0f};
        const std::vector<float> rows_b = {5.0f, 6.0f, 7.0f, 8.0f};
        const uint64_t ha = expected_hash(2, 2, 1, rows_a);
        const uint64_t hb = expected_hash(2, 2, 1, rows_b);
        const std::string id_a = cache.put({std::make_shared<const std::vector<float>>(rows_a), 2, ha});
        const std::string id_b = cache.put({std::make_shared<const std::vector<float>>(rows_b), 2, hb});

        auto lookup = [&](const std::string& h, int& nr, uint64_t& hash) {
            TestBlock b;
            if (!cache.get(h, b)) return false;
            nr = b.n_rows;
            hash = b.hash;
            return true;
        };

        std::FILE* f = std::tmpfile();
        const std::string manifest = "SVM1\n" + id_a + "\n" + id_b + "\n";
        std::fwrite(manifest.data(), 1, manifest.size(), f);
        std::rewind(f);

        check(detect_embeddings_kind(f) == EmbeddingsFileKind::svm1, "detects SVM1 manifest header");
        const std::vector<int32_t> ids = {1, 2, 999, 999, 3, 999, 999, 4};
        std::vector<ConversationImageKey> keys;
        const bool ok = resolve_svm1_stream(f, ids, 999, -1, lookup, keys);
        std::fclose(f);
        check(ok && keys.size() == 2 &&
              keys[0] == ConversationImageKey{2, ha} &&
              keys[1] == ConversationImageKey{5, hb},
              "SVM1 resolves cached handles to exact image keys");

        // Missing handle fails cleanly.
        std::FILE* mf = std::tmpfile();
        const std::string miss = "SVM1\nmissing-handle\n";
        std::fwrite(miss.data(), 1, miss.size(), mf);
        std::rewind(mf);
        check(detect_embeddings_kind(mf) == EmbeddingsFileKind::svm1, "detects SVM1 before cache miss");
        const std::vector<int32_t> one_img = {1, 999, 999, 2};
        const bool ok_miss = resolve_svm1_stream(mf, one_img, 999, -1, lookup, keys);
        std::fclose(mf);
        check(!ok_miss && keys.empty(), "SVM1 rejects unknown cache handle");

        // Extra manifest line fails cleanly.
        std::FILE* ef = std::tmpfile();
        const std::string extra = "SVM1\n" + id_a + "\n" + id_b + "\n";
        std::fwrite(extra.data(), 1, extra.size(), ef);
        std::rewind(ef);
        detect_embeddings_kind(ef);
        const bool ok_extra = resolve_svm1_stream(ef, one_img, 999, -1, lookup, keys);
        std::fclose(ef);
        check(!ok_extra && keys.empty(), "SVM1 rejects extra manifest records");
    }

    // 3. slot_match_tokens verifies image keys and cvec on live slots and checkpoints.
    {
        const auto no_bytes = [](int32_t) { return std::string_view{}; };
        // Warm slot holds: [1, 2, 3, 4] (system), [999, 999] (image A), [5, 6, 7, 8] (turn A).
        const std::vector<int32_t> held = {1, 2, 3, 4, 999, 999, 5, 6, 7, 8};
        const std::vector<ConversationImageKey> held_imgs = {{4, 0xAAAAull}};

        ConversationCheckpoint ck_sys;
        ck_sys.ids = {1, 2, 3, 4};
        ConversationCheckpoint ck_media;
        ck_media.ids = {1, 2, 3, 4, 999, 999};
        ck_media.imgs = {{4, 0xAAAAull}};
        const std::vector<ConversationCheckpoint> checks = {ck_sys, ck_media};

        // Different same-dimension image (image B): matches only pre-image checkpoint (4), not media checkpoint (6).
        const std::vector<int32_t> prompt_b = {1, 2, 3, 4, 999, 999, 20, 21};
        const std::vector<ConversationImageKey> imgs_b = {{4, 0xBBBBull}};
        check(slot_match_tokens(prompt_b, true, imgs_b, true, true, held, held_imgs, checks, true, false, no_bytes) == 4,
              "different same-dimension image rejects media_at checkpoint and stops at system checkpoint");

        // Same image (image A): matches media_at checkpoint (6).
        const std::vector<ConversationImageKey> imgs_a = {{4, 0xAAAAull}};
        check(slot_match_tokens(prompt_b, true, imgs_a, true, true, held, held_imgs, checks, true, false, no_bytes) == 6,
              "identical image matches media_at checkpoint");

        // Full continuation of slot with different image hash rejects live slot match and stops at system checkpoint (4).
        const std::vector<int32_t> cont_b = {1, 2, 3, 4, 999, 999, 5, 6, 7, 8, 9};
        check(slot_match_tokens(cont_b, true, imgs_b, true, true, held, held_imgs, checks, true, false, no_bytes) == 4,
              "different image hash rejects full live slot continuation");
        check(slot_match_tokens(cont_b, true, imgs_a, true, true, held, held_imgs, checks, true, false, no_bytes) == 10,
              "identical image hash matches full live slot continuation");

        // Text-only prompt with accidental pad tokens cannot match multimodal media_at checkpoint or live slot.
        check(slot_match_tokens(cont_b, false, {}, false, true, held, held_imgs, checks, true, false, no_bytes) == 4,
              "text-only prompt checks empty image keys against multimodal slot");

        // Control vector mismatch returns 0.
        check(slot_match_tokens(cont_b, true, imgs_a, true, false, held, held_imgs, checks, true, false, no_bytes) == 0,
              "cvec mismatch returns zero slot match");
        check(slot_match_tokens(cont_b, true, imgs_a, true, false, held, held_imgs, checks, false, false, no_bytes) == 10,
              "matching cvec=false allows slot match");
    }

    return failures;
}
