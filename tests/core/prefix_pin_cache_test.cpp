// tests/core/prefix_pin_cache_test.cpp - CPU unit tests for PrefixPinCache (LRU, dedup, longest-match, non-destructive get).
#include "basalt/core/prefix_pin_cache.hpp"

#include <cstdio>
#include <map>
#include <type_traits>
#include <vector>

namespace {

using basalt::core::ConversationImageKey;
using basalt::core::ConversationKv;
using basalt::core::HostRangeLock;
using basalt::core::PinnedPrefix;
using basalt::core::PrefixPinCache;

static_assert(std::is_same_v<decltype(PinnedPrefix::state), std::vector<uint8_t>>,
              "PinnedPrefix::state must use ordinary heap memory, not PooledAlloc");

PinnedPrefix make_pin(std::vector<int32_t> ids, size_t kv_bytes = 1024, bool cvec = true,
                      std::vector<ConversationImageKey> imgs = {}) {
    PinnedPrefix p;
    p.ids = std::move(ids);
    p.imgs = std::move(imgs);
    p.state.assign(64, 1);
    p.cvec = cvec;
    ConversationKv layer;
    layer.k.resize(kv_bytes);
    p.kv.push_back(std::move(layer));
    return p;
}

// A page lock that grants what it is asked and remembers each range, so an unlock that does not hand back exactly
// what one range locked is caught.
std::map<const void*, size_t> g_held;
bool g_bad_unlock = false;
size_t fake_lock(const void* p, size_t bytes) { g_held[p] = bytes; return bytes; }
void fake_unlock(const void* p, size_t bytes) {
    const auto it = g_held.find(p);
    if (it == g_held.end() || it->second != bytes) g_bad_unlock = true;
    else g_held.erase(it);
}
size_t held() {
    size_t n = 0;
    for (const auto& [p, bytes] : g_held) n += bytes;
    return n;
}
const HostRangeLock kFakeLock = {fake_lock, fake_unlock};

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "prefix_pin_cache_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

}  // namespace

int run_prefix_pin_cache_test() {
    // 1. Disabled cache (capacity 0)
    {
        PrefixPinCache off(0);
        if (!check(!off.enabled() && off.capacity() == 0, "disabled state")) return 1;
        if (!check(!off.put(make_pin({1, 2, 3})), "disabled put returns false")) return 1;
        if (!check(off.size() == 0 && off.bytes() == 0, "disabled stays empty")) return 1;
    }

    // 2. Basic insert, dedup, strict prefix match, non-destructive get
    {
        PrefixPinCache cache(4);
        if (!check(cache.enabled() && cache.capacity() == 4, "enabled capacity")) return 1;
        if (!check(cache.put(make_pin({10, 20, 30})), "put pin A")) return 1;
        const size_t bytes_a = cache.bytes();
        if (!check(cache.size() == 1 && bytes_a > 0, "size and bytes after put")) return 1;

        // Duplicate key refreshes without duplicating
        if (!check(cache.put(make_pin({10, 20, 30})), "dedup put returns true")) return 1;
        if (!check(cache.size() == 1 && cache.bytes() == bytes_a, "dedup keeps size and bytes")) return 1;

        // Strict prefix: prompt must be longer than pin
        const std::vector<int32_t> exact = {10, 20, 30};
        if (!check(cache.best(exact, {}, true).tokens == 0, "exact length does not match")) return 1;

        const std::vector<int32_t> ext = {10, 20, 30, 40};
        const auto m1 = cache.best(ext, {}, true);
        if (!check(m1.tokens == 3, "strict prefix matches 3 tokens")) return 1;
        if (!check(cache.best(ext, {}, false).tokens == 0, "cvec mismatch rejected")) return 1;

        // Non-destructive get: can be restored repeatedly by concurrent slots
        const PinnedPrefix& got1 = cache.get(m1.index);
        const PinnedPrefix& got2 = cache.get(m1.index);
        if (!check(got1.ids == exact && got2.ids == exact, "non-destructive get")) return 1;
        if (!check(cache.size() == 1 && cache.hits() == 2, "hits counted, entry kept")) return 1;
    }

    // 3. Longest prefix wins (shared system prefix + deeper per-agent pin)
    {
        PrefixPinCache cache(8);
        cache.put(make_pin({1, 2, 3}));              // system S
        cache.put(make_pin({1, 2, 3, 4, 5}));        // system S + agent identity
        const std::vector<int32_t> p_other = {1, 2, 3, 9, 9};
        const std::vector<int32_t> p_agent = {1, 2, 3, 4, 5, 6};
        if (!check(cache.best(p_other, {}, true).tokens == 3, "other agent matches system pin")) return 1;
        if (!check(cache.best(p_agent, {}, true).tokens == 5, "same agent matches deeper pin")) return 1;
    }

    // 4. LRU eviction: touching/hitting a pin protects it while unrelated pins rotate
    {
        PrefixPinCache cache(3);
        cache.put(make_pin({1, 1}));   // S
        cache.put(make_pin({2, 2}));   // U1
        cache.put(make_pin({3, 3}));   // U2

        // Touch S via touch_prefixes (simulates in-VRAM hit keeping S hot)
        const std::vector<int32_t> s_prompt = {1, 1, 99};
        if (!check(cache.touch_prefixes(s_prompt, {}, true) == 1, "touch_prefixes refreshes S")) return 1;

        // Insert U3 -> U1 (least recently used) should be evicted, NOT S
        cache.put(make_pin({4, 4}));
        if (!check(cache.size() == 3 && cache.evictions() == 1, "evicted 1 entry")) return 1;
        if (!check(cache.has({1, 1}, {}, true), "S survived LRU eviction")) return 1;
        if (!check(!cache.has({2, 2}, {}, true), "U1 evicted as LRU")) return 1;
        if (!check(cache.has({3, 3}, {}, true) && cache.has({4, 4}, {}, true), "U2 and U3 kept")) return 1;
    }

    // 5. Image key matching (both image-bearing pins and text-only pins before later images)
    {
        PrefixPinCache cache(4);
        const std::vector<ConversationImageKey> img_a{{1, 0xABCD}};
        const std::vector<ConversationImageKey> img_b{{1, 0xDEAD}};
        cache.put(make_pin({1, 2, 3}, 512, true, img_a));
        const std::vector<int32_t> prompt = {1, 2, 3, 4};
        if (!check(cache.best(prompt, img_a, true).tokens == 3, "matching image pin hits")) return 1;
        if (!check(cache.best(prompt, img_b, true).tokens == 0, "mismatched image hash misses")) return 1;
        if (!check(cache.best(prompt, {}, true).tokens == 0, "missing image misses")) return 1;

        // Text-only system pin (empty imgs) matches a multimodal prompt whose images start at or after the pin
        PrefixPinCache sys_cache(4);
        sys_cache.put(make_pin({10, 20, 30}, 512, true, {}));
        const std::vector<int32_t> mm_prompt = {10, 20, 30, 99, 99, 40};
        const std::vector<ConversationImageKey> img_after{{3, 0x1111}};
        const std::vector<ConversationImageKey> img_inside{{2, 0x2222}};
        if (!check(sys_cache.best(mm_prompt, img_after, true).tokens == 3,
                   "text-only pin matches multimodal prompt with image after pin")) return 1;
        if (!check(sys_cache.best(mm_prompt, img_inside, true).tokens == 0,
                   "text-only pin rejects prompt with image inside pin")) return 1;
    }

    // 6. evict_until_fits and clear
    {
        PrefixPinCache cache(4);
        cache.put(make_pin({1, 1}, 2048));
        cache.put(make_pin({2, 2}, 2048));
        cache.put(make_pin({3, 3}, 2048));
        const size_t total = cache.bytes();
        const size_t shed = cache.evict_until_fits([&] { return cache.size() <= 1; });
        if (!check(shed == 2 && cache.size() == 1 && cache.bytes() < total, "evict_until_fits")) return 1;
        if (!check(cache.has({3, 3}, {}, true), "newest pin remains after shed")) return 1;
        const size_t freed = cache.clear();
        if (!check(freed > 0 && cache.size() == 0 && cache.bytes() == 0, "clear frees all")) return 1;
        if (!check(cache.try_get(0) == nullptr, "try_get returns nullptr after clear")) return 1;
    }

    // 7. erase() removes a failing pin and updates byte accounting
    {
        PrefixPinCache cache(4);
        cache.put(make_pin({1, 2}, 1024));
        cache.put(make_pin({1, 2, 3, 4}, 2048));
        const size_t b_before = cache.bytes();
        const auto m = cache.best(std::vector<int32_t>{1, 2, 3, 4, 5}, {}, true);
        if (!check(m.tokens == 4, "longest pin matched before erase")) return 1;
        if (!check(cache.erase(m.index), "erase returns true")) return 1;
        if (!check(!cache.erase(99), "out-of-range erase returns false")) return 1;
        if (!check(cache.size() == 1 && cache.bytes() < b_before, "erase shrinks size and bytes")) return 1;
        const auto m2 = cache.best(std::vector<int32_t>{1, 2, 3, 4, 5}, {}, true);
        if (!check(m2.tokens == 2, "shorter pin matches after erasing longer failing pin")) return 1;
    }

    // 8. Byte budget: evicts LRU pins by bytes and refuses pins exceeding the total budget
    {
        PrefixPinCache off_by_bytes(8, 0);
        if (!check(!off_by_bytes.enabled(), "zero byte budget disables cache")) return 1;

        const size_t one_pin = make_pin({1, 1}, 4096).bytes();
        PrefixPinCache budgeted(16, one_pin * 2 + 512);
        if (!check(budgeted.enabled() && budgeted.budget() == one_pin * 2 + 512, "budgeted enabled")) return 1;
        if (!check(budgeted.put(make_pin({1, 1}, 4096)), "put 1 within budget")) return 1;
        if (!check(budgeted.put(make_pin({2, 2}, 4096)), "put 2 within budget")) return 1;
        // Touch pin 1 so pin 2 becomes LRU
        (void) budgeted.touch({1, 1}, {}, true);
        // Pin 3 forces byte-budget eviction of LRU pin 2 even though count (2) < capacity (16)
        if (!check(budgeted.put(make_pin({3, 3}, 4096)), "put 3 evicts LRU to fit byte budget")) return 1;
        if (!check(budgeted.size() == 2 && budgeted.bytes() <= budgeted.budget(), "byte budget respected")) return 1;
        if (!check(budgeted.has({1, 1}, {}, true) && !budgeted.has({2, 2}, {}, true) && budgeted.has({3, 3}, {}, true),
                   "LRU victim evicted on byte budget")) return 1;
        // Oversized single pin is refused without evicting existing pins
        if (!check(!budgeted.put(make_pin({9, 9}, one_pin * 4)), "oversized pin refused")) return 1;
        if (!check(budgeted.size() == 2 && budgeted.has({1, 1}, {}, true) && budgeted.has({3, 3}, {}, true),
                   "existing pins preserved when oversized pin refused")) return 1;
    }

    // 9. Page lock: each pin's running state and K/V lock on put and come back exactly on eviction, erase and clear,
    //    through the moves of a growing cache
    {
        g_held.clear();
        g_bad_unlock = false;
        const size_t per_pin = 64 + 4096;   // make_pin's running state and its one K/V buffer
        PrefixPinCache cache(8);
        if (!check(cache.locked_bytes() == 0, "nothing locked without a lock")) return 1;
        cache.set_lock(&kFakeLock, [] { return size_t(1) << 30; });
        for (int32_t i = 1; i <= 8; ++i) cache.put(make_pin({i, i}, 4096));
        if (!check(cache.locked_bytes() == 8 * per_pin && held() == 8 * per_pin, "every pin is locked")) return 1;
        cache.put(make_pin({9, 9}, 4096));   // the least recently used pin leaves
        if (!check(cache.locked_bytes() == 8 * per_pin && held() == 8 * per_pin && !g_bad_unlock,
                   "an evicted pin hands back its lock")) return 1;
        if (!check(cache.erase(0) && cache.locked_bytes() == 7 * per_pin && held() == 7 * per_pin && !g_bad_unlock,
                   "an erased pin hands back its lock")) return 1;
        cache.clear();
        if (!check(cache.locked_bytes() == 0 && g_held.empty() && !g_bad_unlock,
                   "clear hands back every lock at the address it was taken")) return 1;
    }

    // 10. Page lock ceiling: what it leaves no room for stays ordinary memory and asks for no unlock
    {
        g_held.clear();
        g_bad_unlock = false;
        const size_t per_pin = 64 + 4096;
        size_t cap = per_pin + 100;
        PrefixPinCache cache(4);
        cache.set_lock(&kFakeLock, [&cap] { return cap; });
        cache.put(make_pin({1, 1}, 4096));
        cache.put(make_pin({2, 2}, 4096));
        if (!check(cache.locked_bytes() == cap && held() == cap, "the ceiling bounds the locked bytes")) return 1;
        cap = 0;
        cache.put(make_pin({3, 3}, 4096));
        if (!check(cache.locked_bytes() == per_pin + 100, "a ceiling of nothing locks nothing more")) return 1;
        cache.clear();
        if (!check(cache.locked_bytes() == 0 && g_held.empty() && !g_bad_unlock,
                   "a partly locked and an unlocked pin hand back only what they locked")) return 1;
    }

    std::printf("prefix_pin_cache_test: OK\n");
    return 0;
}
