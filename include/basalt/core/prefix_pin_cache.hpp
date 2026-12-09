// include/basalt/core/prefix_pin_cache.hpp - CPU-only LRU cache of explicitly pinned prompt prefixes.
//
// Each entry holds both the positional KV cells (`kv`) and the running state (`state`, e.g. GDN/KDA recurrence,
// sliding-window rings, indexer tails, drafter state) at an exact token boundary, keyed by token ids, image keys
// and steering mode. Restores are non-destructive copies so concurrent batch slots and interleaved clients share
// one pin without evicting each other.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace basalt::core {

/// Maximum explicit `cache_prefix` boundaries accepted on a single request.
inline constexpr size_t kMaxPinsPerRequest = 16;

/// Prefix match against (`ids`, `imgs`) strictly shorter than `prompt`.
template <class Token>
inline int64_t prefix_pin_match(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                const std::vector<Token>& prompt,
                                const std::vector<ConversationImageKey>& prompt_imgs) {
    const size_t n = ids.size();
    if (n == 0 || n >= prompt.size() || !conversation_ids_equal(ids.data(), n, prompt.data())) return 0;
    size_t j = 0;
    for (const auto& image : prompt_imgs) {
        if (image.start >= (int64_t) n) continue;
        if (j == imgs.size() || !(imgs[j++] == image)) return 0;
    }
    if (j != imgs.size()) return 0;
    return (int64_t) n;
}

struct PinnedPrefix {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    /// Running state in ordinary heap memory (never allocates from PooledAlloc's page-locked checkpoint pool).
    std::vector<uint8_t> state;
    std::vector<ConversationKv> kv;
    bool cvec = true;
    uint64_t used = 0;

    size_t bytes() const {
        size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
                   state.capacity() + kv.capacity() * sizeof(ConversationKv);
        for (const auto& layer : kv) n += layer.bytes();
        return n;
    }
};
// A pin's page locks are kept by the address of its buffers, which a move of the cache's vector must carry along.
static_assert(std::is_nothrow_move_constructible_v<PinnedPrefix> && std::is_nothrow_move_assignable_v<PinnedPrefix>,
              "PinnedPrefix must move without copying its buffers");

class PrefixPinCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
    };

    explicit PrefixPinCache(size_t max_pins = 0, size_t max_bytes = (std::numeric_limits<size_t>::max)())
        : max_pins_(max_pins), max_bytes_(max_bytes) {}

    bool enabled() const { return max_pins_ > 0 && max_bytes_ > 0; }
    size_t capacity() const { return max_pins_; }
    size_t budget() const { return max_bytes_; }
    size_t size() const { return entries_.size(); }
    size_t bytes() const { return bytes_; }
    size_t evictions() const { return evictions_; }
    size_t hits() const { return hits_; }

    bool can_fit(size_t need) const { return enabled() && need <= max_bytes_; }

    /// Page-locks each pin's running state and K/V for as long as it stays cached (LockedHostRanges), up to
    /// `cap_of()` bytes at once, read at every put: a restore then copies from RAM the OS has not taken back.
    template <class CapOf>
    void set_lock(const HostRangeLock* rl, CapOf&& cap_of) { locks_.set(rl, std::forward<CapOf>(cap_of)); }
    /// `set_lock` with the OS page lock and the parked tier's ceiling (ConversationCache::enable_default_lock): the
    /// pins' own budget, less whatever `platform::ram_budget()` will not spare at that put.  Nothing unless pinning is on.
    void enable_default_lock();
    /// The bytes of pins page-locked now.
    size_t locked_bytes() const { return locks_.locked(); }

    /// Evicts least recently used pins until one more entry of `need` bytes fits within count and byte limits.
    bool make_room(size_t need) {
        if (!can_fit(need)) return false;
        while (!entries_.empty() && (entries_.size() >= max_pins_ || bytes_ > max_bytes_ - need)) evict_lru();
        return entries_.size() < max_pins_ && bytes_ <= max_bytes_ - need;
    }

    /// Longest pinned prefix strictly shorter than `prompt` with matching images and steering mode.
    /// Ties prefer the most recently used pin.
    template <class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
        Match out;
        uint64_t best_used = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const PinnedPrefix& e = entries_[i];
            if (e.cvec != cvec) continue;
            const int64_t n = prefix_pin_match(e.ids, e.imgs, prompt, images);
            if (n > out.tokens || (n > 0 && n == out.tokens && e.used > best_used)) {
                out = {i, n};
                best_used = e.used;
            }
        }
        return out;
    }

    /// True if an identical pin already exists (updating its LRU stamp).
    bool touch(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, bool cvec) {
        for (PinnedPrefix& e : entries_) {
            if (e.cvec == cvec && e.ids == ids && e.imgs == images) {
                e.used = ++clock_;
                return true;
            }
        }
        return false;
    }

    bool has(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, bool cvec) const {
        for (const PinnedPrefix& e : entries_)
            if (e.cvec == cvec && e.ids == ids && e.imgs == images) return true;
        return false;
    }

    /// Refreshes the LRU stamp of every pin that is a strict prefix of `prompt` (keeps actively reused
    /// prefixes hot even when slots hit in VRAM). Returns the number of pins refreshed.
    template <class Token>
    size_t touch_prefixes(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) {
        size_t n = 0;
        for (PinnedPrefix& e : entries_) {
            if (e.cvec == cvec && prefix_pin_match(e.ids, e.imgs, prompt, images) > 0) {
                e.used = ++clock_;
                ++n;
            }
        }
        return n;
    }

    /// Non-destructive lookup: updates LRU stamp and hit count and returns the pin, or nullptr if out of range.
    const PinnedPrefix* try_get(size_t index) {
        if (index >= entries_.size()) return nullptr;
        PinnedPrefix& e = entries_[index];
        e.used = ++clock_;
        ++hits_;
        return &e;
    }

    /// Non-destructive lookup: updates LRU stamp and hit count and returns the pin for copying into a session.
    const PinnedPrefix& get(size_t index) {
        PinnedPrefix& e = entries_.at(index);
        e.used = ++clock_;
        ++hits_;
        return e;
    }

    /// Removes the pin at `index` (e.g. after a restore failure so it cannot hide other cache tiers).
    bool erase(size_t index) {
        if (index >= entries_.size()) return false;
        lock(entries_[index], false);
        bytes_ -= entries_[index].bytes();
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        return true;
    }

    /// Inserts a pin, deduplicating identical keys and evicting least recently used pins past count or byte limits.
    /// Returns true if stored (or refreshed), false when disabled or larger than the byte budget.
    bool put(PinnedPrefix&& pin) {
        if (!enabled() || pin.ids.empty()) return false;
        for (PinnedPrefix& e : entries_) {
            if (e.cvec == pin.cvec && e.ids == pin.ids && e.imgs == pin.imgs) {
                e.used = ++clock_;
                return true;
            }
        }
        const size_t n = pin.bytes();
        if (!make_room(n)) return false;
        pin.used = ++clock_;
        bytes_ += n;
        entries_.push_back(std::move(pin));
        lock(entries_.back(), true);
        return true;
    }

    /// Evicts least recently used pins until `fits()` returns true or no pins remain.
    template <class Fits>
    size_t evict_until_fits(Fits fits) {
        size_t n = 0;
        while (!fits() && !entries_.empty()) {
            evict_lru();
            ++n;
        }
        return n;
    }

    /// Drops every pin and returns the bytes freed.
    size_t clear() {
        const size_t freed = bytes_;
        for (const PinnedPrefix& e : entries_) lock(e, false);
        entries_.clear();
        bytes_ = 0;
        return freed;
    }

private:
    /// Page-locks a pin's running state and K/V, or hands back exactly what it had locked (as lock_image does for
    /// a parked conversation).
    void lock(const PinnedPrefix& e, bool on) {
        const auto each = [&e](auto&& fn) {
            if (!e.state.empty()) fn(e.state.data(), e.state.size());
            LockedHostRanges::each_kv_range(e.kv, fn);
        };
        if (on) locks_.lock(each);
        else locks_.unlock(each);
    }

    void evict_lru() {
        if (entries_.empty()) return;
        size_t victim = 0;
        for (size_t i = 1; i < entries_.size(); ++i)
            if (entries_[i].used < entries_[victim].used) victim = i;
        lock(entries_[victim], false);
        bytes_ -= entries_[victim].bytes();
        entries_.erase(entries_.begin() + (std::ptrdiff_t) victim);
        ++evictions_;
    }

    size_t max_pins_ = 0;
    size_t max_bytes_ = (std::numeric_limits<size_t>::max)();
    size_t bytes_ = 0;
    size_t evictions_ = 0;
    size_t hits_ = 0;
    uint64_t clock_ = 0;
    std::vector<PinnedPrefix> entries_;
    LockedHostRanges locks_;   // keeps the pins out of the OS's reach while they stay cached
};

}  // namespace basalt::core
