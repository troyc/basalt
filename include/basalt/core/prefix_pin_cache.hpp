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
#include <vector>

namespace basalt::core {

struct PinnedPrefix {
    ConversationCheckpoint state;
    std::vector<ConversationKv> kv;
    bool cvec = true;
    uint64_t used = 0;

    size_t bytes() const {
        size_t n = state.bytes() + kv.capacity() * sizeof(ConversationKv);
        for (const auto& layer : kv) n += layer.bytes();
        return n;
    }
};

class PrefixPinCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
    };

    explicit PrefixPinCache(size_t max_pins = 0) : max_pins_(max_pins) {}

    bool enabled() const { return max_pins_ > 0; }
    size_t capacity() const { return max_pins_; }
    size_t size() const { return entries_.size(); }
    size_t bytes() const { return bytes_; }
    size_t evictions() const { return evictions_; }
    size_t hits() const { return hits_; }

    /// Longest pinned prefix strictly shorter than `prompt` with matching images and steering mode.
    /// Ties prefer the most recently used pin.
    template <class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
        Match out;
        uint64_t best_used = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const PinnedPrefix& e = entries_[i];
            if (e.cvec != cvec) continue;
            const int64_t n = conversation_prefix(e.state, prompt, images);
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
            if (e.cvec == cvec && e.state.ids == ids && e.state.imgs == images) {
                e.used = ++clock_;
                return true;
            }
        }
        return false;
    }

    bool has(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, bool cvec) const {
        for (const PinnedPrefix& e : entries_)
            if (e.cvec == cvec && e.state.ids == ids && e.state.imgs == images) return true;
        return false;
    }

    /// Refreshes the LRU stamp of every pin that is a strict prefix of `prompt` (keeps actively reused
    /// prefixes hot even when slots hit in VRAM). Returns the number of pins refreshed.
    template <class Token>
    size_t touch_prefixes(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) {
        size_t n = 0;
        for (PinnedPrefix& e : entries_) {
            if (e.cvec == cvec && conversation_prefix(e.state, prompt, images) > 0) {
                e.used = ++clock_;
                ++n;
            }
        }
        return n;
    }

    /// Non-destructive lookup: updates LRU stamp and hit count and returns the pin for copying into a session.
    const PinnedPrefix& get(size_t index) {
        PinnedPrefix& e = entries_.at(index);
        e.used = ++clock_;
        ++hits_;
        return e;
    }

    /// Inserts a pin, deduplicating identical keys and evicting the least recently used pin past `max_pins_`.
    /// Returns true if stored (or refreshed), false when the cache is disabled.
    bool put(PinnedPrefix&& pin) {
        if (!enabled() || pin.state.ids.empty()) return false;
        for (PinnedPrefix& e : entries_) {
            if (e.cvec == pin.cvec && e.state.ids == pin.state.ids && e.state.imgs == pin.state.imgs) {
                e.used = ++clock_;
                return true;
            }
        }
        while (entries_.size() >= max_pins_) evict_lru();
        pin.used = ++clock_;
        bytes_ += pin.bytes();
        entries_.push_back(std::move(pin));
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
        entries_.clear();
        bytes_ = 0;
        return freed;
    }

private:
    void evict_lru() {
        if (entries_.empty()) return;
        size_t victim = 0;
        for (size_t i = 1; i < entries_.size(); ++i)
            if (entries_[i].used < entries_[victim].used) victim = i;
        bytes_ -= entries_[victim].bytes();
        entries_.erase(entries_.begin() + (std::ptrdiff_t) victim);
        ++evictions_;
    }

    size_t max_pins_ = 0;
    size_t bytes_ = 0;
    size_t evictions_ = 0;
    size_t hits_ = 0;
    uint64_t clock_ = 0;
    std::vector<PinnedPrefix> entries_;
};

}  // namespace basalt::core
