#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace millie_vk {
struct RBALayer {
    Buffer early{}, bank{};
    std::vector<uint32_t> slots;
    static constexpr uint32_t no_slot = UINT32_MAX;

    void reset(uint32_t capacity) {
        history.clear();
        order.clear();
        slots.clear();
        physical.clear();
        marks.clear();
        free.resize(capacity);
        std::iota(free.rbegin(), free.rend(), 0u);
    }

    std::vector<uint32_t> select(const float* forecast, const float* current, uint32_t position,
                                 uint32_t capacity, float bias) {
        restore_before(position);
        const uint32_t historical = position / 4;
        std::vector<float> scores(forecast, forecast + historical);
        if (bias && !order.empty()) {
            double mean = std::accumulate(scores.begin(), scores.end(), 0.0) / historical;
            double variance = 0;
            for (float score : scores) {
                double difference = score - mean;
                variance += difference * difference;
            }
            const float bonus = bias * float(std::sqrt(variance / historical));
            for (uint32_t block : order) scores[block] += bonus;
        }
        std::vector<uint32_t> historical_ids(historical);
        std::iota(historical_ids.begin(), historical_ids.end(), 0u);
        auto admitted = top_blocks(std::move(historical_ids), scores.data());
        admit(admitted, capacity, historical);
        auto candidates = order;
        if ((position + 1) / 4 > historical) candidates.push_back(historical);
        return top_blocks(std::move(candidates), current);
    }

    // Return cold block/slot pairs for the GPU transfer plan.
    std::vector<uint32_t> placements() {
        if (slots.size() < marks.size()) slots.resize(marks.size(), no_slot);
        for (auto block : order) marks[block] = 1;
        for (auto block : physical) {
            if (block >= marks.size() || !marks[block]) evict(block);
        }
        std::vector<uint32_t> pairs;
        for (auto block : order) {
            marks[block] = 0;
            if (slots[block] != no_slot) continue;
            if (free.empty()) throw std::logic_error("Attention residency bank exhausted");
            slots[block] = free.back();
            free.pop_back();
            pairs.push_back(block);
            pairs.push_back(slots[block]);
        }
        physical = order;
        return pairs;
    }

private:
    struct History { uint32_t position; std::vector<uint32_t> order; };
    std::deque<History> history;
    std::vector<uint32_t> order, physical, next_order, free;
    std::vector<uint8_t> marks;

    void evict(uint32_t block) {
        if (slots[block] != no_slot) {
            free.push_back(slots[block]);
            slots[block] = no_slot;
        }
    }

    void restore_before(uint32_t position) {
        if (!history.empty() && position <= history.back().position) {
            auto it = std::find_if(history.begin(), history.end(),
                                   [position](const History& h) { return h.position == position; });
            if (it == history.end()) throw std::logic_error("Attention rollback exceeds draft history");
            order = it->order;
            history.erase(it, history.end());
            // Verification can overwrite these host blocks with another continuation.
            for (auto block : physical) if (block >= position / 4) evict(block);
        }
        history.push_back({position, order});
        if (history.size() > 8) history.pop_front();
    }

    static std::vector<uint32_t> top_blocks(std::vector<uint32_t> ids, const float* scores) {
        constexpr size_t count = 512;
        if (ids.size() < count) throw std::logic_error("Too few sparse attention candidates");
        auto better = [scores](uint32_t a, uint32_t b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        };
        if (ids.size() > count) {
            std::nth_element(ids.begin(), ids.begin() + count, ids.end(), better);
            ids.resize(count);
        }
        std::sort(ids.begin(), ids.end());
        return ids;
    }

    void admit(const std::vector<uint32_t>& selected, uint32_t capacity, uint32_t extent) {
        // Preserve the eviction order for untouched, reselected, and newly admitted blocks.
        marks.resize(extent);
        for (auto block : order) marks[block] = 1;
        for (auto block : selected) marks[block] |= 2;
        next_order.clear();
        for (auto block : order) if (marks[block] == 1) next_order.push_back(block);
        for (auto block : selected) if (marks[block] == 3) next_order.push_back(block);
        for (auto block : selected) if (marks[block] == 2) next_order.push_back(block);
        for (auto block : order) marks[block] = 0;
        for (auto block : selected) marks[block] = 0;
        if (next_order.size() > capacity) next_order.erase(next_order.begin(), next_order.end() - capacity);
        order.swap(next_order);
    }
};
}
