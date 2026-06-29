#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace slimserve {

struct PolicyConfig {
  std::size_t min_context_len = 4096;
  std::size_t prefix_protect = 256;
  std::size_t recent_window = 512;
  std::size_t anchor_stride = 128;
  double max_dead_per_round = 0.05;
  double max_total_dead = 0.35;
};

struct PolicyResult {
  std::vector<std::size_t> candidates;
  std::size_t eligible = 0;
  std::size_t existing_dead = 0;
  std::size_t max_total_dead = 0;
};

PolicyResult select_dead_candidates(
    const PolicyConfig& cfg,
    const std::vector<std::uint8_t>& protected_mask,
    const std::vector<std::uint8_t>& dead_mask,
    const std::vector<std::int64_t>& positions,
    std::int64_t absolute_position_cursor);

}  // namespace slimserve
