#include "kv_policy.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace slimserve {

PolicyResult select_dead_candidates(
    const PolicyConfig& cfg,
    const std::vector<std::uint8_t>& protected_mask,
    const std::vector<std::uint8_t>& dead_mask,
    const std::vector<std::int64_t>& positions,
    std::int64_t absolute_position_cursor) {
  const std::size_t n = positions.size();
  if (protected_mask.size() != n || dead_mask.size() != n) {
    throw std::invalid_argument("mask and position vectors must have equal length");
  }

  PolicyResult result;
  if (n < cfg.min_context_len) {
    return result;
  }

  for (std::uint8_t v : dead_mask) {
    if (v) {
      ++result.existing_dead;
    }
  }

  result.max_total_dead = static_cast<std::size_t>(std::floor(n * cfg.max_total_dead));
  if (result.existing_dead >= result.max_total_dead) {
    return result;
  }

  const std::size_t remaining_budget = result.max_total_dead - result.existing_dead;
  const std::size_t round_budget =
      std::max<std::size_t>(1, static_cast<std::size_t>(std::floor(n * cfg.max_dead_per_round)));
  const std::size_t budget = std::min(remaining_budget, round_budget);
  const std::int64_t recent_floor = absolute_position_cursor - static_cast<std::int64_t>(cfg.recent_window);

  std::vector<std::size_t> eligible;
  eligible.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto pos = positions[i];
    const bool anchor = cfg.anchor_stride > 0 && (pos % static_cast<std::int64_t>(cfg.anchor_stride)) == 0;
    const bool protected_position =
        protected_mask[i] || dead_mask[i] || pos < static_cast<std::int64_t>(cfg.prefix_protect) ||
        pos >= recent_floor || anchor;
    if (!protected_position) {
      eligible.push_back(i);
    }
  }

  result.eligible = eligible.size();
  if (eligible.empty()) {
    return result;
  }

  std::stable_sort(eligible.begin(), eligible.end(), [&](std::size_t a, std::size_t b) {
    return positions[a] < positions[b];
  });
  const std::size_t take = std::min(budget, eligible.size());
  result.candidates.assign(eligible.begin(), eligible.begin() + static_cast<std::ptrdiff_t>(take));
  return result;
}

}  // namespace slimserve
