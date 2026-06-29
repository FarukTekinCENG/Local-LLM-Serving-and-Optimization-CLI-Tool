#include "slimserve_core.hpp"

#include <algorithm>
#include <cmath>

namespace slimserve {

namespace {

std::size_t count_mask(const std::vector<std::uint8_t>& mask) {
  return static_cast<std::size_t>(std::count(mask.begin(), mask.end(), std::uint8_t{1}));
}

double dead_ratio(const SessionState& state) {
  if (state.seq_len == 0) {
    return 0.0;
  }
  return static_cast<double>(count_mask(state.dead_mask)) / static_cast<double>(state.seq_len);
}

}  // namespace

SessionState initialize_session(const EngineConfig& cfg, std::size_t session_id, std::size_t prompt_len) {
  SessionState state;
  state.id = session_id;
  state.prompt_len = prompt_len;
  state.seq_len = prompt_len;
  state.absolute_position_cursor = static_cast<std::int64_t>(prompt_len);
  state.active_position_ids.reserve(prompt_len);
  state.protected_mask.assign(prompt_len, 0);
  state.dead_mask.assign(prompt_len, 0);
  for (std::size_t i = 0; i < prompt_len; ++i) {
    state.active_position_ids.push_back(static_cast<std::int64_t>(i));
    if (i < cfg.prefix_protect) {
      state.protected_mask[i] = 1;
    }
    if (cfg.anchor_stride > 0 && i % cfg.anchor_stride == 0) {
      state.protected_mask[i] = 1;
    }
  }
  return state;
}

void append_token(SessionState& state) {
  state.active_position_ids.push_back(state.absolute_position_cursor);
  state.protected_mask.push_back(0);
  state.dead_mask.push_back(0);
  ++state.seq_len;
  ++state.decode_steps;
  ++state.absolute_position_cursor;
}

std::vector<std::size_t> select_dead_candidates(const EngineConfig& cfg, const SessionState& state) {
  if (state.seq_len < cfg.min_context_len) {
    return {};
  }

  const std::size_t existing_dead = count_mask(state.dead_mask);
  const std::size_t max_total_dead = static_cast<std::size_t>(std::floor(state.seq_len * cfg.max_total_dead));
  if (existing_dead >= max_total_dead) {
    return {};
  }

  const std::size_t round_budget =
      std::max<std::size_t>(1, static_cast<std::size_t>(std::floor(state.seq_len * cfg.max_dead_per_round)));
  const std::size_t budget = std::min(round_budget, max_total_dead - existing_dead);
  const std::int64_t recent_floor =
      state.absolute_position_cursor - static_cast<std::int64_t>(cfg.recent_window);

  std::vector<std::size_t> eligible;
  eligible.reserve(state.seq_len);
  for (std::size_t i = 0; i < state.seq_len; ++i) {
    const std::int64_t pos = state.active_position_ids[i];
    const bool anchor = cfg.anchor_stride > 0 && (pos % static_cast<std::int64_t>(cfg.anchor_stride)) == 0;
    const bool is_protected = state.protected_mask[i] || state.dead_mask[i] ||
                              pos < static_cast<std::int64_t>(cfg.prefix_protect) || pos >= recent_floor || anchor;
    if (!is_protected) {
      eligible.push_back(i);
    }
  }

  std::stable_sort(eligible.begin(), eligible.end(), [&](std::size_t a, std::size_t b) {
    return state.active_position_ids[a] < state.active_position_ids[b];
  });
  if (eligible.size() > budget) {
    eligible.resize(budget);
  }
  return eligible;
}

bool should_compact(const EngineConfig& cfg, const SessionState& state) {
  return state.seq_len >= cfg.min_context_len && dead_ratio(state) >= cfg.compaction_threshold;
}

CompactionEvent apply_compaction(SessionState& state) {
  const std::size_t old_len = state.seq_len;
  std::vector<std::int64_t> new_positions;
  std::vector<std::uint8_t> new_protected;
  new_positions.reserve(old_len);
  new_protected.reserve(old_len);
  for (std::size_t i = 0; i < old_len; ++i) {
    if (!state.dead_mask[i]) {
      new_positions.push_back(state.active_position_ids[i]);
      new_protected.push_back(state.protected_mask[i]);
    }
  }
  state.active_position_ids = std::move(new_positions);
  state.protected_mask = std::move(new_protected);
  state.dead_mask.assign(state.active_position_ids.size(), 0);
  state.seq_len = state.active_position_ids.size();

  CompactionEvent event;
  event.old_len = old_len;
  event.new_len = state.seq_len;
  event.dropped = old_len - state.seq_len;
  event.active_kv_ratio = old_len == 0 ? 1.0 : static_cast<double>(state.seq_len) / static_cast<double>(old_len);
  event.decode_step = state.decode_steps;
  state.compactions.push_back(event);
  return event;
}

CompactionEvent maybe_compact(const EngineConfig& cfg, SessionState& state) {
  if (state.decode_steps == 0 || state.decode_steps % cfg.compaction_interval != 0) {
    return {};
  }
  for (std::size_t idx : select_dead_candidates(cfg, state)) {
    state.dead_mask[idx] = 1;
  }
  if (!should_compact(cfg, state)) {
    return {};
  }
  return apply_compaction(state);
}

double estimate_session_kv_megabytes(const EngineConfig& cfg, const SessionState& state) {
  const double kv_scalars_per_token =
      static_cast<double>(cfg.num_layers) * static_cast<double>(cfg.num_kv_heads) *
      static_cast<double>(cfg.head_dim) * 2.0;
  const double bytes = static_cast<double>(state.seq_len) * kv_scalars_per_token * cfg.kv_bytes_per_scalar;
  return bytes / (1024.0 * 1024.0);
}

}  // namespace slimserve
