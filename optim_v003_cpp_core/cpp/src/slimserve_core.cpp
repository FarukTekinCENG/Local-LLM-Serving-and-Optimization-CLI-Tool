#include "slimserve_core.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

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
  state.token_importance.assign(prompt_len, 1.0);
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
  state.last_compaction_active_indices.clear();
  state.active_position_ids.push_back(state.absolute_position_cursor);
  state.token_importance.push_back(1.0);
  state.protected_mask.push_back(0);
  state.dead_mask.push_back(0);
  ++state.seq_len;
  ++state.decode_steps;
  ++state.absolute_position_cursor;
}

void update_token_importance(SessionState& state, const std::vector<double>& scores, double beta) {
  if (state.token_importance.size() != state.seq_len) {
    state.token_importance.assign(state.seq_len, 1.0);
  }
  const std::size_t count = std::min(state.seq_len, scores.size());
  const double clamped_beta = std::clamp(beta, 0.0, 1.0);
  for (std::size_t i = 0; i < count; ++i) {
    state.token_importance[i] =
        clamped_beta * state.token_importance[i] + (1.0 - clamped_beta) * scores[i];
  }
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
    const double score_a = a < state.token_importance.size() ? state.token_importance[a] : 1.0;
    const double score_b = b < state.token_importance.size() ? state.token_importance[b] : 1.0;
    if (score_a != score_b) {
      return score_a < score_b;
    }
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
  std::vector<double> new_importance;
  std::vector<std::uint8_t> new_protected;
  std::vector<std::size_t> active_indices;
  new_positions.reserve(old_len);
  new_importance.reserve(old_len);
  new_protected.reserve(old_len);
  active_indices.reserve(old_len);

  for (std::size_t i = 0; i < old_len; ++i) {
    if (!state.dead_mask[i]) {
      active_indices.push_back(i);
      new_positions.push_back(state.active_position_ids[i]);
      new_importance.push_back(i < state.token_importance.size() ? state.token_importance[i] : 1.0);
      new_protected.push_back(state.protected_mask[i]);
    }
  }

  state.active_position_ids = std::move(new_positions);
  state.token_importance = std::move(new_importance);
  state.protected_mask = std::move(new_protected);
  state.last_compaction_active_indices = std::move(active_indices);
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

CapacityEstimate estimate_capacity(const EngineConfig& cfg, const SessionState& template_state, double vram_budget_mib) {
  CapacityEstimate estimate;
  estimate.per_session_kv_megabytes = estimate_session_kv_megabytes(cfg, template_state);
  if (estimate.per_session_kv_megabytes <= 0.0) {
    return estimate;
  }
  estimate.max_resident_sessions =
      static_cast<std::size_t>(std::floor(vram_budget_mib / estimate.per_session_kv_megabytes));
  estimate.aggregate_kv_megabytes =
      static_cast<double>(estimate.max_resident_sessions) * estimate.per_session_kv_megabytes;
  return estimate;
}

SessionSummary summarize_session(const EngineConfig& cfg, const SessionState& state) {
  SessionSummary summary;
  summary.session_id = state.id;
  summary.seq_len = state.seq_len;
  summary.dead_tokens = count_mask(state.dead_mask);
  summary.active_tokens = state.seq_len - summary.dead_tokens;
  summary.dead_ratio = dead_ratio(state);
  summary.kv_megabytes = estimate_session_kv_megabytes(cfg, state);
  if (!state.compactions.empty() && state.compactions.back().active_kv_ratio > 0.0) {
    summary.estimated_capacity_gain = 1.0 / state.compactions.back().active_kv_ratio;
  }
  return summary;
}

EngineSummary summarize_engine(const EngineConfig& cfg, const std::vector<SessionState>& sessions) {
  EngineSummary summary;
  summary.sessions = sessions.size();
  if (sessions.empty()) {
    return summary;
  }

  double total_active_ratio = 0.0;
  for (const SessionState& session : sessions) {
    summary.completed_steps += session.decode_steps;
    summary.total_compactions += session.compactions.size();
    summary.aggregate_kv_megabytes += estimate_session_kv_megabytes(cfg, session);
    const double ratio = session.seq_len == 0
                             ? 1.0
                             : static_cast<double>(session.seq_len - count_mask(session.dead_mask)) /
                                   static_cast<double>(session.seq_len);
    total_active_ratio += ratio;
  }
  summary.average_active_ratio = total_active_ratio / static_cast<double>(sessions.size());
  return summary;
}

std::vector<SchedulerTick> simulate_round_robin(
    const EngineConfig& cfg,
    std::size_t sessions,
    std::size_t prompt_len,
    std::size_t decode_steps) {
  std::vector<SessionState> states;
  states.reserve(sessions);
  for (std::size_t i = 0; i < sessions; ++i) {
    states.push_back(initialize_session(cfg, i, prompt_len));
  }

  std::vector<SchedulerTick> schedule;
  schedule.reserve(sessions * decode_steps);
  for (std::size_t step = 0; step < decode_steps; ++step) {
    for (SessionState& state : states) {
      append_token(state);
      maybe_compact(cfg, state);
      schedule.push_back({state.id, state.decode_steps});
    }
  }
  return schedule;
}

std::string render_json_report(
    const EngineConfig& cfg,
    const std::vector<SessionState>& sessions,
    const EngineSummary& engine_summary,
    const CapacityEstimate& capacity) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(6);
  out << "{\n";
  out << "  \"engine_summary\": {\n";
  out << "    \"sessions\": " << engine_summary.sessions << ",\n";
  out << "    \"completed_steps\": " << engine_summary.completed_steps << ",\n";
  out << "    \"total_compactions\": " << engine_summary.total_compactions << ",\n";
  out << "    \"aggregate_kv_megabytes\": " << engine_summary.aggregate_kv_megabytes << ",\n";
  out << "    \"average_active_ratio\": " << engine_summary.average_active_ratio << "\n";
  out << "  },\n";
  out << "  \"capacity_estimate\": {\n";
  out << "    \"max_resident_sessions\": " << capacity.max_resident_sessions << ",\n";
  out << "    \"per_session_kv_megabytes\": " << capacity.per_session_kv_megabytes << ",\n";
  out << "    \"aggregate_kv_megabytes\": " << capacity.aggregate_kv_megabytes << "\n";
  out << "  },\n";
  out << "  \"sessions\": [\n";
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    const SessionSummary summary = summarize_session(cfg, sessions[i]);
    out << "    {\n";
    out << "      \"session_id\": " << summary.session_id << ",\n";
    out << "      \"seq_len\": " << summary.seq_len << ",\n";
    out << "      \"active_tokens\": " << summary.active_tokens << ",\n";
    out << "      \"dead_tokens\": " << summary.dead_tokens << ",\n";
    out << "      \"dead_ratio\": " << summary.dead_ratio << ",\n";
    out << "      \"kv_megabytes\": " << summary.kv_megabytes << ",\n";
    out << "      \"estimated_capacity_gain\": " << summary.estimated_capacity_gain << ",\n";
    out << "      \"compactions\": " << sessions[i].compactions.size() << "\n";
    out << "    }";
    if (i + 1 != sessions.size()) {
      out << ",";
    }
    out << "\n";
  }
  out << "  ]\n";
  out << "}\n";
  return out.str();
}

}  // namespace slimserve
