#include "slimserve_c_api.h"
#include "slimserve_core.hpp"

#include <memory>
#include <algorithm>
#include <vector>

struct slimserve_session_handle {
  slimserve::EngineConfig config;
  slimserve::SessionState state;
};

namespace {

slimserve::EngineConfig convert_config(const slimserve_engine_config_t& cfg) {
  slimserve::EngineConfig out;
  out.min_context_len = cfg.min_context_len;
  out.prefix_protect = cfg.prefix_protect;
  out.recent_window = cfg.recent_window;
  out.anchor_stride = cfg.anchor_stride;
  out.compaction_interval = cfg.compaction_interval;
  out.compaction_threshold = cfg.compaction_threshold;
  out.max_dead_per_round = cfg.max_dead_per_round;
  out.max_total_dead = cfg.max_total_dead;
  out.num_layers = cfg.num_layers;
  out.num_kv_heads = cfg.num_kv_heads;
  out.head_dim = cfg.head_dim;
  out.kv_bytes_per_scalar = cfg.kv_bytes_per_scalar;
  return out;
}

slimserve_engine_config_t convert_config(const slimserve::EngineConfig& cfg) {
  slimserve_engine_config_t out{};
  out.min_context_len = cfg.min_context_len;
  out.prefix_protect = cfg.prefix_protect;
  out.recent_window = cfg.recent_window;
  out.anchor_stride = cfg.anchor_stride;
  out.compaction_interval = cfg.compaction_interval;
  out.compaction_threshold = cfg.compaction_threshold;
  out.max_dead_per_round = cfg.max_dead_per_round;
  out.max_total_dead = cfg.max_total_dead;
  out.num_layers = cfg.num_layers;
  out.num_kv_heads = cfg.num_kv_heads;
  out.head_dim = cfg.head_dim;
  out.kv_bytes_per_scalar = cfg.kv_bytes_per_scalar;
  return out;
}

slimserve_compaction_event_t convert_event(const slimserve::CompactionEvent& event) {
  slimserve_compaction_event_t out{};
  out.old_len = event.old_len;
  out.new_len = event.new_len;
  out.dropped = event.dropped;
  out.active_kv_ratio = event.active_kv_ratio;
  out.decode_step = event.decode_step;
  return out;
}

}  // namespace

extern "C" {

slimserve_engine_config_t slimserve_default_config(void) {
  return convert_config(slimserve::EngineConfig{});
}

slimserve_session_handle_t* slimserve_session_create(
    const slimserve_engine_config_t* config,
    size_t session_id,
    size_t prompt_len) {
  if (config == nullptr) {
    return nullptr;
  }
  auto* handle = new slimserve_session_handle;
  handle->config = convert_config(*config);
  handle->state = slimserve::initialize_session(handle->config, session_id, prompt_len);
  return handle;
}

void slimserve_session_destroy(slimserve_session_handle_t* handle) {
  delete handle;
}

void slimserve_session_append_token(slimserve_session_handle_t* handle) {
  if (handle == nullptr) {
    return;
  }
  slimserve::append_token(handle->state);
}

void slimserve_session_update_token_importance(
    slimserve_session_handle_t* handle,
    const double* scores,
    size_t count,
    double beta) {
  if (handle == nullptr || scores == nullptr || count == 0) {
    return;
  }
  std::vector<double> values(scores, scores + count);
  slimserve::update_token_importance(handle->state, values, beta);
}

slimserve_compaction_event_t slimserve_session_maybe_compact(slimserve_session_handle_t* handle) {
  if (handle == nullptr) {
    return {};
  }
  return convert_event(slimserve::maybe_compact(handle->config, handle->state));
}

size_t slimserve_session_collect_active_indices(
    const slimserve_session_handle_t* handle,
    size_t* out_indices,
    size_t capacity) {
  if (handle == nullptr || out_indices == nullptr) {
    return 0;
  }
  if (!handle->state.last_compaction_active_indices.empty()) {
    const size_t count = std::min(capacity, handle->state.last_compaction_active_indices.size());
    for (size_t i = 0; i < count; ++i) {
      out_indices[i] = handle->state.last_compaction_active_indices[i];
    }
    return count;
  }
  size_t written = 0;
  for (size_t i = 0; i < handle->state.dead_mask.size() && written < capacity; ++i) {
    if (!handle->state.dead_mask[i]) {
      out_indices[written++] = i;
    }
  }
  return written;
}

slimserve_session_summary_t slimserve_session_summary(const slimserve_session_handle_t* handle) {
  slimserve_session_summary_t out{};
  if (handle == nullptr) {
    return out;
  }
  const size_t dead_tokens = static_cast<size_t>(
      std::count(handle->state.dead_mask.begin(), handle->state.dead_mask.end(), std::uint8_t{1}));
  out.session_id = handle->state.id;
  out.seq_len = handle->state.seq_len;
  out.active_tokens = handle->state.seq_len - dead_tokens;
  out.dead_tokens = dead_tokens;
  out.decode_steps = handle->state.decode_steps;
  out.absolute_position_cursor = handle->state.absolute_position_cursor;
  out.compaction_count = handle->state.compactions.size();
  out.kv_megabytes = slimserve::estimate_session_kv_megabytes(handle->config, handle->state);
  return out;
}

}  // extern "C"
