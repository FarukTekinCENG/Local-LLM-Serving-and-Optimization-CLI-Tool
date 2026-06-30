#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct slimserve_engine_config {
  size_t min_context_len;
  size_t prefix_protect;
  size_t recent_window;
  size_t anchor_stride;
  size_t compaction_interval;
  double compaction_threshold;
  double max_dead_per_round;
  double max_total_dead;
  size_t num_layers;
  size_t num_kv_heads;
  size_t head_dim;
  double kv_bytes_per_scalar;
} slimserve_engine_config_t;

typedef struct slimserve_compaction_event {
  size_t old_len;
  size_t new_len;
  size_t dropped;
  double active_kv_ratio;
  size_t decode_step;
} slimserve_compaction_event_t;

typedef struct slimserve_session_summary {
  size_t session_id;
  size_t seq_len;
  size_t active_tokens;
  size_t dead_tokens;
  size_t decode_steps;
  int64_t absolute_position_cursor;
  size_t compaction_count;
  double kv_megabytes;
} slimserve_session_summary_t;

typedef struct slimserve_session_handle slimserve_session_handle_t;

slimserve_engine_config_t slimserve_default_config(void);
slimserve_session_handle_t* slimserve_session_create(
    const slimserve_engine_config_t* config,
    size_t session_id,
    size_t prompt_len);
void slimserve_session_destroy(slimserve_session_handle_t* handle);
void slimserve_session_append_token(slimserve_session_handle_t* handle);
void slimserve_session_update_token_importance(
    slimserve_session_handle_t* handle,
    const double* scores,
    size_t count,
    double beta);
slimserve_compaction_event_t slimserve_session_maybe_compact(slimserve_session_handle_t* handle);
size_t slimserve_session_collect_active_indices(
    const slimserve_session_handle_t* handle,
    size_t* out_indices,
    size_t capacity);
slimserve_session_summary_t slimserve_session_summary(const slimserve_session_handle_t* handle);

#ifdef __cplusplus
}
#endif
