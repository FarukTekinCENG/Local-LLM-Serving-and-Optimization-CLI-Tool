#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace slimserve {

struct EngineConfig {
  std::size_t min_context_len = 4096;
  std::size_t prefix_protect = 256;
  std::size_t recent_window = 512;
  std::size_t anchor_stride = 128;
  std::size_t compaction_interval = 8;
  double compaction_threshold = 0.30;
  double max_dead_per_round = 0.05;
  double max_total_dead = 0.35;
  std::size_t num_layers = 32;
  std::size_t num_kv_heads = 8;
  std::size_t head_dim = 128;
  double kv_bytes_per_scalar = 2.0;
};

struct CompactionEvent {
  std::size_t old_len = 0;
  std::size_t new_len = 0;
  std::size_t dropped = 0;
  double active_kv_ratio = 1.0;
  std::size_t decode_step = 0;
};

struct SessionState {
  std::size_t id = 0;
  std::size_t prompt_len = 0;
  std::size_t seq_len = 0;
  std::size_t decode_steps = 0;
  std::int64_t absolute_position_cursor = 0;
  std::vector<std::int64_t> active_position_ids;
  std::vector<double> token_importance;
  std::vector<std::uint8_t> protected_mask;
  std::vector<std::uint8_t> dead_mask;
  std::vector<std::size_t> last_compaction_active_indices;
  std::vector<CompactionEvent> compactions;
};

SessionState initialize_session(const EngineConfig& cfg, std::size_t session_id, std::size_t prompt_len);
void append_token(SessionState& state);
void update_token_importance(SessionState& state, const std::vector<double>& scores, double beta);
std::vector<std::size_t> select_dead_candidates(const EngineConfig& cfg, const SessionState& state);
bool should_compact(const EngineConfig& cfg, const SessionState& state);
CompactionEvent apply_compaction(SessionState& state);
CompactionEvent maybe_compact(const EngineConfig& cfg, SessionState& state);
double estimate_session_kv_megabytes(const EngineConfig& cfg, const SessionState& state);

}  // namespace slimserve
