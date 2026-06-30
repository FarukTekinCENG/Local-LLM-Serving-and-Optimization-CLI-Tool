#include "slimserve_core.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main() {
  slimserve::EngineConfig cfg;
  cfg.min_context_len = 1024;
  cfg.prefix_protect = 128;
  cfg.recent_window = 128;
  cfg.anchor_stride = 64;
  cfg.compaction_interval = 4;
  cfg.compaction_threshold = 0.20;
  cfg.max_dead_per_round = 0.10;
  cfg.max_total_dead = 0.40;
  cfg.num_layers = 24;
  cfg.num_kv_heads = 8;
  cfg.head_dim = 128;

  slimserve::SessionState state = slimserve::initialize_session(cfg, 7, 2048);
  require(state.seq_len == 2048, "prefill length mismatch");
  require(state.absolute_position_cursor == 2048, "cursor mismatch");

  for (int i = 0; i < 16; ++i) {
    slimserve::append_token(state);
    slimserve::maybe_compact(cfg, state);
  }

  require(!state.compactions.empty(), "expected at least one compaction");
  require(state.absolute_position_cursor == 2064, "absolute cursor must stay monotonic");
  require(state.seq_len < 2064, "compaction should reduce physical seq len");
  require(state.compactions.back().active_kv_ratio < 1.0, "active ratio should drop after compaction");

  const double kv_mib = slimserve::estimate_session_kv_megabytes(cfg, state);
  require(kv_mib > 0.0, "kv estimate must be positive");

  const slimserve::CapacityEstimate cap = slimserve::estimate_capacity(cfg, state, 4096.0);
  require(cap.max_resident_sessions > 0, "capacity estimate should allow at least one session");

  const auto schedule = slimserve::simulate_round_robin(cfg, 3, 2048, 8);
  require(schedule.size() == 24, "round robin schedule size mismatch");
  require(schedule.front().session_id == 0, "schedule order mismatch");
  require(schedule[1].session_id == 1, "schedule order mismatch");
  require(schedule[2].session_id == 2, "schedule order mismatch");

  slimserve::EngineConfig index_cfg;
  index_cfg.min_context_len = 32;
  index_cfg.prefix_protect = 4;
  index_cfg.recent_window = 4;
  index_cfg.anchor_stride = 8;
  index_cfg.compaction_interval = 1;
  index_cfg.compaction_threshold = 0.20;
  index_cfg.max_dead_per_round = 0.50;
  index_cfg.max_total_dead = 0.80;
  slimserve::SessionState index_state = slimserve::initialize_session(index_cfg, 8, 32);
  slimserve::append_token(index_state);
  const slimserve::CompactionEvent index_event = slimserve::maybe_compact(index_cfg, index_state);
  require(index_event.old_len == 33, "index event old_len mismatch");
  require(index_event.new_len == 17, "index event new_len mismatch");
  const std::vector<std::size_t> expected{
      0, 1, 2, 3, 8, 16, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};
  require(index_state.last_compaction_active_indices == expected, "active indices must refer to old KV slots");

  slimserve::EngineConfig score_cfg;
  score_cfg.min_context_len = 32;
  score_cfg.prefix_protect = 4;
  score_cfg.recent_window = 4;
  score_cfg.anchor_stride = 8;
  score_cfg.compaction_interval = 1;
  score_cfg.compaction_threshold = 0.02;
  score_cfg.max_dead_per_round = 0.04;
  score_cfg.max_total_dead = 0.80;
  slimserve::SessionState score_state = slimserve::initialize_session(score_cfg, 9, 32);
  slimserve::append_token(score_state);
  std::vector<double> scores(33, 1.0);
  scores[21] = 0.0;
  slimserve::update_token_importance(score_state, scores, 0.0);
  const slimserve::CompactionEvent score_event = slimserve::maybe_compact(score_cfg, score_state);
  require(score_event.old_len == 33, "score event old_len mismatch");
  require(score_event.new_len == 32, "score event new_len mismatch");
  std::vector<std::size_t> expected_score;
  for (std::size_t i = 0; i < 33; ++i) {
    if (i != 21) {
      expected_score.push_back(i);
    }
  }
  require(score_state.last_compaction_active_indices == expected_score, "importance score should drive native drop selection");

  std::cout << "slimserve_core_tests: ok\n";
  return 0;
}
