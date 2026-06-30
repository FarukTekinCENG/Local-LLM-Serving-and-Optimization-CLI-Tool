#include "slimserve_c_api.h"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

void require_equal(const std::vector<size_t>& got, const std::vector<size_t>& expected, const char* msg) {
  if (got != expected) {
    throw std::runtime_error(msg);
  }
}

}

int main() {
  slimserve_engine_config_t cfg = slimserve_default_config();
  cfg.min_context_len = 1024;
  cfg.compaction_interval = 4;
  cfg.compaction_threshold = 0.20;
  cfg.max_dead_per_round = 0.10;
  cfg.max_total_dead = 0.40;

  slimserve_session_handle_t* handle = slimserve_session_create(&cfg, 3, 2048);
  require(handle != nullptr, "session create failed");
  for (int i = 0; i < 16; ++i) {
    slimserve_session_append_token(handle);
    static_cast<void>(slimserve_session_maybe_compact(handle));
  }

  const slimserve_session_summary_t summary = slimserve_session_summary(handle);
  require(summary.absolute_position_cursor == 2064, "cursor mismatch");
  require(summary.seq_len < 2064, "expected compaction");
  require(summary.compaction_count > 0, "expected compaction count");

  std::vector<size_t> active(summary.seq_len);
  const size_t active_count = slimserve_session_collect_active_indices(handle, active.data(), active.size());
  require(active_count == summary.active_tokens, "active index count mismatch");
  require(summary.active_tokens + summary.dead_tokens == summary.seq_len, "token accounting mismatch");
  slimserve_session_destroy(handle);

  slimserve_engine_config_t index_cfg = slimserve_default_config();
  index_cfg.min_context_len = 32;
  index_cfg.prefix_protect = 4;
  index_cfg.recent_window = 4;
  index_cfg.anchor_stride = 8;
  index_cfg.compaction_interval = 1;
  index_cfg.compaction_threshold = 0.20;
  index_cfg.max_dead_per_round = 0.50;
  index_cfg.max_total_dead = 0.80;

  slimserve_session_handle_t* index_handle = slimserve_session_create(&index_cfg, 4, 32);
  require(index_handle != nullptr, "index session create failed");
  slimserve_session_append_token(index_handle);
  const slimserve_compaction_event_t event = slimserve_session_maybe_compact(index_handle);
  require(event.old_len == 33, "index event old_len mismatch");
  require(event.new_len == 17, "index event new_len mismatch");
  require(event.dropped == 16, "index event dropped mismatch");

  std::vector<size_t> expected{
      0, 1, 2, 3, 8, 16, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};
  std::vector<size_t> sparse(expected.size());
  const size_t sparse_count =
      slimserve_session_collect_active_indices(index_handle, sparse.data(), sparse.size());
  require(sparse_count == expected.size(), "sparse active index count mismatch");
  require_equal(sparse, expected, "active indices must refer to pre-compaction KV slots");
  slimserve_session_destroy(index_handle);

  slimserve_engine_config_t score_cfg = slimserve_default_config();
  score_cfg.min_context_len = 32;
  score_cfg.prefix_protect = 4;
  score_cfg.recent_window = 4;
  score_cfg.anchor_stride = 8;
  score_cfg.compaction_interval = 1;
  score_cfg.compaction_threshold = 0.02;
  score_cfg.max_dead_per_round = 0.04;
  score_cfg.max_total_dead = 0.80;

  slimserve_session_handle_t* score_handle = slimserve_session_create(&score_cfg, 5, 32);
  require(score_handle != nullptr, "score session create failed");
  slimserve_session_append_token(score_handle);
  std::vector<double> scores(33, 1.0);
  scores[21] = 0.0;
  slimserve_session_update_token_importance(score_handle, scores.data(), scores.size(), 0.0);
  const slimserve_compaction_event_t score_event = slimserve_session_maybe_compact(score_handle);
  require(score_event.old_len == 33, "score event old_len mismatch");
  require(score_event.new_len == 32, "score event new_len mismatch");
  require(score_event.dropped == 1, "score event dropped mismatch");

  std::vector<size_t> expected_score;
  for (size_t i = 0; i < 33; ++i) {
    if (i != 21) {
      expected_score.push_back(i);
    }
  }
  std::vector<size_t> scored(expected_score.size());
  const size_t scored_count =
      slimserve_session_collect_active_indices(score_handle, scored.data(), scored.size());
  require(scored_count == expected_score.size(), "scored active index count mismatch");
  require_equal(scored, expected_score, "importance score should drive native drop selection");
  slimserve_session_destroy(score_handle);

  std::cout << "bridge_probe: ok\n";
  return 0;
}
