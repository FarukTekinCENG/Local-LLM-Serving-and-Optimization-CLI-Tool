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
  std::cout << "bridge_probe: ok\n";
  return 0;
}
