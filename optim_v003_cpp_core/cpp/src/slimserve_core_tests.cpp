#include "slimserve_core.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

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

  std::cout << "slimserve_core_tests: ok\n";
  return 0;
}
