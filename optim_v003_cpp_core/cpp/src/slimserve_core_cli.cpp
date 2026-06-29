#include "slimserve_core.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::size_t arg_size(int argc, char** argv, const std::string& name, std::size_t fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == name) {
      return static_cast<std::size_t>(std::strtoull(argv[i + 1], nullptr, 10));
    }
  }
  return fallback;
}

double arg_double(int argc, char** argv, const std::string& name, double fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == name) {
      return std::strtod(argv[i + 1], nullptr);
    }
  }
  return fallback;
}

}  // namespace

int main(int argc, char** argv) {
  slimserve::EngineConfig cfg;
  cfg.min_context_len = arg_size(argc, argv, "--min-context-len", 4096);
  cfg.prefix_protect = arg_size(argc, argv, "--prefix-protect", 256);
  cfg.recent_window = arg_size(argc, argv, "--recent-window", 512);
  cfg.anchor_stride = arg_size(argc, argv, "--anchor-stride", 128);
  cfg.compaction_interval = arg_size(argc, argv, "--compaction-interval", 8);
  cfg.compaction_threshold = arg_double(argc, argv, "--compaction-threshold", 0.30);
  cfg.max_dead_per_round = arg_double(argc, argv, "--max-dead-per-round", 0.05);
  cfg.max_total_dead = arg_double(argc, argv, "--max-total-dead", 0.35);
  cfg.num_layers = arg_size(argc, argv, "--num-layers", 32);
  cfg.num_kv_heads = arg_size(argc, argv, "--num-kv-heads", 8);
  cfg.head_dim = arg_size(argc, argv, "--head-dim", 128);
  cfg.kv_bytes_per_scalar = arg_double(argc, argv, "--kv-bytes-per-scalar", 2.0);

  const std::size_t sessions = arg_size(argc, argv, "--sessions", 4);
  const std::size_t prompt_len = arg_size(argc, argv, "--prompt-len", 16384);
  const std::size_t decode_steps = arg_size(argc, argv, "--decode-steps", 64);
  const double vram_budget_mib = arg_double(argc, argv, "--vram-budget-mib", 4096.0);

  std::vector<slimserve::SessionState> states;
  states.reserve(sessions);
  for (std::size_t i = 0; i < sessions; ++i) {
    states.push_back(slimserve::initialize_session(cfg, i, prompt_len));
  }

  for (std::size_t step = 0; step < decode_steps; ++step) {
    for (slimserve::SessionState& state : states) {
      slimserve::append_token(state);
      slimserve::maybe_compact(cfg, state);
    }
  }

  const slimserve::EngineSummary engine_summary = slimserve::summarize_engine(cfg, states);
  const slimserve::CapacityEstimate capacity =
      slimserve::estimate_capacity(cfg, states.empty() ? slimserve::SessionState{} : states.front(), vram_budget_mib);
  std::cout << slimserve::render_json_report(cfg, states, engine_summary, capacity);
  return 0;
}
