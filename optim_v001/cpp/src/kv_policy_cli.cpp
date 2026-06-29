#include "kv_policy.hpp"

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
  slimserve::PolicyConfig cfg;
  const std::size_t n = arg_size(argc, argv, "--tokens", 8192);
  cfg.min_context_len = arg_size(argc, argv, "--min-context-len", 1024);
  cfg.prefix_protect = arg_size(argc, argv, "--prefix-protect", 256);
  cfg.recent_window = arg_size(argc, argv, "--recent-window", 512);
  cfg.anchor_stride = arg_size(argc, argv, "--anchor-stride", 128);
  cfg.max_dead_per_round = arg_double(argc, argv, "--max-dead-per-round", 0.05);
  cfg.max_total_dead = arg_double(argc, argv, "--max-total-dead", 0.35);

  std::vector<std::int64_t> positions(n);
  std::vector<std::uint8_t> protected_mask(n, 0);
  std::vector<std::uint8_t> dead_mask(n, 0);
  for (std::size_t i = 0; i < n; ++i) {
    positions[i] = static_cast<std::int64_t>(i);
  }
  for (std::size_t i = 0; i < std::min(n, cfg.prefix_protect); ++i) {
    protected_mask[i] = 1;
  }

  const auto result =
      slimserve::select_dead_candidates(cfg, protected_mask, dead_mask, positions, static_cast<std::int64_t>(n));
  const double active_ratio_after_round =
      n == 0 ? 1.0 : static_cast<double>(n - result.candidates.size()) / static_cast<double>(n);

  std::cout << "{\n"
            << "  \"tokens\": " << n << ",\n"
            << "  \"eligible\": " << result.eligible << ",\n"
            << "  \"selected\": " << result.candidates.size() << ",\n"
            << "  \"max_total_dead\": " << result.max_total_dead << ",\n"
            << "  \"active_ratio_after_one_round\": " << active_ratio_after_round << "\n"
            << "}\n";
  return 0;
}
