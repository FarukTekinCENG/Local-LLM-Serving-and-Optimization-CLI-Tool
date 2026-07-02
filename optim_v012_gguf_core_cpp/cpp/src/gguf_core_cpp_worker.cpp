#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <poll.h>
#include <unistd.h>

namespace {

struct LlamaModelDeleter {
  void operator()(llama_model * model) const {
    if (model != nullptr) {
      llama_model_free(model);
    }
  }
};

struct LlamaContextDeleter {
  void operator()(llama_context * ctx) const {
    if (ctx != nullptr) {
      llama_free(ctx);
    }
  }
};

struct LlamaSamplerDeleter {
  void operator()(llama_sampler * sampler) const {
    if (sampler != nullptr) {
      llama_sampler_free(sampler);
    }
  }
};

using ModelPtr = std::unique_ptr<llama_model, LlamaModelDeleter>;
using ContextPtr = std::unique_ptr<llama_context, LlamaContextDeleter>;
using SamplerPtr = std::unique_ptr<llama_sampler, LlamaSamplerDeleter>;

struct Options {
  std::string model_path;
  int32_t context_size = 8192;
  int32_t gpu_layers = -1;
  int32_t batch_size = 2048;
  int32_t ubatch_size = 512;
  int32_t threads = -1;
  int32_t threads_batch = -1;
  int32_t seed = -1;
  int32_t parallel = 1;
  int32_t scheduler_wait_ms = 2;
  bool require_gpu = true;
  bool flash_attention = true;
  bool use_mmap = true;
  bool use_mlock = false;
  bool cache_prompt = true;
  bool cache_idle_slots = true;
  bool context_shift = true;
  bool kv_unified = true;
  int32_t cache_reuse = 0;
  float slot_prompt_similarity = 0.10f;
  ggml_type cache_type = GGML_TYPE_Q8_0;
};

struct Request {
  std::string request_id;
  int32_t max_tokens = 0;
  float temperature = 0.0f;
  float top_p = 0.9f;
  std::string prompt;
};

std::vector<std::string> split_ws(const std::string & line) {
  std::istringstream stream(line);
  std::vector<std::string> parts;
  std::string part;
  while (stream >> part) {
    parts.push_back(part);
  }
  return parts;
}

int32_t parse_i32(const std::string & value, const std::string & name) {
  char * end = nullptr;
  const long parsed = std::strtol(value.c_str(), &end, 10);
  if (end == value.c_str() || *end != '\0') {
    throw std::runtime_error("invalid integer for " + name + ": " + value);
  }
  return static_cast<int32_t>(parsed);
}

float parse_f32(const std::string & value, const std::string & name) {
  char * end = nullptr;
  const float parsed = std::strtof(value.c_str(), &end);
  if (end == value.c_str() || *end != '\0') {
    throw std::runtime_error("invalid float for " + name + ": " + value);
  }
  return parsed;
}

bool parse_bool(const std::string & value) {
  const std::string lower = [&]() {
    std::string out = value;
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char ch) {
      return static_cast<char>(std::tolower(ch));
    });
    return out;
  }();
  return lower == "1" || lower == "true" || lower == "yes" || lower == "on";
}

ggml_type parse_cache_type(const std::string & raw) {
  if (raw == "f16") {
    return GGML_TYPE_F16;
  }
  if (raw == "q8_0") {
    return GGML_TYPE_Q8_0;
  }
  if (raw == "q4_0") {
    return GGML_TYPE_Q4_0;
  }
  throw std::runtime_error("unsupported KV cache type for native GGUF worker: " + raw);
}

Options parse_options(int argc, char ** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    auto need_value = [&](const std::string & name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + name);
      }
      ++i;
      return argv[i];
    };
    if (key == "--model") {
      options.model_path = need_value(key);
    } else if (key == "--ctx-size") {
      options.context_size = parse_i32(need_value(key), key);
    } else if (key == "--gpu-layers") {
      options.gpu_layers = parse_i32(need_value(key), key);
    } else if (key == "--batch-size") {
      options.batch_size = parse_i32(need_value(key), key);
    } else if (key == "--ubatch-size") {
      options.ubatch_size = parse_i32(need_value(key), key);
    } else if (key == "--threads") {
      options.threads = parse_i32(need_value(key), key);
    } else if (key == "--threads-batch") {
      options.threads_batch = parse_i32(need_value(key), key);
    } else if (key == "--seed") {
      options.seed = parse_i32(need_value(key), key);
    } else if (key == "--parallel" || key == "--slots") {
      options.parallel = parse_i32(need_value(key), key);
    } else if (key == "--scheduler-wait-ms") {
      options.scheduler_wait_ms = parse_i32(need_value(key), key);
    } else if (key == "--require-gpu") {
      options.require_gpu = parse_bool(need_value(key));
    } else if (key == "--flash-attn") {
      options.flash_attention = parse_bool(need_value(key));
    } else if (key == "--mmap") {
      options.use_mmap = parse_bool(need_value(key));
    } else if (key == "--mlock") {
      options.use_mlock = parse_bool(need_value(key));
    } else if (key == "--cache-prompt") {
      options.cache_prompt = parse_bool(need_value(key));
    } else if (key == "--cache-idle-slots") {
      options.cache_idle_slots = parse_bool(need_value(key));
    } else if (key == "--cache-reuse") {
      options.cache_reuse = parse_i32(need_value(key), key);
    } else if (key == "--slot-prompt-similarity") {
      options.slot_prompt_similarity = parse_f32(need_value(key), key);
    } else if (key == "--context-shift") {
      options.context_shift = parse_bool(need_value(key));
    } else if (key == "--kv-unified") {
      options.kv_unified = parse_bool(need_value(key));
    } else if (key == "--cache-type") {
      options.cache_type = parse_cache_type(need_value(key));
    } else {
      throw std::runtime_error("unknown option: " + key);
    }
  }
  if (options.model_path.empty()) {
    throw std::runtime_error("--model is required");
  }
  if (options.context_size <= 0 || options.batch_size <= 0 || options.ubatch_size <= 0) {
    throw std::runtime_error("context, batch and ubatch sizes must be positive");
  }
  if (options.parallel <= 0) {
    throw std::runtime_error("parallel/slots must be positive");
  }
  return options;
}

const char kBase64Alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64_encode(const std::string & input) {
  std::string out;
  int value = 0;
  int bits = -6;
  for (const unsigned char ch : input) {
    value = (value << 8) + ch;
    bits += 8;
    while (bits >= 0) {
      out.push_back(kBase64Alphabet[(value >> bits) & 0x3F]);
      bits -= 6;
    }
  }
  if (bits > -6) {
    out.push_back(kBase64Alphabet[((value << 8) >> (bits + 8)) & 0x3F]);
  }
  while (out.size() % 4 != 0) {
    out.push_back('=');
  }
  return out;
}

std::string base64_decode(const std::string & input) {
  std::vector<int> table(256, -1);
  for (int i = 0; i < 64; ++i) {
    table[static_cast<unsigned char>(kBase64Alphabet[i])] = i;
  }
  std::string out;
  int value = 0;
  int bits = -8;
  for (const unsigned char ch : input) {
    if (ch == '=') {
      break;
    }
    if (table[ch] == -1) {
      throw std::runtime_error("invalid base64 payload");
    }
    value = (value << 6) + table[ch];
    bits += 6;
    if (bits >= 0) {
      out.push_back(static_cast<char>((value >> bits) & 0xFF));
      bits -= 8;
    }
  }
  return out;
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
  int32_t n_tokens = llama_tokenize(
      vocab,
      text.c_str(),
      static_cast<int32_t>(text.size()),
      nullptr,
      0,
      true,
      true);
  if (n_tokens < 0) {
    n_tokens = -n_tokens;
  }
  if (n_tokens <= 0) {
    throw std::runtime_error("prompt tokenization produced no tokens");
  }
  std::vector<llama_token> tokens(static_cast<size_t>(n_tokens));
  const int32_t written = llama_tokenize(
      vocab,
      text.c_str(),
      static_cast<int32_t>(text.size()),
      tokens.data(),
      n_tokens,
      true,
      true);
  if (written < 0) {
    throw std::runtime_error("prompt tokenization failed");
  }
  tokens.resize(static_cast<size_t>(written));
  return tokens;
}

std::string detokenize_tokens(const llama_vocab * vocab, const std::vector<llama_token> & tokens) {
  if (tokens.empty()) {
    return "";
  }
  std::vector<char> buffer(std::max<size_t>(128, tokens.size() * 16));
  int32_t written = llama_detokenize(
      vocab,
      tokens.data(),
      static_cast<int32_t>(tokens.size()),
      buffer.data(),
      static_cast<int32_t>(buffer.size()),
      false,
      false);
  if (written < 0) {
    buffer.resize(static_cast<size_t>(-written));
    written = llama_detokenize(
        vocab,
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        buffer.data(),
        static_cast<int32_t>(buffer.size()),
        false,
        false);
  }
  if (written <= 0) {
    return "";
  }
  return std::string(buffer.data(), static_cast<size_t>(written));
}

SamplerPtr make_sampler(float temperature, float top_p, int32_t seed) {
  llama_sampler_chain_params params = llama_sampler_chain_default_params();
  SamplerPtr sampler(llama_sampler_chain_init(params));
  if (!sampler) {
    throw std::runtime_error("failed to create llama sampler chain");
  }
  if (temperature <= 0.0f) {
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
  } else {
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(40));
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(top_p, 1));
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temperature));
    const uint32_t actual_seed =
        seed < 0 ? static_cast<uint32_t>(LLAMA_DEFAULT_SEED) : static_cast<uint32_t>(seed);
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(actual_seed));
  }
  return sampler;
}

Request parse_generate_request(const std::vector<std::string> & parts);
void write_error(const std::string & request_id, const std::string & message);

class NativeSession {
 public:
  explicit NativeSession(const Options & options) : options_(options) {
    llama_backend_init();
    if (options_.require_gpu && !llama_supports_gpu_offload()) {
      throw std::runtime_error("native GGUF C++ worker requires GPU offload, but linked libllama does not support it");
    }

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = options_.gpu_layers;
    model_params.use_mmap = options_.use_mmap;
    model_params.use_mlock = options_.use_mlock;

    model_.reset(llama_model_load_from_file(options_.model_path.c_str(), model_params));
    if (!model_) {
      throw std::runtime_error("failed to load GGUF model: " + options_.model_path);
    }
    vocab_ = llama_model_get_vocab(model_.get());
    if (vocab_ == nullptr) {
      throw std::runtime_error("loaded model does not expose a vocabulary");
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(options_.context_size);
    ctx_params.n_batch = static_cast<uint32_t>(options_.batch_size);
    ctx_params.n_ubatch = static_cast<uint32_t>(options_.ubatch_size);
    ctx_params.n_seq_max = static_cast<uint32_t>(options_.parallel);
    ctx_params.n_outputs_max = static_cast<uint32_t>(options_.parallel);
    ctx_params.type_k = options_.cache_type;
    ctx_params.type_v = options_.cache_type;
    ctx_params.flash_attn_type =
        options_.flash_attention ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx_params.offload_kqv = true;
    ctx_params.op_offload = true;
    ctx_params.kv_unified = options_.kv_unified;
    if (options_.threads > 0) {
      ctx_params.n_threads = options_.threads;
    }
    if (options_.threads_batch > 0) {
      ctx_params.n_threads_batch = options_.threads_batch;
    }

    ctx_.reset(llama_init_from_model(model_.get(), ctx_params));
    if (!ctx_) {
      throw std::runtime_error("failed to create llama context");
    }

    const int32_t batch_capacity = std::max<int32_t>(options_.parallel, options_.batch_size);
    batch_ = llama_batch_init(batch_capacity, 0, 1);
    batch_capacity_ = batch_capacity;
    slot_cached_prompt_tokens_.resize(static_cast<size_t>(options_.parallel));
    output_refs_.reserve(static_cast<size_t>(options_.parallel));
    for (int32_t seq = 0; seq < options_.parallel; ++seq) {
      free_seq_ids_.push_back(seq);
    }
  }

  NativeSession(const NativeSession &) = delete;
  NativeSession & operator=(const NativeSession &) = delete;

  ~NativeSession() {
    if (batch_capacity_ > 0) {
      llama_batch_free(batch_);
    }
    ctx_.reset();
    model_.reset();
    llama_backend_free();
  }

  void run_loop() {
    bool shutdown = false;
    while (!shutdown) {
      try {
        if (active_.empty() && pending_.empty()) {
          shutdown = !read_stdin_command(true);
        }
        if (active_.empty()) {
          drain_available_commands(options_.scheduler_wait_ms, shutdown);
        } else if (!free_seq_ids_.empty()) {
          drain_available_commands(0, shutdown);
        }
        start_pending_requests();
        if (!active_.empty()) {
          step_active_batch();
        }
      } catch (const std::exception & exc) {
        fail_active_requests(exc.what());
      } catch (...) {
        fail_active_requests("unknown native GGUF C++ worker scheduler failure");
      }
    }
  }

  bool supports_gpu_offload() const {
    return llama_supports_gpu_offload();
  }

 private:
  struct ActiveRequest {
    Request request;
    llama_seq_id seq_id = 0;
    std::vector<llama_token> prompt_tokens;
    std::vector<llama_token> generated_tokens;
    int32_t reported_prompt_tokens = 0;
    SamplerPtr sampler;
    size_t prompt_offset = 0;
    llama_pos pos = 0;
    int32_t generated = 0;
    llama_token pending_token = 0;
    bool has_pending_token = false;
    bool complete = false;
    std::chrono::steady_clock::time_point started;
  };

  struct OutputRef {
    size_t active_index = 0;
    int32_t logits_index = 0;
    bool advance_pos = false;
  };

  int32_t common_prefix_len(
      llama_seq_id seq_id,
      const std::vector<llama_token> & prompt_tokens) const {
    const auto & cached_prompt_tokens = slot_cached_prompt_tokens_[static_cast<size_t>(seq_id)];
    if (!options_.cache_prompt || !options_.cache_idle_slots || cached_prompt_tokens.empty()) {
      return 0;
    }
    int32_t common = 0;
    const int32_t max_common = static_cast<int32_t>(
        std::min(cached_prompt_tokens.size(), prompt_tokens.size()));
    while (common < max_common && cached_prompt_tokens[static_cast<size_t>(common)] == prompt_tokens[static_cast<size_t>(common)]) {
      ++common;
    }
    return common;
  }

  int32_t reusable_prefix_len(
      llama_seq_id seq_id,
      const std::vector<llama_token> & prompt_tokens) const {
    if (options_.cache_reuse <= 0) {
      return 0;
    }
    int32_t common = common_prefix_len(seq_id, prompt_tokens);
    if (options_.cache_reuse > 0) {
      common = std::min(common, options_.cache_reuse);
    }
    return common;
  }

  void prepare_memory_for_prompt(
      llama_seq_id seq_id,
      const std::vector<llama_token> & prompt_tokens,
      int32_t reusable_prefix) {
    llama_memory_t memory = llama_get_memory(ctx_.get());
    auto & cached_prompt_tokens = slot_cached_prompt_tokens_[static_cast<size_t>(seq_id)];
    if (!options_.cache_prompt || reusable_prefix <= 0) {
      llama_memory_seq_rm(memory, seq_id, -1, -1);
      cached_prompt_tokens.clear();
      return;
    }
    if (!llama_memory_seq_rm(memory, seq_id, reusable_prefix, -1)) {
      llama_memory_seq_rm(memory, seq_id, -1, -1);
      cached_prompt_tokens.clear();
      return;
    }
    cached_prompt_tokens.assign(prompt_tokens.begin(), prompt_tokens.begin() + reusable_prefix);
  }

  void finish_request_prompt_cache(llama_seq_id seq_id, const std::vector<llama_token> & prompt_tokens) {
    const int32_t prompt_len = static_cast<int32_t>(prompt_tokens.size());
    auto & cached_prompt_tokens = slot_cached_prompt_tokens_[static_cast<size_t>(seq_id)];
    if (!options_.cache_prompt || !options_.cache_idle_slots) {
      llama_memory_seq_rm(llama_get_memory(ctx_.get()), seq_id, -1, -1);
      cached_prompt_tokens.clear();
      return;
    }
    llama_memory_seq_rm(llama_get_memory(ctx_.get()), seq_id, prompt_len, -1);
    cached_prompt_tokens = prompt_tokens;
  }

  llama_seq_id take_best_free_seq_id(const std::vector<llama_token> & prompt_tokens) {
    if (free_seq_ids_.empty()) {
      throw std::runtime_error("no free native sequence slots available");
    }
    auto selected = free_seq_ids_.begin();
    if (options_.cache_prompt && options_.cache_idle_slots && !prompt_tokens.empty()) {
      auto best = free_seq_ids_.begin();
      int32_t best_common = -1;
      for (auto it = free_seq_ids_.begin(); it != free_seq_ids_.end(); ++it) {
        const int32_t common = common_prefix_len(*it, prompt_tokens);
        if (common > best_common) {
          best_common = common;
          best = it;
        }
      }
      const float similarity =
          static_cast<float>(std::max(0, best_common)) /
          static_cast<float>(std::max<size_t>(1, prompt_tokens.size()));
      if (similarity >= options_.slot_prompt_similarity) {
        selected = best;
      }
    }
    const llama_seq_id seq_id = *selected;
    free_seq_ids_.erase(selected);
    return seq_id;
  }

  void drain_available_commands(int timeout_ms, bool & shutdown) {
    while (!shutdown && read_stdin_command(false, timeout_ms)) {
      timeout_ms = 0;
    }
  }

  bool stdin_has_data(int timeout_ms) const {
    pollfd fd{};
    fd.fd = STDIN_FILENO;
    fd.events = POLLIN;
    const int rc = poll(&fd, 1, timeout_ms);
    return rc > 0 && (fd.revents & POLLIN) != 0;
  }

  bool read_stdin_command(bool block, int timeout_ms = 0) {
    if (!block && !stdin_has_data(timeout_ms)) {
      return false;
    }
    std::string line;
    if (!std::getline(std::cin, line)) {
      return false;
    }
    if (line.empty()) {
      return true;
    }
    const std::vector<std::string> parts = split_ws(line);
    if (parts.empty()) {
      return true;
    }
    if (parts[0] == "PING") {
      std::cout << "PONG\n" << std::flush;
      return true;
    }
    if (parts[0] == "BYE") {
      return false;
    }
    if (parts[0] != "GENERATE") {
      write_error(parts.size() > 1 ? parts[1] : "unknown", "unknown command: " + parts[0]);
      return true;
    }
    try {
      pending_.push_back(parse_generate_request(parts));
    } catch (const std::exception & exc) {
      write_error(parts.size() > 1 ? parts[1] : "unknown", exc.what());
    }
    return true;
  }

  void start_pending_requests() {
    while (!pending_.empty() && !free_seq_ids_.empty()) {
      Request request = std::move(pending_.front());
      pending_.pop_front();
      try {
        if (request.max_tokens <= 0) {
          throw std::runtime_error("max_tokens must be positive");
        }
        std::vector<llama_token> prompt_tokens = tokenize(vocab_, request.prompt);
        fit_prompt_to_context(prompt_tokens, request.max_tokens);
        const llama_seq_id seq_id = take_best_free_seq_id(prompt_tokens);
        try {
          active_.push_back(prepare_request(request, seq_id, std::move(prompt_tokens)));
        } catch (...) {
          free_seq_ids_.push_back(seq_id);
          throw;
        }
      } catch (const std::exception & exc) {
        write_error(request.request_id, exc.what());
      }
    }
  }

  ActiveRequest prepare_request(
      const Request & request,
      llama_seq_id seq_id,
      std::vector<llama_token> prompt_tokens) {
    ActiveRequest active;
    active.request = request;
    active.seq_id = seq_id;
    active.started = std::chrono::steady_clock::now();
    active.prompt_tokens = std::move(prompt_tokens);
    active.generated_tokens.reserve(static_cast<size_t>(request.max_tokens));
    active.reported_prompt_tokens = static_cast<int32_t>(active.prompt_tokens.size());

    const int32_t prompt_len = static_cast<int32_t>(active.prompt_tokens.size());
    int32_t reusable_prefix = reusable_prefix_len(seq_id, active.prompt_tokens);
    if (reusable_prefix >= prompt_len) {
      reusable_prefix = std::max<int32_t>(0, prompt_len - 1);
    }
    prepare_memory_for_prompt(seq_id, active.prompt_tokens, reusable_prefix);
    active.prompt_offset = static_cast<size_t>(reusable_prefix);
    active.pos = reusable_prefix;
    active.sampler = make_sampler(request.temperature, request.top_p, options_.seed);
    return active;
  }

  void fit_prompt_to_context(std::vector<llama_token> & prompt_tokens, int32_t max_tokens) const {
    const int32_t reserved_generation = std::max<int32_t>(1, std::min<int32_t>(max_tokens, options_.context_size / 2));
    const int32_t max_prompt = std::max<int32_t>(1, options_.context_size - reserved_generation);
    if (static_cast<int32_t>(prompt_tokens.size()) <= max_prompt) {
      return;
    }
    if (!options_.context_shift) {
      throw std::runtime_error("prompt + generation exceeds configured native context window");
    }
    prompt_tokens.erase(
        prompt_tokens.begin(),
        prompt_tokens.end() - max_prompt);
  }

  void add_batch_token(
      llama_token token,
      llama_pos pos,
      llama_seq_id seq_id,
      bool logits,
      size_t active_index,
      bool advance_pos_after_decode) {
    const int32_t batch_index = batch_.n_tokens;
    batch_.token[batch_index] = token;
    batch_.pos[batch_index] = pos;
    batch_.n_seq_id[batch_index] = 1;
    batch_.seq_id[batch_index][0] = seq_id;
    batch_.logits[batch_index] = logits ? 1 : 0;
    ++batch_.n_tokens;
    if (logits) {
      output_refs_.push_back(OutputRef{active_index, batch_index, advance_pos_after_decode});
    }
  }

  void step_active_batch() {
    batch_.n_tokens = 0;
    output_refs_.clear();

    for (size_t active_index = 0; active_index < active_.size(); ++active_index) {
      ActiveRequest & active = active_[active_index];
      if (active.complete) {
        continue;
      }

      if (active.has_pending_token) {
        if (active.pos + 1 >= options_.context_size) {
          shift_context(active);
        }
        add_batch_token(active.pending_token, active.pos, active.seq_id, true, active_index, true);
        active.has_pending_token = false;
      } else {
        while (active.prompt_offset < active.prompt_tokens.size() && batch_.n_tokens < batch_capacity_) {
          const bool is_last_prompt_token = active.prompt_offset + 1 == active.prompt_tokens.size();
          add_batch_token(
              active.prompt_tokens[active.prompt_offset],
              active.pos,
              active.seq_id,
              is_last_prompt_token,
              active_index,
              false);
          ++active.prompt_offset;
          ++active.pos;
          if (is_last_prompt_token) {
            break;
          }
        }
      }

      if (batch_.n_tokens >= batch_capacity_) {
        break;
      }
    }

    if (batch_.n_tokens <= 0) {
      finish_completed_requests();
      return;
    }
    const int32_t rc = llama_decode(ctx_.get(), batch_);
    if (rc != 0) {
      throw std::runtime_error("llama_decode failed while processing native batch: " + std::to_string(rc));
    }

    for (size_t output_index = 0; output_index < output_refs_.size(); ++output_index) {
      const OutputRef & ref = output_refs_[output_index];
      ActiveRequest & active = active_[ref.active_index];
      if (ref.advance_pos) {
        ++active.pos;
      }
      sample_next_token(active, ref.logits_index);
    }
    finish_completed_requests();
  }

  void sample_next_token(ActiveRequest & active, int32_t logits_index) {
    if (active.generated >= active.request.max_tokens) {
      active.complete = true;
      return;
    }
    const llama_token next = llama_sampler_sample(active.sampler.get(), ctx_.get(), logits_index);
    if (llama_vocab_is_eog(vocab_, next)) {
      active.complete = true;
      return;
    }
    active.generated_tokens.push_back(next);
    ++active.generated;
    if (active.generated >= active.request.max_tokens) {
      active.complete = true;
      return;
    }
    active.pending_token = next;
    active.has_pending_token = true;
  }

  void shift_context(ActiveRequest & active) {
    if (!options_.context_shift) {
      throw std::runtime_error("native context window exhausted and context shift is disabled");
    }
    llama_memory_t memory = llama_get_memory(ctx_.get());
    if (!llama_memory_can_shift(memory)) {
      throw std::runtime_error("linked llama.cpp memory backend does not support context shift");
    }
    const llama_pos discard = std::max<llama_pos>(1, options_.context_size / 2);
    llama_memory_seq_rm(memory, active.seq_id, 0, discard);
    llama_memory_seq_add(memory, active.seq_id, discard, -1, -discard);
    active.pos = std::max<llama_pos>(0, active.pos - discard);
  }

  void finish_completed_requests() {
    size_t i = 0;
    while (i < active_.size()) {
      if (!active_[i].complete) {
        ++i;
        continue;
      }
      ActiveRequest active = std::move(active_[i]);
      finish_request_prompt_cache(active.seq_id, active.prompt_tokens);
      const std::string text = detokenize_tokens(vocab_, active.generated_tokens);
      const auto elapsed = std::chrono::steady_clock::now() - active.started;
      const int64_t elapsed_us =
          std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
      std::cout << "RESULT " << active.request.request_id << " "
                << active.reported_prompt_tokens << " "
                << active.generated << " "
                << elapsed_us << " "
                << base64_encode(text) << "\n" << std::flush;
      free_seq_ids_.push_back(active.seq_id);
      active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(i));
    }
  }

  void fail_active_requests(const std::string & message) {
    llama_memory_t memory = llama_get_memory(ctx_.get());
    for (ActiveRequest & active : active_) {
      write_error(active.request.request_id, message);
      llama_memory_seq_rm(memory, active.seq_id, -1, -1);
      slot_cached_prompt_tokens_[static_cast<size_t>(active.seq_id)].clear();
      free_seq_ids_.push_back(active.seq_id);
    }
    active_.clear();
  }

  Options options_;
  ModelPtr model_;
  ContextPtr ctx_;
  const llama_vocab * vocab_ = nullptr;
  llama_batch batch_{};
  int32_t batch_capacity_ = 0;
  std::deque<Request> pending_;
  std::vector<ActiveRequest> active_;
  std::deque<llama_seq_id> free_seq_ids_;
  std::vector<OutputRef> output_refs_;
  std::vector<std::vector<llama_token>> slot_cached_prompt_tokens_;
};

Request parse_generate_request(const std::vector<std::string> & parts) {
  if (parts.size() != 6) {
    throw std::runtime_error("GENERATE requires: request_id max_tokens temperature top_p prompt_base64");
  }
  Request request;
  request.request_id = parts[1];
  request.max_tokens = parse_i32(parts[2], "max_tokens");
  request.temperature = parse_f32(parts[3], "temperature");
  request.top_p = parse_f32(parts[4], "top_p");
  request.prompt = base64_decode(parts[5]);
  return request;
}

void write_error(const std::string & request_id, const std::string & message) {
  std::cout << "ERR " << request_id << " " << base64_encode(message) << "\n" << std::flush;
}

}  // namespace

int main(int argc, char ** argv) {
  try {
    const Options options = parse_options(argc, argv);
    NativeSession session(options);
    std::cout << "READY gpu_offload=" << (session.supports_gpu_offload() ? "1" : "0")
              << "\n" << std::flush;

    session.run_loop();
    return 0;
  } catch (const std::exception & exc) {
    std::cerr << "gguf_core_cpp_worker: " << exc.what() << "\n";
    return 1;
  }
}
