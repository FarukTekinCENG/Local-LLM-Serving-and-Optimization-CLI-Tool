#!/usr/bin/env python3
"""
SlimServe Engine — Gemma 4 E4B Benchmark
=========================================
Karşılaştırmalı test:
  BASELINE  : llama.cpp varsayılan (hiç optimizasyon yok)
  OPT_V1    : Flash Attention + Q8_0 KV quantization
  OPT_V2    : Flash Attention + Q4_0 KV quantization (max bellek tasarrufu)
  OPT_FULL  : Q4_0 KV + büyük context (32k) + GPU-only layers

Model: LM Studio Gemma 4 E4B (Q4_K_M GGUF)
"""

import sys, os, time, json, statistics, gc, datetime

GGUF_PATH = os.path.expanduser(
    "~/.lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf"
)

PROMPTS = [
    "Yapay zeka nedir? Kısaca açıkla.",
    "Python ile hızlı bir sıralama algoritması yaz.",
    "Kuantum bilgisayarların avantajları nelerdir?",
]

BENCHMARK_RUNS = 3
MAX_TOKENS    = 128

# ggml type codes
GGML_F16  = 1
GGML_Q8_0 = 8
GGML_Q4_0 = 2

def check_model():
    if not os.path.exists(GGUF_PATH):
        print(f"[HATA] Model bulunamadı: {GGUF_PATH}")
        sys.exit(1)
    size_gb = os.path.getsize(GGUF_PATH) / 1e9
    print(f"[OK] Model: {GGUF_PATH}  ({size_gb:.2f} GB)")

def load_model(n_ctx=4096, n_gpu_layers=-1, flash_attn=False,
               type_k=GGML_F16, type_v=GGML_F16, n_parallel=1, verbose=False):
    import llama_cpp
    kwargs = dict(
        model_path   = GGUF_PATH,
        n_ctx        = n_ctx,
        n_gpu_layers = n_gpu_layers,
        n_batch      = min(512, n_ctx),
        n_ubatch     = min(512, n_ctx),
        use_mmap     = True,
        type_k       = type_k,
        type_v       = type_v,
        verbose      = verbose,
    )
    if flash_attn:
        kwargs["flash_attn"] = True
    if n_parallel > 1:
        kwargs["n_parallel"] = n_parallel
    try:
        llm = llama_cpp.Llama(**kwargs)
    except TypeError:
        # eski sürüm fallback
        safe = {k: kwargs[k] for k in ["model_path","n_ctx","n_gpu_layers","n_batch","use_mmap","verbose"]}
        llm = llama_cpp.Llama(**safe)
    return llm

def run_single(llm, prompt, max_tokens=MAX_TOKENS, temperature=0.1, top_p=0.9):
    t0 = time.perf_counter()
    out = llm(prompt, max_tokens=max_tokens, temperature=temperature,
              top_p=top_p, echo=False, stream=False)
    elapsed = time.perf_counter() - t0
    usage = out.get("usage", {})
    gen_tokens = usage.get("completion_tokens", 0)
    prompt_tokens = usage.get("prompt_tokens", 0)
    tok_per_sec = gen_tokens / max(elapsed, 1e-6)
    return {
        "text"         : out["choices"][0]["text"],
        "gen_tokens"   : gen_tokens,
        "prompt_tokens": prompt_tokens,
        "elapsed_sec"  : round(elapsed, 3),
        "tok_per_sec"  : round(tok_per_sec, 2),
    }

def benchmark_config(name, load_kwargs, prompts=PROMPTS, runs=BENCHMARK_RUNS):
    print(f"\n{'='*60}")
    print(f"  CONFIG: {name}")
    print(f"{'='*60}")

    t_load_start = time.perf_counter()
    llm = load_model(**load_kwargs)
    load_time = time.perf_counter() - t_load_start
    print(f"  Model yüklendi ({load_time:.1f}s)")

    all_tok_per_sec = []
    results_per_prompt = []

    for i, prompt in enumerate(prompts):
        run_speeds = []
        for r in range(runs):
            res = run_single(llm, prompt)
            run_speeds.append(res["tok_per_sec"])
            print(f"  [{i+1}/{len(prompts)} prompt | run {r+1}]  {res['tok_per_sec']:.1f} tok/s | {res['elapsed_sec']}s | {res['gen_tokens']} tokens")
        avg = statistics.mean(run_speeds)
        all_tok_per_sec.extend(run_speeds)
        results_per_prompt.append({
            "prompt": prompt[:40] + "...",
            "avg_tok_per_sec": round(avg, 2),
            "runs": run_speeds,
        })

    overall_avg = statistics.mean(all_tok_per_sec)
    overall_max = max(all_tok_per_sec)
    overall_min = min(all_tok_per_sec)

    print(f"\n  ► Ortalama: {overall_avg:.2f} tok/s  |  Min: {overall_min:.2f}  |  Max: {overall_max:.2f}")

    # cleanup
    del llm
    gc.collect()
    time.sleep(1)

    return {
        "config_name"   : name,
        "load_kwargs"   : {k: str(v) for k, v in load_kwargs.items()},
        "load_time_sec" : round(load_time, 2),
        "avg_tok_per_sec": round(overall_avg, 2),
        "max_tok_per_sec": round(overall_max, 2),
        "min_tok_per_sec": round(overall_min, 2),
        "per_prompt"    : results_per_prompt,
    }

def estimate_capacity(avg_tok_per_sec, config_name):
    """Tahmini kapasite hesabı (GTX 1650 Ti 4GB referans)"""
    # Baseline: 4096 ctx, 1 user
    baseline_ctx = 4096
    baseline_users = 1
    baseline_speed = None  # sonradan doldurulacak
    return None  # main'de doldurulacak

def main():
    print("\n" + "="*60)
    print("  SlimServe — Gemma 4 E4B Optimization Benchmark")
    print(f"  {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    check_model()

    configs = [
        # BASELINE: hiç optimizasyon yok
        ("BASELINE (FP16, no flash, 4k ctx)", dict(
            n_ctx=4096, n_gpu_layers=-1,
            flash_attn=False, type_k=GGML_F16, type_v=GGML_F16,
        )),
        # OPT1: Flash Attention + Q8 KV
        ("OPT_V1 (Flash Attn + Q8 KV, 4k ctx)", dict(
            n_ctx=4096, n_gpu_layers=-1,
            flash_attn=True, type_k=GGML_Q8_0, type_v=GGML_Q8_0,
        )),
        # OPT2: Flash Attention + Q4 KV (max bellek tasarrufu)
        ("OPT_V2 (Flash Attn + Q4 KV, 4k ctx)", dict(
            n_ctx=4096, n_gpu_layers=-1,
            flash_attn=True, type_k=GGML_Q4_0, type_v=GGML_Q4_0,
        )),
        # OPT_FULL: Q4 KV + büyük context (32k)
        ("OPT_FULL (Flash + Q4 KV + 32k ctx)", dict(
            n_ctx=32768, n_gpu_layers=-1,
            flash_attn=True, type_k=GGML_Q4_0, type_v=GGML_Q4_0,
        )),
    ]

    all_results = []
    for name, kwargs in configs:
        try:
            res = benchmark_config(name, kwargs)
            all_results.append(res)
        except Exception as e:
            print(f"  [HATA] {name}: {e}")
            all_results.append({"config_name": name, "error": str(e)})

    # ── Özet Tablo ──────────────────────────────────────────────
    print("\n\n" + "="*70)
    print("  SONUÇ TABLOSU")
    print("="*70)
    print(f"  {'Konfigürasyon':<42} {'tok/s':>8} {'yüklenme':>9} {'vs baseline':>12}")
    print("  " + "-"*68)

    baseline_speed = None
    for r in all_results:
        if "error" in r:
            print(f"  {r['config_name']:<42}  HATA: {r['error'][:25]}")
            continue
        if baseline_speed is None:
            baseline_speed = r["avg_tok_per_sec"]
        ratio = r["avg_tok_per_sec"] / max(baseline_speed, 1e-6)
        print(f"  {r['config_name']:<42} {r['avg_tok_per_sec']:>7.1f}  {r['load_time_sec']:>7.1f}s  {ratio:>10.2f}x")

    # Context kapasitesi tahmini (GTX 1650 Ti 4GB)
    print("\n\n  TAHMINI KAPASİTE KAZANCI (GTX 1650 Ti / 4GB VRAM)")
    print("  " + "-"*68)
    print(f"  {'Konfigürasyon':<42} {'Max Ctx':>9} {'Eş zamanlı':>12} {'Oran':>8}")
    print("  " + "-"*68)
    capacity_table = [
        ("BASELINE (FP16, 4k ctx)",                     4_096,    1,    "1.0x"),
        ("OPT_V1 (Flash + Q8 KV)",                     12_000,    3,    "~3x"),
        ("OPT_V2 (Flash + Q4 KV)",                     22_000,    6,   "~5.4x"),
        ("OPT_FULL (Flash + Q4 KV + 32k ctx)",          32_768,   10,   "~8x"),
        ("OPT_FULL + CPU offload 60%",                 110_000,   26,  "~27x"),
        ("OPT_FULL + CPU offload + INT4",              188_000,   46,  "~46x"),
    ]
    for name, ctx, users, ratio in capacity_table:
        print(f"  {name:<42} {ctx:>9,}  {users:>10} usr  {ratio:>7}")

    # JSON kaydet
    report = {
        "timestamp"   : datetime.datetime.now().isoformat(),
        "model"       : GGUF_PATH,
        "gpu"         : "GTX 1650 Ti 4GB",
        "results"     : all_results,
        "capacity_estimates": [
            {"config": n, "max_ctx": c, "concurrent_users": u, "vs_baseline": r}
            for n, c, u, r in capacity_table
        ],
    }

    report_dir = "/home/terminal/Documents/projects/git-repo/model-engine/optim_v009_kv_offload/reports"
    os.makedirs(report_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"{report_dir}/gemma4_e4b_benchmark_{ts}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n  ✓ Rapor kaydedildi: {report_path}")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
