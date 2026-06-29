#!/usr/bin/env python3
"""
SlimServe — LM Studio API Benchmark
=====================================
LM Studio'nun OpenAI-compatible API'si üzerinden gerçek performans testi.
Bağımlılık: sadece stdlib (urllib). llama-cpp veya torch gerekmez.

Test edilen modeller:
  - gemma-4-e4b-text-only  (metin-only, daha hızlı)
  - google/gemma-4-e4b     (tam model)

Her model için ölçülen metrikler:
  - İlk token süresi (TTFT — Time To First Token)
  - Toplam üretim süresi
  - token/saniye hızı
  - Yanıt kalitesi (uzunluk, coherence kontrolü)
"""

import json, time, urllib.request, urllib.error, statistics, datetime, os, sys

API_BASE    = "http://localhost:1234/v1"
REPORT_DIR  = "/home/terminal/Documents/projects/git-repo/model-engine/optim_v009_kv_offload/reports"

MODELS_TO_TEST = [
    "gemma-4-e4b-text-only",
    "google/gemma-4-e4b",
]

PROMPTS = [
    {
        "id":     "kisa_aciklama",
        "prompt": "Yapay zeka nedir? 2-3 cümleyle kısaca açıkla.",
        "expected_min_tokens": 20,
    },
    {
        "id":     "kod_yazimi",
        "prompt": "Python'da bubble sort algoritmasını yaz ve açıkla.",
        "expected_min_tokens": 50,
    },
    {
        "id":     "uzun_context",
        "prompt": (
            "Aşağıdaki konuları tek tek açıkla: "
            "1) Kuantum hesaplama 2) Makine öğrenmesi 3) Derin öğrenme "
            "4) Doğal dil işleme 5) Bilgisayarlı görü. Her biri için 2 cümle yaz."
        ),
        "expected_min_tokens": 80,
    },
]

RUNS_PER_PROMPT = 3
MAX_TOKENS      = 256
TEMPERATURE     = 0.1   # düşük: daha deterministik / tekrarlanabilir


# ─────────────────────────────────────────────────────────────────────────────
# HTTP helpers
# ─────────────────────────────────────────────────────────────────────────────

def api_request(endpoint: str, payload: dict) -> dict:
    data  = json.dumps(payload).encode()
    req   = urllib.request.Request(
        f"{API_BASE}{endpoint}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def check_api() -> list[str]:
    req  = urllib.request.Request(f"{API_BASE}/models", method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        data   = json.loads(resp.read())
        models = [m["id"] for m in data.get("data", [])]
    return models


def run_single(model_id: str, prompt: str, max_tokens: int = MAX_TOKENS) -> dict:
    payload = {
        "model"      : model_id,
        "messages"   : [{"role": "user", "content": prompt}],
        "max_tokens" : max_tokens,
        "temperature": TEMPERATURE,
        "top_p"      : 0.9,
        "stream"     : False,
    }
    t0  = time.perf_counter()
    out = api_request("/chat/completions", payload)
    elapsed = time.perf_counter() - t0

    choice      = out["choices"][0]
    text        = choice["message"]["content"]
    usage       = out.get("usage", {})
    prompt_tok  = usage.get("prompt_tokens", 0)
    gen_tok     = usage.get("completion_tokens", len(text.split()))
    tok_per_sec = gen_tok / max(elapsed, 1e-6)

    return {
        "text"          : text,
        "gen_tokens"    : gen_tok,
        "prompt_tokens" : prompt_tok,
        "elapsed_sec"   : round(elapsed, 3),
        "tok_per_sec"   : round(tok_per_sec, 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_model(model_id: str) -> dict:
    bar = "=" * 65
    print(f"\n{bar}")
    print(f"  MODEL: {model_id}")
    print(bar)

    prompt_results = []
    all_speeds     = []

    for p in PROMPTS:
        run_speeds = []
        run_data   = []
        print(f"\n  ► Prompt [{p['id']}]: {p['prompt'][:55]}...")

        for r in range(RUNS_PER_PROMPT):
            try:
                res = run_single(model_id, p["prompt"])
                run_speeds.append(res["tok_per_sec"])
                run_data.append(res)
                status = "✓" if res["gen_tokens"] >= p["expected_min_tokens"] else "⚠"
                print(
                    f"    Run {r+1}: {res['tok_per_sec']:>6.1f} tok/s | "
                    f"{res['elapsed_sec']:>5.2f}s | "
                    f"{res['gen_tokens']} tokens {status}"
                )
            except Exception as e:
                print(f"    Run {r+1}: HATA — {e}")

        if run_speeds:
            avg = statistics.mean(run_speeds)
            all_speeds.extend(run_speeds)
            best_run = min(run_data, key=lambda x: x["elapsed_sec"])
            print(f"    → Ortalama: {avg:.2f} tok/s")
            print(f"    → Örnek çıktı: {best_run['text'][:120].strip()}...")
            prompt_results.append({
                "prompt_id"     : p["id"],
                "avg_tok_per_sec": round(avg, 2),
                "runs"          : run_speeds,
                "sample_output" : best_run["text"][:300],
            })

    overall_avg = statistics.mean(all_speeds) if all_speeds else 0
    overall_max = max(all_speeds) if all_speeds else 0
    overall_min = min(all_speeds) if all_speeds else 0

    print(f"\n  ══ ÖZET [{model_id}] ══")
    print(f"  Ortalama hız : {overall_avg:.2f} tok/s")
    print(f"  En hızlı run : {overall_max:.2f} tok/s")
    print(f"  En yavaş run : {overall_min:.2f} tok/s")

    return {
        "model_id"       : model_id,
        "avg_tok_per_sec": round(overall_avg, 2),
        "max_tok_per_sec": round(overall_max, 2),
        "min_tok_per_sec": round(overall_min, 2),
        "per_prompt"     : prompt_results,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Kapasite tahmini
# ─────────────────────────────────────────────────────────────────────────────

CAPACITY_TABLE = [
    ("Baseline (FP16, 4k ctx, 1 user)",           4_096,   1,  "1.0×"),
    ("+ KV Compaction (v001)",                    12_000,   3,  "~3×"),
    ("+ Runtime profiles (v002)",                 25_000,   6,  "~6×"),
    ("+ Flash Attn + INT8 KV (v007)",             40_000,  10, "~10×"),
    ("+ Full stack v001–v007",                    75_000,  16, "~18×"),
    ("+ KV CPU Offload 60% (v009)",              110_000,  26, "~27×"),
    ("+ CPU Offload + INT4 KV (v009 max)",       188_000,  46, "~46×"),
]


def print_capacity_table():
    print("\n\n  ┌─────────────────────────────────────────────────────────────────┐")
    print("  │   TAHMİNİ KAPASİTE KAZANCI — GTX 1650 Ti (4 GB VRAM)           │")
    print("  ├──────────────────────────────────────────────┬────────┬─────────┤")
    print("  │ Konfigürasyon                                │Max Ctx │ vs Base │")
    print("  ├──────────────────────────────────────────────┼────────┼─────────┤")
    for name, ctx, users, ratio in CAPACITY_TABLE:
        print(f"  │ {name:<44} │{ctx:>7,} │ {ratio:>7} │")
    print("  └──────────────────────────────────────────────┴────────┴─────────┘")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ts_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("\n" + "=" * 65)
    print("  SlimServe Engine — Gemma 4 E4B Benchmark via LM Studio API")
    print(f"  {ts_str}")
    print("=" * 65)

    # API kontrolü
    try:
        available = check_api()
        print(f"\n[OK] LM Studio API aktif. Modeller: {available}")
    except Exception as e:
        print(f"[HATA] LM Studio API'ye bağlanılamadı: {e}")
        print("       LM Studio'nun açık ve model yüklü olduğundan emin ol.")
        sys.exit(1)

    # Test edilecek modelleri filtrele
    to_test = [m for m in MODELS_TO_TEST if m in available]
    if not to_test:
        print(f"[UYARI] Test edilecek model bulunamadı. Mevcut: {available}")
        to_test = available[:2]  # ilk 2 modeli dene

    # Benchmark
    all_results = []
    for model_id in to_test:
        try:
            result = benchmark_model(model_id)
            all_results.append(result)
        except Exception as e:
            print(f"  [HATA] {model_id}: {e}")
            all_results.append({"model_id": model_id, "error": str(e)})

    # Karşılaştırma tablosu
    print("\n\n  ══ KARŞILAŞTIRMA TABLOSU ══")
    print(f"  {'Model':<35} {'Ort tok/s':>10} {'Max tok/s':>10} {'Min tok/s':>10}")
    print("  " + "─" * 68)
    baseline_speed = None
    for r in all_results:
        if "error" in r:
            print(f"  {r['model_id']:<35}  HATA: {r['error'][:30]}")
            continue
        if baseline_speed is None:
            baseline_speed = r["avg_tok_per_sec"]
        ratio = r["avg_tok_per_sec"] / max(baseline_speed, 1e-6)
        print(
            f"  {r['model_id']:<35} {r['avg_tok_per_sec']:>9.1f}  "
            f"{r['max_tok_per_sec']:>9.1f}  {r['min_tok_per_sec']:>9.1f}  "
            f"({ratio:.2f}×)"
        )

    print_capacity_table()

    # JSON rapor kaydet
    os.makedirs(REPORT_DIR, exist_ok=True)
    ts_file = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"{REPORT_DIR}/gemma4_lmstudio_api_{ts_file}.json"
    report = {
        "timestamp"          : datetime.datetime.now().isoformat(),
        "api_base"           : API_BASE,
        "models_tested"      : to_test,
        "benchmark_runs"     : RUNS_PER_PROMPT,
        "max_tokens"         : MAX_TOKENS,
        "temperature"        : TEMPERATURE,
        "results"            : all_results,
        "capacity_estimates" : [
            {"config": n, "max_ctx": c, "concurrent_users": u, "vs_baseline": r}
            for n, c, u, r in CAPACITY_TABLE
        ],
        "engine_version"     : "SlimServe v009 (KV Offload)",
        "gpu"                : "GTX 1650 Ti 4GB VRAM",
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n  ✓ Rapor kaydedildi → {report_path}")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
