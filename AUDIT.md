# Model Engine Audit

Audit tarihi: 2026-07-01, workspace context: `/home/terminal/Documents/projects/git-repo/model-engine`.

## Hedef Durumu

Net cevap: **Hedefe henuz ulasmadik.** Proje ciddi bir optimizasyon basarisi icin gerekli altyapiya yaklasti, fakat hedefin kendisi olan "C++ engine model inference hot path'ine giriyor ve olculebilir performans/kapasite kazanci uretiyor" iddiasi henuz canli model benchmark'i ile kanitlanmadi.

Bugunku durum:

| Alan | Durum | Kanit | Hedefe etkisi |
| --- | --- | --- | --- |
| Product CLI / benchmark yuzeyi | Hazir | `model_engine` CLI, benchmark matrix, raporlar, presetler | Benchmark uretmek icin yeterli |
| GGUF / `llama-server` runtime optimizasyonu | Kanitli pratik kazanc var | `tests/run010`: total potential ~2x | Fayda var, ama C++ engine kaynakli degil |
| Native C++ core build/smoke | Hazir | v003/v004 smoke OK | C++ engine calisiyor |
| Native-HF correctness | Kritik bug kapatildi, daha fazla canli kanit gerekiyor | old-slot active index fix, score-driven drop testleri | HF path'te gercek test icin hazir |
| Native C++ inference katkisi | Kismen kanitlandi, hedefe yetmiyor | `tests/run014`: native bridge aktif, ama compaction event yok | Ana hedef icin halen eksik |
| GGUF native KV kontrolu | Yok | `llama_server` path external process/flags | Ana hedefin buyuk kismina henuz uzak |
| Quality/perf birlikte kanit | Eksik | v005 ayri smoke; benchmark'a bagli degil | Optimizasyon iddiasini sinirlar |

Bu yuzden proje su anda **"iyi ayarlanmis runtime launcher + native HF bridge altyapisi"** seviyesinde. Hedeflenen seviye ise **"C++ engine'in gercek KV/cache/scheduler kararlarini inference runtime'inda uygulatip ayni ayarlardaki baseline'a karsi olculebilir kazanc uretmesi"**.

## Hedefe Uzaklik

Hedefi "ciddi optimizasyon basarisi" olarak tanimliyoruz. Bu hedefe varmak icin gecilmesi gereken somut adimlar:

| Adim | Durum | Amac | Bitti sayilma kriteri |
| --- | --- | --- | --- |
| M0: Native correctness temeli | Tamamlandi | C++ compaction'in HF cache slotlarini dogru secmesi | v003/v004 smoke, non-contiguous active-index ve score-driven drop testleri OK |
| M1: Native-HF canli smoke | Kismen tamam | Kucuk HF modelde native bridge'in gercek `past_key_values` uzerinde calismasi | `engine-native-cpp` native active session ve native compaction event kaydeder |
| M2: Native-HF perf/quality matrix | Basladi, eksik | C++ policy'nin Python policy ve direct HF baseline'a karsi etkisini olcmek | tok/s, latency, active KV ratio, native dropped tokens, quality mini-suite raporu |
| M3: Repeatable benchmark standardi | Kismen, ilerledi | Sonuclari yanlis yorumlanamaz hale getirmek | manifest model fingerprint, dependency versions, GPU probe, feature coverage, launch args, peak VRAM icerir |
| M4: GGUF native integration karari | Eksik | Asil kullanici path'inde C++ engine'i gercek KV boundary'ye sokmak | llama.cpp patch/custom server/prototype karari ve ilk POC |
| M5: Same-settings gain | Eksik | Engine-owned native gain'i runtime recipe gain'den ayirmak | same-runtime provider baseline'a karsi >1.05x tok/s veya anlamli capacity/VRAM win |
| M6: Production hardening | Eksik | Kazanci guvenle tekrar etmek | 5-10 run, quality gate pass, OOM/capacity senaryolari, dashboard/CSV/NDJSON kaniti |

En kisa anlamli basari yolu:

1. M1'i tamamla: HF native path'te gercek modelle native compaction event al.
2. M2'yi tamamla: `hf-native-unoptimized` / `engine-python-policy` / `engine-native-cpp` matrisini kaliteyle birlikte raporla.
3. M5'e odaklan: ayni ayarlardaki baseline'a karsi engine-owned kazanc yoksa C++ engine'in nereye etki edecegini yeniden daralt.
4. M4'u baslat: GGUF tarafinda sadece flags orchestration ile hedefe varilmayacagi icin `llama.cpp` native KV entegrasyonu icin POC yap.

Durmadan calismamak icin stop/go kurali:

- Native-HF benchmark'ta native compaction event yoksa performans sonucunu dikkate alma.
- Native-HF kalite bozuluyorsa hiz sonucunu basari sayma.
- Same-settings baseline'a karsi kazanc yoksa "runtime recipe gain" ile "C++ engine gain" ayrimini raporda acik tut.
- GGUF path'te `native_cpp_policy_core_controls_real_kv=false` iken C++ engine performans kazanci iddiasi yapma.

## Execution Checklist

Bu checklist proje hedefine gitmek icin uygulanacak is sirasi. Her madde bir rapor veya test ciktisi uretmeden tamamlanmis sayilmaz.

### Step 1: HF ortam ve model hazirligi

Amac: Native C++ engine'in gercek bir HF model uzerinde test edilebilecegi minimum ortam.

Gerekenler:

- `torch`, `transformers`, `huggingface_hub` aktif `./venv` icinde gorunmeli.
- Kucuk HF-format model path'i veya Hub model id'si belirlenmeli.
- Bu proje icin pratik hedef GPU-only; native benchmark esasen `--device cuda` ile kosulmali.
- Gemma4 E4B uzerinde C++ native katkisi olculecekse GGUF degil HF-format Gemma4 model gerekir. Mevcut `gemma-4-E4B-it-Q4_K_M.gguf` dosyasi C++ native bridge katkisini degil, `llama.cpp` runtime profilini olcer.

Bitti kriteri:

```bash
./venv/bin/python -c "import torch, transformers, huggingface_hub; print('hf-stack-ok')"
```

GPU-only prensibi icin ek kontrol:

```bash
./venv/bin/python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

### Step 2: Native-HF compaction smoke

Amac: C++ engine'in sadece build olmadigini, gercek HF `past_key_values` uzerinde compaction event urettigini kanitlamak.

Komut:

```bash
./venv/bin/python -m model_engine native-benchmark \
  --model /path/to/huggingface-model \
  --device cuda \
  --runs 1 \
  --context-window 256 \
  --max-new-tokens 96 \
  --prompt-repeat 16 \
  --kv-min-context-len 64 \
  --kv-compaction-interval 4 \
  --kv-compaction-threshold 0.02 \
  --kv-max-dead-ratio 0.3 \
  --kv-recent-window 16 \
  --kv-prefix-protect 8 \
  --native-anchor-stride 32 \
  --native-attention-scores \
  --require-native-compaction
```

Bitti kriteri:

- Komut exit code `0` donmeli.
- Rapor `engine-native-cpp` icin `native_core_available=true` gostermeli.
- `native_compaction_events > 0` olmali.
- `native_tokens_dropped > 0` olmali.

Bugunku son durum:

- `tests/run014` ile native bridge'in gercekten yuklendigi ve HF runtime icinde calistigi kanitlandi:
  - `native_core_enabled=true`
  - `native_core_available=true`
  - `native_core_controls_real_kv=true`
  - `native_active_sessions=1`
- Ama `native_compaction_events=0`, `native_tokens_dropped=0`.
- Yani M1 henuz tamam degil; bridge aktif, fakat compaction behavior'u benchmarkta tetiklenmedi.

### Step 3: Native-HF performance matrix

Amac: C++ engine'in faydasini ayirmak.

Karsilastirilacak runner'lar:

- `hf-native-unoptimized`
- `engine-python-policy`
- `engine-native-cpp`

Olculecek metrikler:

- aggregate tok/s
- p95 latency
- active KV ratio
- native compaction count
- native dropped tokens
- output length
- quality mini-suite sonucu

Bitti kriteri:

- `tests/runNNN/summary.md` icinde "Engine Runtime Evidence" tablosu dolu olmali.
- `engine-native-cpp` en azindan `engine-python-policy` ile parity gostermeli.
- Native C++ path kalite gate'i gecmeli.

Durum notu:

- Benchmark manifest artik Python/package metadata, GPU probe ve local model fingerprint bilgisi yaziyor.
- Markdown summary kisa "Environment Evidence" bolumu uretiyor.
- Peak VRAM ve quality gate henuz tam baglanmadi.

### Step 4: Quality gate'i benchmark'a baglama

Amac: Hiz kazanimi kalite bozulmasi pahasina gelmesin.

Yapilacaklar:

- Benchmark spec'e `quality_suite` alani ekle.
- Basit exact-match QA, deterministic format prompt'u ve output diff ekle.
- `native-benchmark` sonucunda quality summary yaz.

Bitti kriteri:

- Perf raporu quality pass/fail olmadan basari sayilmaz.
- Quality fail olursa speedup raporda "invalid for claim" olarak isaretlenir.

### Step 5: Same-settings gain karari

Amac: Engine-owned kazanci runtime recipe gain'den ayirmak.

Bitti kriteri:

- HF path'te direct HF baseline, Python policy ve native C++ policy ayni generation ayarlariyla kosulur.
- `engine-native-cpp` ayni ayarlarda net kazanc uretmiyorsa yeni C++ optimizasyon hedefi secilir:
  - daha dusuk Python overhead,
  - daha iyi KV eviction,
  - offload/prefetch,
  - scheduler.

### Step 6: GGUF native integration POC

Amac: Asil pratik path olan GGUF tarafinda C++ engine'in gercek KV boundary'ye inmesi.

Yapilacaklar:

- `llama.cpp` KV cache defrag/remap/hook imkanlari incelenir.
- External `llama-server` orchestration disinda custom linked backend veya patch POC secilir.
- Feature coverage `native_cpp_policy_core_controls_real_kv=true` olana kadar GGUF C++ engine gain iddiasi yapilmaz.

Bitti kriteri:

- Same-runtime direct `llama-server` baseline'a karsi >1.05x tok/s veya anlamli VRAM/capacity win.
- OOM olan bir long-context senaryoda engine path tamamlar, baseline tamamlayamaz veya daha dusuk context'te kalir.

## Yonetici ozeti

Bu proje su anda iki farkli seyi ayni anda yapiyor:

1. **Urunlesmis benchmark/CLI yuzeyi**: `model_engine/` altinda preset, model katalogu, benchmark matrix, raporlama ve serve/generate komutlari var.
2. **Arastirma/donmus optimizasyon katmanlari**: `optim_v001` - `optim_v011` dizinleri KV compaction, runtime profile, C++ core, HF bridge, quality guard, GGUF/llama.cpp adapter, serving, offload ve benchmark deneylerini donduruyor.

En kritik sonuc:

- C++ engine **build ediliyor ve smoke testlerden geciyor**.
- C++ engine **HF path'e opsiyonel native bridge olarak baglanmis**.
- C++ engine **GGUF / LM Studio / `llama-server` canli path'inde gercek KV tensorlarini kontrol etmiyor**.
- Mevcut en guclu benchmark sonucu olan `tests/run010`, C++ engine'in inference hot path faydasini degil, `llama.cpp` runtime stack seciminin faydasini olcuyor.
- `run010` icinde engine ile ayni runtime bayraklariyla calisan direkt `llama-server` baseline'i neredeyse birebir ayni: `0.993x` - `1.004x`. Bu iyi bir dogruluk sinyali, ama native C++ kaynakli hizlanma kaniti degil.
- HF native bridge tarafindaki en kritik correctness riski kapatildi: compaction sonrasi `active_indices` artik eski KV cache slotlarina gore donduruluyor ve non-contiguous fixture ile test ediliyor.
- Native C++ policy artik opsiyonel token importance / attention score alabiliyor; bu, "oldest eligible" politikasindan daha anlamli compaction secimine gecis icin ilk gercek adim.

Kisa cevap:

> C++ engine su anda "calisiyor mu?" Evet, build/smoke seviyesinde calisiyor.
>
> Test edildi mi? Evet, ama agirlikli olarak unit/smoke, bridge correctness ve metadata/policy testleriyle. Canli model, kalite, VRAM ve throughput faydasi henuz yeterince test edilmedi.
>
> Faydasini gorduk mu? GGUF canli sonuclarda gordugumuz fayda `llama.cpp` runtime ayarlarindan geliyor. HF native path'te bridge'in inference icine girdigini gorduk (`run014`), fakat native compaction event olmadigi icin C++ KV policy faydasini henuz gormedik.

## Kanit ve dogrulama

Bu audit sirasinda calistirilan komutlar:

| Komut | Sonuc |
| --- | --- |
| `./venv/bin/python -m unittest tests/test_product_surface.py` | 28 test, OK |
| `python3 -m model_engine inspect --json` | OK, optimization inventory ve presetler listelendi |
| `python3 -m model_engine native-smoke --no-build` | OK |
| `bash optim_v003_cpp_core/tests/smoke.sh` | OK, C++ core build/test |
| `python3 -m model_engine native-smoke` | OK, v004 bridge build/probe/ctypes smoke |
| `python3 optim_v002_runtime_profiles/tests/smoke_stdlib.py` | OK |
| `bash optim_v005_quality_guard/tests/smoke.sh` | PASS, fakat torch/transformers yok oldugu icin lightweight policy smoke |
| `bash optim_v009_kv_offload/tests/smoke.sh` | PASS |

Kullanicinin kendi `./venv` GPU ortami icin dogrulanan durum:

```text
torch=True
transformers=True
huggingface_hub=True
cuda_available=True
device=NVIDIA GeForce GTX 1650 Ti
```

Bu nedenle canli HF native benchmark artik kosulabildi ve `tests/run014` uretildi. GGUF dosyalari mevcut, fakat GGUF path'i native C++ KV core'u calistirmadigi icin Gemma4 sonucunda gordugumuz kazanc runtime-profile testi sayilir.

## Mimari

### Ana yuzey: `model_engine/`

`model_engine` root CLI ve benchmark yuzeyi. `pyproject.toml` bunu `model-engine = "model_engine.cli:main"` olarak expose ediyor.

Baslica moduller:

- `model_engine/cli.py`: CLI komutlari.
  - `inspect`
  - `native-smoke`
  - `native-benchmark`
  - `generate`
  - `install`
  - `serve`
  - `config`
  - `compare`
  - `benchmark`
  - `benchmark-matrix`
- `model_engine/generic_benchmark.py`: Parametrik benchmark spec runner. Engine, raw llama-server, LM Studio/OpenAI-compatible API ve HF native runner'lari calistiriyor.
- `model_engine/runners.py`: Daha eski/kompakt benchmark runner abstraction'i.
- `model_engine/presets.py`: Preset ve runtime profile secimi.
- `model_engine/model_registry.py`: Model katalogu, GGUF install/cache, Continue/OpenAI config uretimi.
- `model_engine/reporting.py`: JSON, CSV, NDJSON, Markdown, dashboard ve Vega-Lite ciktilari.
- `model_engine/bootstrap.py`: Donmus versiyon dizinlerini `sys.path` uzerinden runtime'a ekliyor:
  - `optim_v006_model_source`
  - `optim_v002_runtime_profiles`
  - `optim_v004_hf_bridge`

Bu tasarim pratik olarak calisiyor, fakat uzun vadede mimari borc olusturuyor: root package, eski freeze dizinlerindeki modulleri runtime dependency gibi kullaniyor. Bu iyi bir gecis yolu, ama kalici urun mimarisi icin `slimserve` ve bridge kodlari root package altina promote edilmeli.

### Engine runtime: `optim_v006_model_source/slimserve`

Canli inference API burada:

- `slimserve.engine.Engine`: Tek giris noktasi.
- `EngineConfig`: Tum backend ve optimizasyon ayarlari.
- `HFAdapter`: HuggingFace path.
- `GGUFAdapter`: `llama-cpp-python` path.
- `LlamaServerAdapter`: CUDA `llama-server` process yonetimi.

Backend secimi:

- `.gguf` path -> `llama_server`
- `ollama://` / `lmstudio://` -> `gguf`
- local HF dir veya HF Hub id -> `hf`

Bugunku urun benchmark'lari agirlikli olarak `llama_server` path'ini kullaniyor.

### Native C++ core: `optim_v003_cpp_core`

Bu katman C++ tarafinda sunlari yapabiliyor:

- session metadata
- absolute RoPE position tracking
- protected prefix/recent/anchor mantigi
- dead candidate secimi
- physical metadata compaction
- KV memory estimate
- round-robin scheduler simulation

Bu bir inference backend degil. Tensor compute yapmiyor. Model layer'larini calistirmiyor. KV tensorlarini kendi basina tasimiyor. Engine policy/scheduler core olarak konumlanmis.

### Native bridge: `optim_v004_hf_bridge`

Bu katman C++ core'u C API ve Python `ctypes` ile expose ediyor:

- `slimserve_c_api.h` / `slimserve_c_api.cpp`
- `slimbridge.core.BridgeSession`
- `slimbridge.hf_adapter.HFSessionBridge`

HF adapter, bridge aktifse native core'dan compaction event ve active index listesi alip `past_key_values` tensorlarini Python tarafinda slice etmeye calisiyor.

### GGUF / llama-server path

`LlamaServerAdapter`, LM Studio'nun local `llama-server` binary'sini veya explicit path'i calistiriyor. Uyguladigi onemli flags:

- `--flash-attn on`
- `--cache-type-k`, `--cache-type-v`
- `--cont-batching`
- `--fit on`
- `--context-shift`
- `--cache-prompt`
- `--cache-reuse`
- `--cache-ram`
- `--kv-unified`
- `--cache-idle-slots`
- `--parallel`
- `GGML_CUDA_FORCE_MMQ=1`

Bu path'te `memory_stats()["feature_coverage"]` acikca sunu soyluyor:

```text
native_cpp_policy_core_controls_real_kv: False
hf_attention_mass_compaction: False
residual_layer_skip: False
```

Yani GGUF path'inde C++ engine policy gercek KV tensorlarina uygulanmiyor.

## Optimizasyon mantigi

Projede birden fazla optimizasyon ailesi var. Bunlarin hepsi ayni olgunlukta degil.

### 1. Runtime profile optimizasyonu

Dosyalar:

- `optim_v002_runtime_profiles/profiles/runtime_profiles.tsv`
- `optim_v002_runtime_profiles/slimprofiles/planner.py`
- `config/engine_presets.json`

Mantik:

- Calisma modu seciliyor: `balanced`, `throughput`, `capacity`.
- Backend seciliyor: `hf` veya `llama_cpp`.
- VRAM budget parametresi ile profile scoring yapiliyor.
- Secilen profile context, parallelism, batch/ubatch, KV type, flash attention, cache reuse, context shift gibi degerleri belirliyor.

Kullanilan yontemler:

- `q4_0` / `q8_0` KV quantization
- flash attention
- continuous batching
- prompt cache reuse
- context shift
- MMQ force
- tuned `batch_size=2048`, `ubatch_size=512`
- p4/p6 parallel serving senaryolari

Bu kisim projenin bugunku en guclu, en olculmus parcasi.

Eksik:

- Profile secimi model agirligi, gercek bos VRAM, GPU modeli, server version ve request shape ile dinamik hesaplanmiyor.
- `vram_mib` scoring icinde cok sinirli kullaniliyor.
- Runtime profile'lar onceki benchmark bilgisini iyi paketliyor, fakat hala statik recipe gibi calisiyor.

### 2. HF attention-mass KV compaction

Dosyalar:

- `optim_v006_model_source/slimserve/compaction.py`
- `optim_v006_model_source/slimserve/adapters/hf_adapter.py`

Mantik:

- Decode sirasinda attention mass EMA tutuluyor.
- Prefix tokenlari ve recent window korunuyor.
- Dusuk attention mass alan tokenlar belirli oran sinirlariyla drop ediliyor.
- HF `past_key_values` tensorlari active index listesine gore slice ediliyor.

Bu, gercek tensor uzerinde calisma potansiyeli olan bir optimizasyon. Ancak sadece HF backend icin.

Eksik:

- Bu path icin repo icinde guclu canli benchmark raporu yok.
- Kalite guard ile entegre benchmark yok.
- Aktif environment'da `torch` ve `transformers` yok, audit sirasinda canli dogrulanamadi.

### 3. Native C++ compaction policy

Dosyalar:

- `optim_v003_cpp_core/cpp/src/slimserve_core.cpp`
- `optim_v004_hf_bridge/cpp/src/slimserve_core.cpp`
- `optim_v004_hf_bridge/slimbridge/core.py`
- `optim_v004_hf_bridge/slimbridge/hf_adapter.py`

Mantik:

- Native core session'in absolute position metadata'sini tutuyor.
- Prefix, recent window ve anchor stride ile korunacak tokenlari belirliyor.
- Eligible tokenlar arasindan dead candidate seciyor.
- Dead ratio threshold asilirsa metadata compact ediyor.
- Bridge active index listesi ile HF tarafinda tensor slice edilmesini hedefliyor.

Onemli ayrim:

- Python HF compaction "attention-mass" temelli.
- Native C++ compaction bugunku haliyle "position/protection/anchor" temelli.

Bu iki policy ayni sey degil. Native core attention score almiyor; dolayisiyla attention-mass algoritmasinin native karsiligi degil.

### 4. Layer skipping

Dosyalar:

- `optim_v006_model_source/slimserve/layer_skip.py`
- `optim_v006_model_source/slimserve/adapters/hf_adapter.py`

Mantik:

- Residual-stability istatistikleri ile bazi middle layer'larin skip edilmesi hedefleniyor.

Mevcut durum:

- Controller var.
- HF generate dongusunde gercek hook/skip uygulamasi yok.
- `should_skip` pratikte inference hot path'e bagli degil.

Bu nedenle bugunku urun path'inde layer skipping hiz kazanci beklenmemeli.

### 5. KV offload

Dosya:

- `optim_v009_kv_offload/slimserve/kv_offload.py`

Mantik:

- Hot KV GPU'da, cold KV CPU RAM'de.
- Eviction/prefetch, INT8/INT4 quantization ve capacity estimate.

Mevcut durum:

- Smoke ve estimator var.
- Root product path'e ve canli HF/GGUF backend'e tam entegre degil.
- `config/engine_presets.json` inventory de `v009` icin `runnable: false` diyor.

## Benchmark degerlendirmesi

### Son kullanici kaniti: `tests/run011` - `tests/run014`

Bu audit sirasinda kullanicinin kendi GPU ortaminda uretilen yeni sonuclar:

| Run | Ne olculdu | Sonuc | Dogru yorum |
| --- | --- | --- | --- |
| `run011` | Gemma4 parity, LM Studio vs engine | engine `24.26 tok/s`, LM Studio `18.22 tok/s`, `1.33x` | Pratik urun kazanci var; native C++ katkisi yok |
| `run012` | Gemma4 default matrix | engine `38.56 tok/s`, `69.06 tok/s`, `80.48 tok/s`; LM Studio'ya karsi `1.24x` - `1.62x` | Runtime recipe guclu; feature coverage'da `native_cpp_policy_core_controls_real_kv=false` |
| `run013` | Gemma4 engine-value matrix | same-runtime direct `llama-server` baseline'a karsi `1.00x` - `1.04x`; unoptimized/original baseline'a karsi `~2.18x` total potential | Kazancin ana kaynagi engine-owned C++ policy degil, iyi `llama.cpp` runtime ayari |
| `run014` | HF native benchmark (`sshleifer/tiny-gpt2`, CUDA) | native bridge aktif; unoptimized HF'ye karsi `4.30x`, Python policy'ye karsi `0.99x`; `native_compaction_events=0` | Native bridge runtime'a girdi, ama fayda compaction'dan gelmedi; esas hizlanma HF generate yerine engine loop farkindan geliyor |
| `run015` | HF native benchmark (`sshleifer/tiny-gpt2`, CUDA, compaction-focused) | native bridge aktif; unoptimized HF'ye karsi `2.46x`, Python policy'ye karsi `1.00x`; `native_compaction_events=0`; `native_session_errors=["native compaction skipped: cache_len=0, event_old_len=801"]` | Native bridge daha ileriye gitti, fakat compaction hizasi ile `past_key_values` uzunluk senkronu hala sorunlu |

Kritik notlar:

- `run013` Gemma4 GPU-only hedefi icin bugunku en guclu urun kaniti.
- `run014` native C++ engine'in gercek HF path'e baglandigini ispat ediyor, fakat compaction tetiklenmedigi icin hedeflenen "native KV policy kazanci"ni henuz ispat etmiyor.
- `run015` ise native bridge'in compaction kararina geldigini, fakat `cache_len` ile native event uzunlugu arasinda senkron problemi kaldigini gosteriyor.
- `run013` icindeki `raw-unoptimized` uzun context baseline OOM olurken engine ve same-runtime raw path tamamlayabildi; burada capacity artisi runtime flag seciminden geliyor.

### Onceki kayitli guclu sinyal: `tests/run010`

`tests/run010/summary.md` ve `OPTIMIZATION_RESULTS.md` icindeki engine-value matrix su resmi veriyor:

| Senaryo | Engine tok/s | Total potential vs original | Same-runtime provider gain |
| --- | ---: | ---: | ---: |
| single 4k p1 | 39.55 | 1.023x | 1.004x |
| 16k p4 | 68.01 | 1.759x | 0.997x |
| 24k p6 | 79.06 | 2.045x | 1.000x |
| 24k p6 no-cache-reuse | 77.62 | 2.007x | 0.993x |

Dogru yorum:

- "Total potential" iyi: tek slot unoptimized baseline'dan p4/p6 tuned serving'e gecince pratikte ~2x toplam kazanc var.
- Same-scenario unoptimized baseline p6'da OOM oluyor; engine capacity pass aliyor.
- Same-runtime direct `llama-server` ile engine yaklasik ayni. Bu, engine'in dogru runtime stack'i paketledigini gosterir; C++ KV policy kaynakli ek kazanc gostermiyor.

### Benchmark metodolojisindeki gucler

- Baseline anlamlari ayrilmis:
  - original unoptimized
  - same-scenario unoptimized
  - same provider settings
  - external LM Studio
- Failure durumlari capacity pass olarak isaretleniyor.
- Raporlar JSON/CSV/NDJSON/Markdown/dashboard olarak uretiliyor.
- Engine ve raw provider ayrimi korunmus.

### Benchmark metodolojisindeki eksikler

1. **C++ native fayda matrisi halen eksik**
   - `native-benchmark` artik canli olarak kosuldu ve `tests/run014` uretildi.
   - Ancak native bridge aktif olmasina ragmen compaction event alinmadi.
   - Bu nedenle "C++ engine inference'a dahil oldu ve KV policy ile boostladi" iddiasi halen kanitlanmis degil.

2. **Output token sayilari her baseline'da ayni degil**
   - `run010` icinde LM Studio baseline bazi senaryolarda engine'den daha az completion token uretmis.
   - Tok/s karsilastirmasi icin bu kabul edilebilir bir sinyal olabilir, ama latency ve kalite karsilastirmasini zayiflatiyor.

3. **Run sayisi az**
   - `rounds=2`. GPU benchmark icin varyans, thermal state, server cold/warm state ve concurrency jitter daha fazla ornek ister.

4. **VRAM/telemetry eksik**
   - `nvidia-smi` snapshot, peak VRAM, server version, model hash, launch args ve feature coverage manifest'e yeterince standart kaydedilmiyor.

5. **Quality guard benchmark'a bagli degil**
   - KV compaction, layer skip, q4/q8 KV gibi ayarlar icin throughput ile birlikte kalite raporu zorunlu degil.

6. **Ablation matrisi eksik**
   - Flash attention, KV quant, context shift, prompt cache, unified KV, batch/ubatch, fit target tek tek ac/kapa matrisiyle olculmeli.

## C++ engine durumu

### Calisiyor mu?

Evet, build ve smoke seviyesinde calisiyor:

- `optim_v003_cpp_core/tests/smoke.sh` OK
- `python3 -m model_engine native-smoke` OK
- C API probe OK
- Python `ctypes` bridge smoke OK

### Inference'a dahil mi?

Kismen:

- HF backend'de opsiyonel bridge olarak dahil.
- `EngineConfig.native_core_enabled=True` default.
- `native_core_required=False` default oldugu icin bridge yoksa sessizce Python policy'ye fallback edebiliyor.

Dahil degil:

- GGUF / `llama_server` canli product path'inde native C++ core gercek KV tensorlarini kontrol etmiyor.
- `LlamaServerAdapter` external process baslatiyor ve `llama.cpp` runtime feature'larini kullanıyor.

### Faydasini gorduk mu?

Mevcut kanita gore:

- GGUF path'inde C++ engine faydasi gormedik.
- Son benchmark'larda fayda runtime configuration kaynakli.
- HF native path icin fayda raporu yok.
- HF native path'te once correctness bug'i cozulmeden performans sonucuna guvenmek riskli.

## Kritik bulgular

### P0/P1: Native bridge active index bug'i

Bulgu:

- `slimserve_session_maybe_compact()` state'i compact ediyor.
- Sonra `slimserve_session_collect_active_indices()` cagrildiginda artik eski state'in slot indeksleri yok.
- C API yeni compacted state's `dead_mask` uzerinden `0..new_len-1` gibi contiguous indeksler donduruyor.
- HF adapter ise bu indeksleri eski `past_key_values` uzerinde kullaniyor.

Audit sirasinda izole edilen davranis:

```text
event: old_len=33, new_len=17, dropped=16
actual active_indices: [0, 1, 2, ..., 16]
expected active_indices: [0, 1, 2, 3, 8, 16, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
```

Etki:

- Native-HF compaction yanlis tokenlari tutabilir.
- Kalite bozulabilir.
- RoPE/position semantics pratikte kirilabilir.
- Performans benchmark'i varsa bile semantik olarak guvenilmez olur.

Onerilen cozum:

- C++ core `CompactionEvent` icinde `active_indices_before_compaction` veya `dropped_indices_before_compaction` saklamali.
- C API iki fazli olmali:
  1. `prepare_compaction()` -> eski slot active index listesi dondurur, state'i mutate etmez.
  2. Python/HF tensor slice basariliysa `commit_compaction()`.
- Alternatif: `maybe_compact()` state'i mutate etse bile `last_active_indices` alanini saklamali ve `collect_last_active_indices()` bunu dondurmeli.
- Test:
  - Non-contiguous expected keep listesi olan bir fixture.
  - C API active indices eski slotlara gore mi kontrolu.
  - HF dummy `past_key_values` tensorlarinda beklenen tokenlarin kaldigini assert eden test.

Duzeltme durumu:

- Bu audit sonrasi C++ core state'e `last_compaction_active_indices` eklendi.
- `optim_v004_hf_bridge` C API artik compaction sonrasi eski KV cache slotlarina gore active index donduruyor.
- `optim_v003_cpp_core` ayni invariant ile guncellendi.
- `bridge_probe.cpp`, `optim_v004_hf_bridge/tests/smoke.py` ve `optim_v003_cpp_core/cpp/src/slimserve_core_tests.cpp` non-contiguous fixture ile bu davranisi assert ediyor.
- Native C++ core ayrica token importance score alacak sekilde genisletildi; score verilmezse eski davranis korunuyor, score verilirse dusuk importance adaylari once dusuyor.

### P1: GGUF path native C++ engine'i kullanmiyor

Bulgu:

- Product hedefi C++ engine'i model inference'a dahil edip boostlamak.
- Bugunku en onemli kullanici path'i Gemma GGUF + CUDA `llama-server`.
- Bu path'te native C++ core gercek KV cache'e erismiyor.

Etki:

- `run010` basarisi urun acisindan degerli, ama "bizim C++ engine hizlandirdi" iddiasina dayanak degil.
- Engine bugunku haliyle daha cok runtime orchestrator/profiler gibi calisiyor.

Onerilen cozum:

- Kisa vade: Raporda ve CLI'da feature coverage'i gorunur yap. "native_cpp_policy_core_controls_real_kv=false" sonucu benchmark manifest'e yaz.
- Orta vade: `llama.cpp` ile dogrudan linklenen custom C++ server veya backend adapter gelistir.
- Uzun vade: `llama.cpp` KV cache uzerinde compaction/offload hook'lari:
  - token append event
  - active slot selection
  - KV slot remap/compact
  - slot-level telemetry

### P1: Native C++ policy attention-mass degil

Bulgu:

- Python HF compaction attention EMA kullaniyor.
- Native C++ core ise prefix/recent/anchor ve oldest eligible mantigiyle candidate seciyor.

Etki:

- Dokumanda "Attention-Mass KV Compaction" olarak anlatilan sey native core'da birebir uygulanmiyor.
- Native ve Python policy sonuc kalite/perf acisindan farkli olabilir.

Onerilen cozum:

- Native core API'sine token importance / attention mass input'u ekle.
- Policy interface'i ayir:
  - `PositionAnchorPolicy`
  - `AttentionMassPolicy`
  - `HybridPolicy`
- Benchmark'ta policy adi ve parametreleri raporla.

Duzeltme durumu:

- Native core API'sine `update_token_importance` yolu eklendi.
- v004 C API ve Python `ctypes` bridge bu yolu expose ediyor.
- HF adapter opsiyonel `native_importance_from_attention` config'i ile attention skorlarini native C++ policy'ye besleyebiliyor.
- `native-benchmark --native-attention-scores` bu yolu test etmek icin eklendi.
- C++ ve ctypes smoke testleri score-driven drop secimini assert ediyor.
- Bos/unsupported attention tensorleri artik native runtime'da spuriously error yazmadan atlanuyor.
- Native bridge `min_context` hesabi benchmark parametresine daha sadik hale getirildi; `kv_min_context_len` artik gereksiz sekilde `+128` ile yukari itilmemeli.

### P1: Native bridge default fallback sessiz

Bulgu:

- `native_core_required=False` default.
- Bridge import/build yoksa HF adapter Python policy'ye fallback ediyor.

Etki:

- Kullanici "native engine ile calistim" sanabilir, ama native core aktif olmayabilir.
- Benchmark sonucu native fayda gibi yanlis yorumlanabilir.

Onerilen cozum:

- Native benchmark'ta `native_core_required=True` zorunlu olsun.
- `generate --memory-stats` ve benchmark manifest'i `native_core_active`, `native_compaction_events`, `native_last_error` yazsin.
- CLI sonucu native fallback olduysa non-zero warning veya explicit status versin.

Duzeltme durumu:

- `native-benchmark` engine row'lari artik `native_core_available`, `native_core_controls_real_kv`, `native_compaction_events`, `native_tokens_dropped`, `native_core_error`, `native_session_errors` ile raporlaniyor.

### P1: Layer skipping uygulanmiyor

Bulgu:

- Controller var, ama HF generate forward path'inde layer hook/skip yok.
- `layer_skip_enabled=True` presetlerde acik olsa bile gercek layer skip yapilmiyor.

Etki:

- Presetlerin vaat ettigi optimizasyonlardan biri etkisiz.
- Benchmark yorumunda layer skip katkisi var denmemeli.

Onerilen cozum:

- Ya layer skip'i presetlerden kapat ve experimental olarak isaretle.
- Ya da model-family-specific hook sistemi kur:
  - Llama/Mistral/Qwen/Gemma layer module wrapper
  - skip decision trace
  - refresh interval
  - kalite guard zorunlulugu

Duzeltme durumu:

- `balanced`, `throughput` ve `capacity` production presetlerinde `layer_skip_enabled` kapatildi.
- Inventory notu, residual layer skipping'in model hook'lari uygulanana kadar production presetlerde aktif olmadigini acikca belirtiyor.

### P2: Quality guard urun benchmark'ina entegre degil

Bulgu:

- v005 quality guard ayri.
- Product matrix throughput raporu kalite metrikleri icermiyor.

Etki:

- Compaction ve layer skip gibi kalite riski olan optimizasyonlar icin regression yakalama zayif.

Onerilen cozum:

- Benchmark spec'e `quality_suite` alani ekle.
- Her engine-vs-baseline raporunda:
  - exact match mini set
  - deterministic prompt output diff
  - perplexity proxy
  - refusal/format adherence
  - code task smoke
- Throughput pass icin kalite budget tanimla.

### P2: Packaging ve dependency durumu zayif

Bulgu:

- `pyproject.toml` sadece `huggingface_hub` dependency'si tanimliyor.
- Aktif ortamda `huggingface_hub` bile yok.
- HF, GGUF ve dashboard icin gerekli opsiyonel dependency setleri tanimli degil.

Etki:

- Yeni ortamda hangi komutun neden calismadigi belirsiz.
- `native-benchmark` kullanici icin surtunmeli.

Onerilen cozum:

```toml
[project.optional-dependencies]
hf = ["torch", "transformers", "accelerate"]
gguf = ["llama-cpp-python"]
bench = ["numpy"]
dev = ["pytest"]
```

GPU-specific install komutlari README'de ayrica verilmeli; `llama-cpp-python` CUDA build'i platforma gore farkli.

### P2: `sys.path` ile freeze dizinlerinden import uzun vadede kirilgan

Bulgu:

- `model_engine/bootstrap.py`, donmus optim dizinlerini runtime source olarak ekliyor.

Etki:

- Freeze ve product source ayrimi bulanık.
- Refactor ve test izolasyonu zorlasir.
- Ayni isimli moduller ileride conflict yaratabilir.

Onerilen cozum:

- Canli kodlari root package altina promote et:
  - `model_engine/backends/slimserve/...`
  - `model_engine/native_bridge/...`
  - `model_engine/runtime_profiles/...`
- `optim_v00x` dizinlerini tarihsel artifact olarak birak.

## Bizi boostlayacak en onemli gelistirme noktasi

En buyuk kaldirac **yeni hyperparameter aramak degil**, engine'in gercek inference hot path'e sahip olmasi.

Bugun kazanc:

- `llama.cpp` feature'larini dogru secmekten geliyor.
- Bu faydali, ama rakipler tarafindan da ayni flags ile yakalanabiliyor.

Asil fark yaratacak nokta:

> Native C++ engine'in gercek KV cache boundary'sine inmesi: HF'de dogru tensor compaction/offload, GGUF'de ise `llama.cpp` KV cache'e dogrudan entegre compaction/offload/scheduler.

Oncelik sirasi:

1. **Native-HF correctness'i duzelt ve kanitla**
   - Active index bug'i fix.
   - Dummy tensor unit test.
   - Kucuk HF model live test.
   - Native required benchmark.

2. **Native-HF performance/quality matrix'i uret**
   - `hf-native-unoptimized`
   - `engine-python-policy`
   - `engine-native-cpp`
   - throughput, latency, peak VRAM, active KV ratio, compaction count, quality.

3. **GGUF icin gercek native integration kararini ver**
   - Dis `llama-server` process orchestration yeterli degil.
   - Ya llama.cpp patch/plugin, ya da custom linked server.

4. **KV offload'u canli backend'e bagla**
   - Long-context capacity projenin en dogal degeri.
   - GTX 1650 Ti gibi 4 GiB VRAM ortaminda asil fark capacity ve resident sessions.

## Onerilen yol haritasi

### Faz 1: Native correctness hardening

Hedef: "Native C++ bridge gercek HF KV tensorlarini dogru compact ediyor" demek.

Yapilacaklar:

- C++ bridge active index API'sini duzelt.
- Non-contiguous active index regression testi ekle.
- HFAdapter `_slice_past_key_values` icin dummy tensor testi ekle.
- `native_core_required=True` ile bir smoke runner ekle.
- `native_core_active`, `native_compaction_events`, `native_tokens_dropped` rapora yaz.

Basari kriteri:

- Native compaction event geldikten sonra dummy KV tensorunda beklenen absolute positions kaliyor.
- HF memory stats native core active ve compaction count gosteriyor.

### Faz 2: Native live benchmark

Hedef: C++ engine faydasini ilk kez olcmek.

Yapilacaklar:

- Kucuk, lokal HF model fixture veya explicit model path ile `native-benchmark` kos.
- Benchmark output:
  - tok/s
  - p50/p95 latency
  - peak VRAM
  - active KV ratio
  - compaction count
  - quality mini-suite
- En az 5-10 round.

Basari kriteri:

- `engine-native-cpp` en azindan `engine-python-policy` ile parity veya daha iyi CPU overhead gostermeli.
- Kalite guard pass olmali.
- VRAM/KV active ratio beklenen yonde dusmeli.

### Faz 3: GGUF native backend stratejisi

Hedef: Asil kullanici path'i olan GGUF'de C++ engine'in gercek etkisi.

Yapilacaklar:

- `llama.cpp` API arastirmasi:
  - KV cache slot remap/defrag yetenekleri
  - slot metadata
  - continuous batching scheduler hook'lari
- Prototype:
  - `model-engine-llama-server` gibi custom C++ wrapper
  - Native engine policy linked library olarak kullanilir.
- Feature coverage manifest:
  - `native_cpp_policy_core_controls_real_kv=true` olmadan "native boost" iddiasi yapilmaz.

Basari kriteri:

- Same-runtime direct `llama-server` baseline'a karsi >1.05x throughput veya anlamli capacity/VRAM win.
- Long-context OOM senaryolarinda daha yuksek stable context veya daha cok resident session.

### Faz 4: Benchmark ve observability standardi

Hedef: Her performans iddiasi tekrar edilebilir ve yanlis yorumlanamaz olsun.

Yapilacaklar:

- Benchmark manifest'e sunlari ekle:
  - model file hash
  - llama-server version
  - launch args
  - GPU name/driver/VRAM
  - peak VRAM
  - feature coverage
  - native active status
  - dependency versions
- Ablation spec:
  - flash on/off
  - q4/q8/f16 KV
  - context shift on/off
  - prompt cache reuse on/off
  - unified KV on/off
  - native compaction on/off
- Token count normalization:
  - fixed max tokens
  - EOS behavior logged
  - same prompt templates

Basari kriteri:

- Rapor okuyan kisi hangi feature'in ne kadar katkisi oldugunu gorebilir.
- Same-settings provider gain ve total product gain ayrimi korunur.

## Sonuc

Proje iyi bir noktaya gelmis: CLI, preset, model catalog, benchmark matrix ve raporlama yuzeyi var; GGUF/`llama-server` tarafinda pratik ~2x total product gain gosteren local benchmark mevcut. Ancak bu kazanimin buyuk kismi native C++ engine'den degil, dogru `llama.cpp` runtime konfigurasyonundan geliyor.

Projenin asil amaci C++ engine'i inference'a dahil ederek performans boostlamaksa, bundan sonraki calisma ekseni net:

1. Native bridge correctness bug'ini cozmeli.
2. Native-HF path'te gercek model benchmark'i ve kalite/VRAM kaniti uretmeli.
3. GGUF path icin external process orchestration'dan gercek `llama.cpp` KV integration'a gecmeli.
4. Her benchmark'ta "runtime recipe gain" ile "engine-owned native gain" ayrimini zorunlu kilmali.

Bu yapildiginda proje sadece iyi ayarlanmis bir launcher olmaktan cikip, gercek bir inference efficiency engine'e donusur.
