from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .bootstrap import ensure_repo_imports
from .reporting import (
    make_vega_lite_specs,
    next_run_dir,
    write_csv,
    write_dashboard,
    write_json,
    write_markdown_summary,
    write_ndjson,
)

ensure_repo_imports()

from slimserve import Engine, EngineConfig  # type: ignore


def load_spec(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _resolve_model_ref(spec: Dict[str, Any], value: str) -> str:
    if value.startswith("$models."):
        key = value.split(".", 1)[1]
        return str(spec["models"][key])
    return value


def _chat_request(api_base: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    request = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read())


def _wait_for_http(url: str, timeout_sec: int = 60) -> None:
    deadline = time.time() + timeout_sec
    last_error = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3):
                return
        except Exception as exc:  # pragma: no cover - exercised only in live runs
            last_error = exc
            time.sleep(1)
    raise RuntimeError(f"Timed out waiting for {url}: {last_error}")


def _ensure_lmstudio_ready(spec: Dict[str, Any], runner: Dict[str, Any], scenario: Dict[str, Any]) -> None:
    if not runner.get("auto_start", False):
        return
    server_url = runner["api_base"].rstrip("/")
    try:
        _wait_for_http(f"{server_url}/models", timeout_sec=3)
    except Exception:
        subprocess.run(["lms", "server", "start"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _wait_for_http(f"{server_url}/models", timeout_sec=int(runner.get("startup_timeout_sec", 90)))

    context_window = int(scenario.get("context_window", runner.get("context_window", 4096)))
    model_id = _resolve_model_ref(spec, runner["model"])
    ps = subprocess.run(
        ["lms", "ps", "--json"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    already_loaded = False
    if ps.returncode == 0:
        try:
            for item in json.loads(ps.stdout or "[]"):
                if item.get("identifier") == model_id or item.get("modelKey") == model_id:
                    already_loaded = True
                    break
        except json.JSONDecodeError:
            pass
    if not already_loaded:
        subprocess.run(
            [
                "lms",
                "load",
                "--gpu",
                runner.get("gpu_mode", "max"),
                "--context-length",
                str(context_window),
                model_id,
                "-y",
            ],
            check=True,
        )


def _unload_lmstudio_model(spec: Dict[str, Any], runner: Dict[str, Any]) -> None:
    model_id = _resolve_model_ref(spec, runner["model"])
    subprocess.run(
        ["lms", "unload", model_id],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _group_runners_for_fair_gpu_runs(runners: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baselines = [runner for runner in runners if runner["role"] == "baseline"]
    engines = [runner for runner in runners if runner["role"] == "engine"]
    others = [runner for runner in runners if runner["role"] not in {"baseline", "engine"}]
    return baselines + engines + others


def _runner_config_for_scenario(runner: Dict[str, Any], scenario: Dict[str, Any]) -> Dict[str, Any]:
    config = dict(runner.get("config", {}))
    config.update(runner.get("scenario_configs", {}).get(scenario["name"], {}))
    config.update(scenario.get("engine_config", {}))
    return config


def _one_openai_request(
    api_base: str,
    model_id: str,
    prompt: str,
    generation: Dict[str, Any],
) -> Dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(generation["max_new_tokens"]),
        "temperature": float(generation["temperature"]),
        "top_p": float(generation["top_p"]),
        "stream": False,
    }
    started = time.perf_counter()
    body = _chat_request(api_base, payload)
    elapsed = time.perf_counter() - started
    usage = body.get("usage", {})
    text = body["choices"][0]["message"]["content"]
    completion_tokens = int(usage.get("completion_tokens", len(text.split())))
    return {
        "latency_sec": elapsed,
        "tokens_per_sec": completion_tokens / max(elapsed, 1e-9),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": completion_tokens,
        "output_preview": text[:160],
    }


def _run_openai_runner(
    spec: Dict[str, Any],
    runner: Dict[str, Any],
    scenario: Dict[str, Any],
) -> Dict[str, Any]:
    generation = spec["generation"]
    prompts = scenario.get("prompts") or spec["prompts"]
    rounds = int(scenario.get("rounds", spec.get("rounds", 1)))
    parallel = int(scenario["parallel"])
    if runner["type"] == "lmstudio_api":
        _ensure_lmstudio_ready(spec, runner, scenario)
    samples = []
    rounds_data = []
    for round_index in range(1, rounds + 1):
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = [
                pool.submit(
                    _one_openai_request,
                    runner["api_base"],
                    _resolve_model_ref(spec, runner["model"]),
                    prompts[i % len(prompts)]["text"],
                    generation,
                )
                for i in range(parallel)
            ]
            rows = [future.result() for future in futures]
        wall = time.perf_counter() - started
        total_tokens = sum(row["completion_tokens"] for row in rows)
        rounds_data.append(
            {
                "aggregate_tokens_per_sec": total_tokens / max(wall, 1e-9),
                "wall_sec": wall,
                "rows": rows,
            }
        )
        for idx, row in enumerate(rows, start=1):
            samples.append(
                {
                    "runner": runner["name"],
                    "role": runner["role"],
                    "scenario": scenario["name"],
                    "round": round_index,
                    "request_index": idx,
                    **row,
                }
            )
    return {
        "runner": runner["name"],
        "role": runner["role"],
        "type": runner["type"],
        "scenario": scenario["name"],
        "parallel": parallel,
        "rounds": rounds,
        "rounds_data": rounds_data,
        "samples": samples,
    }


def _one_engine_request(engine: Engine, prompt: str, generation: Dict[str, Any], session_id: str) -> Dict[str, Any]:
    result = engine.generate(
        prompt=prompt,
        max_new_tokens=int(generation["max_new_tokens"]),
        temperature=float(generation["temperature"]),
        top_p=float(generation["top_p"]),
        session_id=session_id,
    )
    return {
        "latency_sec": result.elapsed_sec,
        "tokens_per_sec": result.tokens_per_sec,
        "prompt_tokens": result.tokens_prompt,
        "completion_tokens": result.tokens_generated,
        "output_preview": result.text[:160],
    }


def _run_engine_runner(
    spec: Dict[str, Any],
    runner: Dict[str, Any],
    scenario: Dict[str, Any],
) -> Dict[str, Any]:
    generation = spec["generation"]
    prompts = scenario.get("prompts") or spec["prompts"]
    rounds = int(scenario.get("rounds", spec.get("rounds", 1)))
    parallel = int(scenario["parallel"])
    config_patch = _runner_config_for_scenario(runner, scenario)
    config_patch.setdefault("backend", runner.get("backend", "llama_server"))
    config_patch.setdefault("context_window", int(scenario["context_window"]))
    config_patch.setdefault("max_sessions", parallel)
    cfg = EngineConfig.from_dict(
        {
            "model_path": _resolve_model_ref(spec, runner["model"]),
            **config_patch,
        }
    )
    samples = []
    rounds_data = []
    with Engine(_resolve_model_ref(spec, runner["model"]), config=cfg) as engine:
        engine.generate("Warm up in one short sentence.", max_new_tokens=16, temperature=0.1)
        for round_index in range(1, rounds + 1):
            started = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
                futures = [
                    pool.submit(
                        _one_engine_request,
                        engine,
                        prompts[i % len(prompts)]["text"],
                        generation,
                        f"{scenario['name']}-r{round_index}-q{i+1}",
                    )
                    for i in range(parallel)
                ]
                rows = [future.result() for future in futures]
            wall = time.perf_counter() - started
            total_tokens = sum(row["completion_tokens"] for row in rows)
            rounds_data.append(
                {
                    "aggregate_tokens_per_sec": total_tokens / max(wall, 1e-9),
                    "wall_sec": wall,
                    "rows": rows,
                }
            )
            for idx, row in enumerate(rows, start=1):
                samples.append(
                    {
                        "runner": runner["name"],
                        "role": runner["role"],
                        "scenario": scenario["name"],
                        "round": round_index,
                        "request_index": idx,
                        **row,
                    }
                )
    return {
        "runner": runner["name"],
        "role": runner["role"],
        "type": runner["type"],
        "scenario": scenario["name"],
        "parallel": parallel,
        "rounds": rounds,
        "rounds_data": rounds_data,
        "samples": samples,
    }


def run_spec(spec_path: Path, output_root: Path) -> Dict[str, Any]:
    spec = load_spec(spec_path)
    scenario_results = []
    sample_rows = []
    for scenario in spec["scenarios"]:
        previous_runner: Optional[Dict[str, Any]] = None
        for runner in _group_runners_for_fair_gpu_runs(spec["runners"]):
            if (
                previous_runner
                and previous_runner.get("type") == "lmstudio_api"
                and runner.get("role") == "engine"
            ):
                _unload_lmstudio_model(spec, previous_runner)
                time.sleep(2)
            if runner["type"] in {"openai_api", "lmstudio_api"}:
                result = _run_openai_runner(spec, runner, scenario)
            elif runner["type"] == "engine":
                result = _run_engine_runner(spec, runner, scenario)
            else:
                raise ValueError(f"Unsupported runner type: {runner['type']}")
            scenario_results.append(result)
            sample_rows.extend(result["samples"])
            previous_runner = runner

    summary_rows = []
    comparisons = []
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for result in scenario_results:
        grouped.setdefault((result["scenario"], result["runner"]), []).append(result)

    baseline_index: Dict[str, Dict[str, Any]] = {}
    scenario_index = {scenario["name"]: scenario for scenario in spec["scenarios"]}
    for result in scenario_results:
        aggregate_values = [row["aggregate_tokens_per_sec"] for row in result["rounds_data"]]
        latency_values = [sample["latency_sec"] for sample in result["samples"]]
        completion_values = [sample["completion_tokens"] for sample in result["samples"]]
        summary = {
            "runner": f"{result['scenario']}:{result['runner']}",
            "role": result["role"],
            "runs": result["rounds"],
            "mean_tokens_per_sec": statistics.mean(aggregate_values),
            "min_tokens_per_sec": min(aggregate_values),
            "max_tokens_per_sec": max(aggregate_values),
            "mean_latency_sec": statistics.mean(latency_values),
            "p95_latency_sec": _percentile(latency_values, 0.95),
            "mean_completion_tokens": statistics.mean(completion_values),
            "scenario": result["scenario"],
            "runner_name": result["runner"],
        }
        summary_rows.append(summary)
        if result["role"] == "baseline":
            baseline_index[result["scenario"]] = summary

    for row in summary_rows:
        if row["role"] != "engine":
            continue
        baseline = baseline_index.get(row["scenario"])
        if baseline is None:
            continue
        comparisons.append(
            {
                "runner": row["runner"],
                "speedup_vs_baseline": row["mean_tokens_per_sec"] / max(baseline["mean_tokens_per_sec"], 1e-9),
                "latency_delta_vs_baseline_sec": row["p95_latency_sec"] - baseline["p95_latency_sec"],
            }
        )
        reference = scenario_index.get(row["scenario"], {}).get("reference")
        if reference:
            reference_tokens = float(reference["tokens_per_sec"])
            ratio = row["mean_tokens_per_sec"] / max(reference_tokens, 1e-9)
            comparisons[-1].update(
                {
                    "reference_label": reference.get("label", "reference"),
                    "reference_tokens_per_sec": reference_tokens,
                    "ratio_vs_reference": ratio,
                    "reference_min_ratio": float(reference.get("minimum_ratio", 1.0)),
                    "reference_pass": ratio >= float(reference.get("minimum_ratio", 1.0)),
                }
            )

    run_dir = next_run_dir(output_root)
    report = {
        "run_id": run_dir.name,
        "timestamp": dt.datetime.now().isoformat(),
        "model": spec["models"],
        "benchmark_name": spec["name"],
        "spec_path": str(spec_path),
        "summary": summary_rows,
        "comparisons": comparisons,
        "scenarios": spec["scenarios"],
        "runners": spec["runners"],
    }
    write_json(run_dir / "manifest.json", report)
    write_json(run_dir / "data" / "summary.json", summary_rows)
    write_ndjson(run_dir / "data" / "samples.ndjson", sample_rows)
    write_csv(
        run_dir / "data" / "summary.csv",
        summary_rows,
        [
            "runner",
            "role",
            "runs",
            "mean_tokens_per_sec",
            "min_tokens_per_sec",
            "max_tokens_per_sec",
            "mean_latency_sec",
            "p95_latency_sec",
            "mean_completion_tokens",
            "scenario",
            "runner_name",
        ],
    )
    write_markdown_summary(run_dir / "summary.md", report)
    write_json(run_dir / "viz" / "vega_specs.json", make_vega_lite_specs(summary_rows))
    write_dashboard(run_dir / "viz" / "dashboard.html", report)
    return {
        "run_dir": str(run_dir),
        "summary": summary_rows,
        "comparisons": comparisons,
    }
