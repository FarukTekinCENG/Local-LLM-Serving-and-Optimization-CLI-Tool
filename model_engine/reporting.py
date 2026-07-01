from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def next_run_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        int(path.name[3:])
        for path in root.iterdir()
        if path.is_dir() and path.name.startswith("run") and path.name[3:].isdigit()
    )
    run_id = existing[-1] + 1 if existing else 1
    run_dir = root / f"run{run_id:03d}"
    (run_dir / "data").mkdir(parents=True, exist_ok=True)
    (run_dir / "viz").mkdir(parents=True, exist_ok=True)
    return run_dir


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_ndjson(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})


def make_vega_lite_specs(summary_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    throughput = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "title": "Throughput Comparison",
        "data": {"values": summary_rows},
        "mark": {"type": "bar", "cornerRadiusTopLeft": 6, "cornerRadiusTopRight": 6},
        "encoding": {
            "x": {"field": "runner", "type": "nominal", "title": "Runner"},
            "y": {"field": "mean_tokens_per_sec", "type": "quantitative", "title": "Mean tok/s"},
            "color": {
                "field": "role",
                "type": "nominal",
                "scale": {"range": ["#7c3aed", "#0f766e"]},
            },
            "tooltip": [
                {"field": "runner", "type": "nominal"},
                {"field": "role", "type": "nominal"},
                {"field": "mean_tokens_per_sec", "type": "quantitative"},
                {"field": "p95_latency_sec", "type": "quantitative"},
            ],
        },
    }
    latency = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "title": "Latency Comparison",
        "data": {"values": summary_rows},
        "mark": {"type": "line", "point": True, "strokeWidth": 3},
        "encoding": {
            "x": {"field": "runner", "type": "nominal", "title": "Runner"},
            "y": {"field": "p95_latency_sec", "type": "quantitative", "title": "p95 latency (s)"},
            "color": {
                "field": "role",
                "type": "nominal",
                "scale": {"range": ["#7c3aed", "#0f766e"]},
            },
            "tooltip": [
                {"field": "runner", "type": "nominal"},
                {"field": "p95_latency_sec", "type": "quantitative"},
                {"field": "mean_tokens_per_sec", "type": "quantitative"},
            ],
        },
    }
    return {"throughput": throughput, "latency": latency}


def _markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def _format_failure_error(error: Any, max_lines: int = 12) -> str:
    lines = str(error).splitlines() or [""]
    if len(lines) > max_lines:
        lines = [lines[0], "...", *lines[-(max_lines - 2) :]]
    return "<br>".join(_markdown_cell(line) for line in lines)


def write_dashboard(path: Path, report: Dict[str, Any]) -> None:
    payload = json.dumps(report, ensure_ascii=False)
    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Model Engine Benchmark Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
  <style>
    :root {{
      --bg: #09111f;
      --panel: #10203a;
      --ink: #edf4ff;
      --muted: #91a4c2;
      --accent: #20c997;
      --accent-2: #7c3aed;
      --line: rgba(255,255,255,0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
      background:
        radial-gradient(circle at top left, rgba(124,58,237,.28), transparent 28%),
        radial-gradient(circle at top right, rgba(32,201,151,.18), transparent 26%),
        linear-gradient(180deg, #050912, var(--bg));
      color: var(--ink);
    }}
    .wrap {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }}
    .hero {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-bottom: 20px;
    }}
    .card {{
      background: rgba(16,32,58,.88);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 18px;
      box-shadow: 0 18px 60px rgba(0,0,0,.25);
    }}
    h1 {{
      margin: 0 0 8px;
      font-family: "Space Grotesk", "IBM Plex Sans", sans-serif;
      font-size: 34px;
      letter-spacing: -.04em;
    }}
    .meta {{ color: var(--muted); }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
      margin-top: 16px;
    }}
    .chart {{ height: 360px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 12px;
      font-size: 14px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 10px 8px;
      text-align: left;
    }}
    th {{ color: var(--muted); font-weight: 600; }}
    .gain {{ color: var(--accent); font-weight: 700; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>Model Engine Benchmark Dashboard</h1>
      <div class="meta">Run: __RUN_ID__ | Model: __MODEL__ | Timestamp: __TIMESTAMP__</div>
    </div>
    <div class="hero" id="hero"></div>
    <div class="grid">
      <div class="card"><div id="throughput" class="chart"></div></div>
      <div class="card"><div id="latency" class="chart"></div></div>
    </div>
    <div class="card" style="margin-top:16px;">
      <strong>Comparison Summary</strong>
      <table id="summary-table"></table>
    </div>
  </div>
  <script>
    const report = __PAYLOAD__;
    const summary = report.summary;
    const comparisons = report.comparisons;
    const hero = document.getElementById('hero');
    const engine = summary.find((row) => row.role === 'engine');
    const baseline = summary.find((row) => row.role === 'baseline');
    const bestGain = comparisons.length ? Math.max(...comparisons.map((row) => row.speedup_vs_baseline || 0)) : 0;
    [
      ['Engine mean tok/s', engine ? Number(engine.mean_tokens_per_sec || 0).toFixed(2) : '-'],
      ['Baseline mean tok/s', baseline ? Number(baseline.mean_tokens_per_sec || 0).toFixed(2) : '-'],
      ['Best speedup', bestGain ? bestGain.toFixed(2) + 'x' : '-'],
      ['Scenarios', String(summary.length)],
    ].forEach(([label, value]) => {{
      const card = document.createElement('div');
      card.className = 'card';
      card.innerHTML = `<div class="meta">${{label}}</div><div style="font-size:30px;font-weight:700;margin-top:8px;">${{value}}</div>`;
      hero.appendChild(card);
    }});

    const throughput = echarts.init(document.getElementById('throughput'));
    throughput.setOption({{
      title: {{ text: 'Throughput', textStyle: {{ color: '#edf4ff' }} }},
      tooltip: {{ trigger: 'axis' }},
      xAxis: {{ type: 'category', data: summary.map((row) => row.runner), axisLabel: {{ color: '#91a4c2' }} }},
      yAxis: {{ type: 'value', axisLabel: {{ color: '#91a4c2' }} }},
      series: [{{
        type: 'bar',
        data: summary.map((row) => ({{
          value: row.mean_tokens_per_sec,
          itemStyle: {{ color: row.role === 'engine' ? '#20c997' : '#7c3aed' }},
        }})),
      }}],
      backgroundColor: 'transparent',
    }});

    const latency = echarts.init(document.getElementById('latency'));
    latency.setOption({{
      title: {{ text: 'p95 Latency', textStyle: {{ color: '#edf4ff' }} }},
      tooltip: {{ trigger: 'axis' }},
      xAxis: {{ type: 'category', data: summary.map((row) => row.runner), axisLabel: {{ color: '#91a4c2' }} }},
      yAxis: {{ type: 'value', axisLabel: {{ color: '#91a4c2' }} }},
      series: [{{
        type: 'line',
        smooth: true,
        symbolSize: 10,
        lineStyle: {{ width: 4, color: '#f59e0b' }},
        itemStyle: {{ color: '#f59e0b' }},
        data: summary.map((row) => row.p95_latency_sec),
      }}],
      backgroundColor: 'transparent',
    }});

    const table = document.getElementById('summary-table');
    table.innerHTML = `
      <thead>
        <tr>
          <th>Runner</th>
          <th>Role</th>
          <th>Mean tok/s</th>
          <th>p95 latency</th>
          <th>Mean output tokens</th>
          <th>Speedup</th>
        </tr>
      </thead>
      <tbody>
        ${summary.map((row) => {{
          const cmp = comparisons.find((item) => item.runner === row.runner);
          const speedup = cmp && cmp.capacity_success
            ? 'capacity pass'
            : (cmp && cmp.speedup_vs_baseline ? Number(cmp.speedup_vs_baseline).toFixed(2) + 'x vs ' + (cmp.baseline_runner || 'baseline') : '-');
          return `<tr>
            <td>${{row.runner}}</td>
            <td>${{row.status === 'failed' ? row.role + ' failed' : row.role}}</td>
            <td>${{Number(row.mean_tokens_per_sec || 0).toFixed(2)}}</td>
            <td>${{Number(row.p95_latency_sec || 0).toFixed(3)}}s</td>
            <td>${{Number(row.mean_completion_tokens || 0).toFixed(1)}}</td>
            <td class="gain">${{speedup}}</td>
          </tr>`;
        }}).join('')}
      </tbody>`;
  </script>
</body>
</html>
"""
    html = (
        html.replace("__RUN_ID__", str(report["run_id"]))
        .replace("__MODEL__", str(report["model"]))
        .replace("__TIMESTAMP__", str(report["timestamp"]))
        .replace("__PAYLOAD__", payload)
    )
    path.write_text(html, encoding="utf-8")


def write_markdown_summary(path: Path, report: Dict[str, Any]) -> None:
    engine_meta = report.get("engine", {})
    lines = [
        "# Model Engine Benchmark",
        "",
        f"- Run: `{report['run_id']}`",
        f"- Model: `{report['model']}`",
        f"- Timestamp: `{report['timestamp']}`",
        "",
        "## Summary",
        "",
        "| Runner | Role | Status | Mean tok/s | p95 latency (s) | Mean completion tokens |",
        "|---|---|---|---:|---:|---:|",
    ]
    if engine_meta:
        lines[5:5] = [
            f"- Optimization preset: `{engine_meta.get('preset', '-')}`",
            f"- Runtime profile: `{engine_meta.get('runtime_profile', '-')}`",
        ]
    environment = report.get("environment", {})
    if environment:
        gpu = environment.get("gpu", {})
        packages = environment.get("packages", {})
        package_bits = []
        for name in ("torch", "transformers", "huggingface_hub", "llama-cpp-python"):
            item = packages.get(name, {})
            package_bits.append(
                f"{name}={item.get('version') or 'missing'}"
                if item.get("available")
                else f"{name}=missing"
            )
        lines.extend(
            [
                "",
                "## Environment Evidence",
                "",
                f"- Python: `{environment.get('python', {}).get('executable', '-')}`",
                f"- Packages: `{', '.join(package_bits)}`",
                f"- GPU probe: `{'ok' if gpu.get('ok') else 'unavailable'}`",
            ]
        )
    contract = report.get("benchmark_contract") or {}
    if contract:
        lines.extend(["", "## Benchmark Contract", ""])
        for key, value in contract.items():
            if isinstance(value, (dict, list)):
                rendered = json.dumps(value, ensure_ascii=False)
            else:
                rendered = str(value)
            lines.append(f"- {key}: `{rendered}`")
    for row in report["summary"]:
        lines.append(
            f"| {row['runner']} | {row['role']} | {row.get('status', 'ok')} | {row['mean_tokens_per_sec']:.2f} | "
            f"{row['p95_latency_sec']:.3f} | {row['mean_completion_tokens']:.1f} |"
        )
    runtime_rows = [
        row
        for row in report["summary"]
        if row.get("role") == "engine" and row.get("runtime_backend")
    ]
    if runtime_rows:
        lines.extend(
            [
                "",
                "## Engine Runtime Evidence",
                "",
                "| Runner | Backend | HF quantization | HF device map | Native available | Native controls real KV | Native active sessions | Native compactions | Native dropped tokens |",
                "|---|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in runtime_rows:
            lines.append(
                f"| {row['runner']} | {row.get('runtime_backend', '-')} | "
                f"{row.get('hf_quantization') or '-'} | "
                f"{row.get('hf_device_map') or '-'} | "
                f"`{row.get('native_core_available', False)}` | "
                f"`{row.get('native_core_controls_real_kv', False)}` | "
                f"{row.get('native_active_sessions', 0)} | "
                f"{row.get('native_compaction_events', 0)} | "
                f"{row.get('native_tokens_dropped', 0)} |"
            )
    lines.extend(
        [
            "",
            "## Comparison",
            "",
            "| Runner | Baseline | Type | Result | Latency delta |",
            "|---|---|---|---:|---:|",
        ]
    )
    for row in report["comparisons"]:
        if row.get("capacity_success"):
            result = "capacity pass (baseline failed)"
            latency = "-"
        elif row.get("speedup_vs_baseline") is None:
            result = "-"
            latency = "-"
        else:
            result = f"{row['speedup_vs_baseline']:.3f}x"
            latency = f"{row['latency_delta_vs_baseline_sec']:.3f}s"
        lines.append(
            f"| {row['runner']} | {row.get('baseline_runner', '-')} | "
            f"{row.get('comparison_type', 'engine_vs_baseline')} | "
            f"{result} | {latency} |"
        )
    failed_rows = [row for row in report["summary"] if row.get("status") == "failed"]
    if failed_rows:
        lines.extend(
            [
                "",
                "## Runner Failures",
                "",
                "| Runner | Error |",
                "|---|---|",
            ]
        )
        for row in failed_rows:
            error = _format_failure_error(row.get("error", ""))
            lines.append(f"| {row['runner']} | {error} |")
    reference_rows = [row for row in report["comparisons"] if "ratio_vs_reference" in row]
    if reference_rows:
        lines.extend(
            [
                "",
                "## Reference Gate",
                "",
                "| Runner | Reference | Reference tok/s | Ratio | Pass |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for row in reference_rows:
            lines.append(
                f"| {row['runner']} | {row['reference_label']} | "
                f"{row['reference_tokens_per_sec']:.2f} | "
                f"{row['ratio_vs_reference']:.3f}x | `{row['reference_pass']}` |"
            )
    path.write_text("\n".join(lines), encoding="utf-8")
