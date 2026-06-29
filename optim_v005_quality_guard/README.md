# SlimServe Quality Guard (v005)

This module evaluates the impact of KV cache compaction and other optimizations on the model's text generation quality.

It measures:
1. **Perplexity (PPL)** - Calculated over structured text segments.
2. **Exact Match QA** - Verifies correctness of answers to standard factual questions.
3. **Quality Loss Ratio** - Percent change in perplexity between baseline and optimized runs.

## Usage

Run the quality evaluation against a specific HuggingFace model:
```bash
python3 quality_guard.py --model HuggingFaceTB/SmolLM-135M --report-json reports/quality_report.json
```
