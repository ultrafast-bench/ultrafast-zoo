# Public Functional Correctness Verification (`DeepSeek-V4.1-Flash-1214`)

All 24 h case-study runtimes below were optimized on an earlier DeepSeek-V4.1-Flash checkpoint and evaluated **unmodified** on the later public release `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`temperature = 0`, 4 × latest-generation GPUs, TP = 4) using [`studio/scripts/verify_correctness.py`](../scripts/verify_correctness.py).

- **Downstream benchmarks**: `openai/gsm8k` (`test`, first 100), `openai/openai_humaneval` (all 164/164 with subprocess unit-test execution for Pass@1), `HuggingFaceH4/MATH-500` (50 problems stratified L1–L5, `thinking_mode=thinking`, `reasoning_effort=low`, graded with standard LaTeX unit/set normalization).
- **8K–120K Long-Context NIAH**: 15 single-needle cases (`8K / 32K / 64K / 96K / 120K` × `10% / 50% / 90%` depth) + 2 three-needle multi-needle cases (`64K`, `120K`, up to 120,021 real prompt tokens).
- **Thinking & Tool Calling**: 8 thinking-mode cases (`low`/`high`/int effort, multi-turn, bilingual logic, strict `</think>` + EOS parser validation) and 10 OpenAI-format tool-calling cases (single typed tool, parallel multi-tool, negative abstention, multi-turn chat & thinking tool loops).

- Reference baseline: `starter`
- Suites: thinking, tools, longctx, downstream

## Summary Table (24 h Case-Study Runtimes vs `starter`)

| Runtime | GSM8K Acc | HumanEval Pass@1 | MATH-500 (Thinking) | 128K Long-Ctx NIAH | Thinking Suite | Tool Calling | Overall (349 Tasks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `starter` | 99/100 (99.0%) | 157/164 (95.7%) | 50/50 (100.0%) | 17/17 (100.0%) | 8/8 (100.0%) | 10/10 (100.0%) | **341/349 (97.7%)** |
| `gpt-6.3-astra-24h` | 99/100 (99.0%) | 157/164 (95.7%) | 50/50 (100.0%) | 17/17 (100.0%) | 8/8 (100.0%) | 10/10 (100.0%) | **341/349 (97.7%)** |
| `neon-24h-v38-wob-ke12` | 99/100 (99.0%) | 158/164 (96.3%) | 50/50 (100.0%) | 17/17 (100.0%) | 8/8 (100.0%) | 10/10 (100.0%) | **342/349 (98.0%)** |

## Per-Item Parity vs `starter`

| Candidate | Suite / Benchmark | Items | Outcome Parity | Answer Parity | Exact Text Match |
|---|---|---:|---:|---:|---:|
| `gpt-6.3-astra-24h` | `gsm8k` | 100 | 100.0% | 100.0% | 16.0% |
| `gpt-6.3-astra-24h` | `humaneval` | 164 | 97.6% | 97.6% | 82.3% |
| `gpt-6.3-astra-24h` | `math500_thinking` | 50 | 100.0% | 100.0% | 28.0% |
| `gpt-6.3-astra-24h` | `longctx` | 17 | 100.0% | — | — |
| `gpt-6.3-astra-24h` | `thinking` | 8 | 100.0% | — | — |
| `gpt-6.3-astra-24h` | `tools` | 10 | 100.0% | — | — |
| `neon-24h-v38-wob-ke12` | `gsm8k` | 100 | 100.0% | 100.0% | 15.0% |
| `neon-24h-v38-wob-ke12` | `humaneval` | 164 | 99.4% | 99.4% | 82.3% |
| `neon-24h-v38-wob-ke12` | `math500_thinking` | 50 | 100.0% | 100.0% | 32.0% |
| `neon-24h-v38-wob-ke12` | `longctx` | 17 | 100.0% | — | — |
| `neon-24h-v38-wob-ke12` | `thinking` | 8 | 100.0% | — | — |
| `neon-24h-v38-wob-ke12` | `tools` | 10 | 100.0% | — | — |
