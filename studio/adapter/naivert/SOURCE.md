# Upstream NaiveRT Studio Attribution

Ultrafast-Bench Studio builds directly on the open-source **NaiveRT Studio** frontend from **[NaiveAI-Labs/NaiveRT](https://github.com/NaiveAI-Labs/NaiveRT)** ([`apps/studio`](https://github.com/NaiveAI-Labs/NaiveRT/tree/main/apps/studio), commit `1f29706edb0faae9d3b58ff0ac48bb2637117dce`).

We are deeply grateful to the NaiveRT team for open-sourcing NaiveRT and its high-precision streaming Studio frontend — if you are interested in the upstream low-latency inference runtime or the standalone Studio app, please visit **[github.com/NaiveAI-Labs/NaiveRT](https://github.com/NaiveAI-Labs/NaiveRT)**.

- `naivert/examples.json`: canonical studio example prompts (including the Pelican SVG benchmark prompt) extracted from upstream `apps/studio/studio.js` and `apps/studio/tests/pelican_bench.py`.
- `studio/core.js`, `studio/connection.js`, `studio/endpoint.js`, `studio/markdown.js`, `studio/queue.js`, and `studio/vendor/`: upstream SSE protocol, streaming rate measurement, and sandboxed preview helpers.
- `studio/index.html`, `studio/studio.css`, `studio/studio.js`, `studio/curve.js`, and `studio/dataset-prompts.js`: restyled and extended for **Ultrafast-Bench Studio** with the `ultrafast-bench.github.io` Light/Dark design system, resident-weight multi-engine hot-swap switcher with live progress bar, multimodal vision multi-turn demos, DeepSeek-V4.1-Flash greedy/thinking controls, and the normalized `@ 3.5 tok/round` Ultrafast-Bench leaderboard metric card.
