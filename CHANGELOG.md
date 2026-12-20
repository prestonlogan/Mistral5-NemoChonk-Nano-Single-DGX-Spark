# Changelog

## v1.0.0 (2026-12-20)

First release: Mistral's NemoChonk-Nano-95B-A7B-Preview on one DGX Spark with the
Hibana engine.

- 74 tokens per second on agent turns, 2.8 times Mistral's vLLM build on the same
  Spark. Chat runs at 56, code at 62, and four users at once at 120 in total.
- Quality-matched to the published model: 233 of 240 checks, the same as the vLLM
  build on the same questions.
- Prompts up to 1M tokens (tested at 952,604), images, tool calling, streaming and
  the low, high and max reasoning levels.
- `start.sh` installs everything at pinned versions, and a watchdog stops the server
  before the Spark runs out of memory.
