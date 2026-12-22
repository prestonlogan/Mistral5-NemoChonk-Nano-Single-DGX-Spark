# Changelog

## v1.1.0 (2026-12-21)

A faster engine build. Same weights, same install steps.

| Tokens per second | v1.0.0 | v1.1.0 |
|---|---:|---:|
| **Agent turns** | 73.6 | **79.9** |
| Chat | 55.6 | **62.6** |
| Code | 61.7 | **67.3** |
| Reasoning | 60.3 | **67.5** |
| Four users at once, total | 120.5 | **133.5** |
| Reading a 27K-token prompt | 3,929 | **4,223** |

- Smaller 6-bit copies of some weights are used while writing the answer. v1.0.0
  used 8-bit ones. The README shows how to go back.
- The drafter picks its words faster, and can copy text that already appears in
  the conversation. Every drafted token is still checked exactly.
- Long prompts are read in larger pieces.
- Quality on the same 240 questions: 235, against 233 for both v1.0.0 and Mistral's
  vLLM build. Of 48 answers of 4,096 tokens, 3 got stuck repeating, against 2 for
  v1.0.0 and 4 for the vLLM build.
- Peak memory is 113 GiB, up from 111.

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
