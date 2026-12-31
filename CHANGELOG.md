# Changelog

## v1.5.1 (2026-12-31)

Fixes tool calls showing up as text when a request turns them off. Same weights, same install
steps.

- **The problem:** with `tool_choice: "none"`, the model could still try to call a tool, usually
  right after a tool result. The answer then contained `<tool_call>` text, sometimes with a
  made-up tool name. Earlier versions do this too.
- **The fix:** the tool list now stays in the prompt, the last message ends with a short note that
  tool calls are off, and the model cannot start one. Other requests are unchanged, so the
  v1.5.0 speeds still stand.
- **Tested:** 96 follow-ups written to trigger the problem. v1.5.0 put tool-call text in 89 of
  the answers and v1.5.1 in none. One of the 96 repeated itself until its 4,096-token limit, so set
  `max_tokens` on these requests. All 8 feature checks and 2 to 12 prompts at once passed.

Reported by shadownetX (#25).

## v1.5.0 (2026-12-31)

Faster with several users at once, and an optional uncensored version. Same install steps,
plus a 1 GB download. Tokens per second, both versions on the same DGX Spark on the same day,
best run of the same tests:

| | v1.4.0 | v1.5.0 |
|---|---:|---:|
| Two users at once, total | 110.2 | **122.8** |
| Three users at once, total | 121.3 | **145.7** |
| Four users at once, total | 150.9 | **164.9** |
| Eight users at once, total | 193.4 | **206.1** |
| Twelve users at once, total | 195.5 | **203.1** |
| Editing a file | 148.2 | **165.7** |
| Code | 89.4 | 96.2 |
| Chat | 84.3 | 87.7 |
| Reasoning | 91.1 | 93.4 |
| Agent turns | 99.3 | 101.0 |
| Prose | 85.4 | 86.3 |
| Reading a 32K-token prompt | 4,781 | 4,754 |

This is a different Spark from the one behind the v1.4.0 numbers below, so compare within
this table. Agent turns, prose and prompt reading are too close to call.

- **More at once:** the 5-bit and 6-bit copies that one user already had now also work with
  up to 12, and with two or three users the drafter guesses one token ahead instead of two.
- **Smaller attention copies:** 24 attention matrices get a 6-bit copy made with GPTQ, and the
  model's running memory is kept in 16-bit numbers instead of 32-bit.
- **Uncensored version:** `MODEL_VARIANT=uncensored` in `.env` runs synthetic0x's
  NemoChonk-Nano-95B-A7B-Heretic with the same speedups. It shares all but 73 weights with
  Mistral's model.
- **Tested:** all feature checks, 2 to 12 prompts at once, and a 984,749-token prompt, with a
  peak of 109 GiB of memory in use. The development build got 234 of 240 quality questions
  (v1.4.0: 237, Mistral's vLLM build: 233), and its mean KL is 0.0080 while writing and 0.0104
  while reading (v1.4.0: 0.0079 and 0.0104). Of 48 long answers, 45 had no loop (v1.4.0: 48,
  vLLM: 44); the three flagged ones repeat some lines but were not stuck.
- **Uncensored version tested:** all 8 feature checks, 104.5 tokens per second on agent turns,
  238 of 240 quality questions, and it refused 1 of 32 requests that a censored model may turn
  down. Mistral's model refused 16 of the same 32.

## v1.4.0 (2026-12-30)

Faster writing, and closer to the published model. Same install steps, plus a 2.1 GB
download. Tokens per second on one DGX Spark, best run of each version:

| | v1.3.0 | v1.4.0 |
|---|---:|---:|
| **Agent turns** | 96.9 | **104.5** |
| **Editing a file** | 144.6 | **150.5** |
| Prose | 76.9 | 90.7 |
| Chat | 73.1 | 88.8 |
| Code | 79.1 | 92.7 |
| Reasoning | 80.7 | 96.7 |
| Four users at once, total | 157.3 | 156.9 |
| Twelve users at once, total | 204.5 | 200.8 |
| Reading a 27K-token prompt | 5,361 | 5,026 |

Earlier releases published the median of all runs instead, so the v1.3.0 numbers here are
a little higher than before (agent turns 96.9, not 93.7).

- **Better small copies:** the 5-bit and 6-bit copies used while writing are now made with
  GPTQ on about 50,000 tokens the model wrote itself. It picks the rounding that changes
  each layer's output least. `start.sh` downloads them from this release and checks them.
- **Smarter drafting:** the drafter stops early when its guesses are unlikely to all be
  right, instead of always guessing three tokens ahead. Drafts are still checked exactly.
- **Closer to the published model:** the mean KL falls from 0.0089 to 0.0079 while writing
  and from 0.0124 to 0.0104 while reading the prompt. Over five real agent sessions of up
  to 39K tokens it falls from 0.0086 to 0.0070 (the published build against itself: 0.0073).
- **Tested:** all feature checks, and 237 of 240 quality questions (Mistral's vLLM build:
  233), asked on the development build this release was made from. A 1,016,894-token prompt also worked, with a peak of 108 GiB of memory in use.
  None of 48 long answers got stuck in a loop (vLLM: 44/48 without one).
  A fresh install from GitHub passed all 8 feature checks and gave the prose and four-user
  speeds above.

## v1.3.1 (2026-12-30)

The Hibana dashboard can install and update this recipe. Same weights, same engine, same
install steps.

- `hibana-recipe.json` describes the recipe, and two small scripts in `tools/` run
  `start.sh` for the dashboard. Installing by hand works as before.
- The engine and its settings did not change, so the v1.3.0 speeds below still stand.
- **Tested:** on a DGX Spark, the two scripts installed and ran the recipe, passed all
  feature checks and ran agent turns at 94.7 tok/s (median of 8 tasks). The first start
  took about 6 minutes, because it compiles the kernels. Installing from the dashboard
  itself was not tested before this release, and the quality tests were not repeated.

## v1.3.0 (2026-12-28)

Faster writing and prompt reading, and two fixes. Same weights, same install steps.
Tokens per second on one DGX Spark:

| | v1.2.0 | v1.3.0 |
|---|---:|---:|
| **Agent turns** | 81.7 | **93.7** |
| **Editing a file** | 120.1 | **144.6** |
| Chat | 63.8 | 72.6 |
| Code | 68.1 | 77.9 |
| Reasoning | 68.4 | 77.7 |
| Four users at once, total | 134.8 | 152.2 |
| Twelve users at once, total | 203.0 | 201.0 |
| Reading a 27K-token prompt | 4,207 | 5,165 |

- **Writing:** the output layer scans part of every word's weights, then scores the
  best 1,024 in full, and the routed experts run at the same time as the layer beside
  them. The second change is bit-exact.
- **Prompt reading:** faster kernels for prompts longer than 256 tokens.
- **Fixed:** a command that failed the same way several times could make the server tell
  the model to stop trying, as if you had refused it. Only real refusals count now. Tool
  schemas with two-digit hex escapes in a pattern now work. Both fixes are by
  [yahya010](https://github.com/yahya010) in Hibana ([#62](https://github.com/sharar-project/hibana/pull/62),
  [#56](https://github.com/sharar-project/hibana/pull/56)).
- **Tested:** all feature checks, and 58 of 60 quality questions. A test build with only
  the faster prompt reading passed 231 of 240 (v1.2.0: 234), and 43 of 48 long answers
  had no loop (v1.2.0: 47, Mistral's vLLM build: 44). The full quality, long-answer and
  952,604-token prompt tests were not repeated on the final version.

## v1.2.2 (2026-12-23)

Fixes a crash on some image requests. Same weights, same install steps.

- An image sent after some text could stop the engine when the model repeated that
  text, for example when it restated the question. Every request then failed until the
  server was restarted. The copy step could guess the image's placeholders as text.
  Thanks to @ozelidare for the report, the cause and the fix
  ([#6](https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark/issues/6)).
- Text requests are not affected, so the v1.2.0 speeds below still stand.
- On a second DGX Spark: v1.2.1 crashed on the first test image request. v1.2.2
  answered 16 of 16 image requests correctly, passed the feature checks and ran agent
  turns at about 80 tok/s.
- A clean install from GitHub passed the same image requests, the feature checks and a
  250,814-token prompt, and ran agent turns at 81.7 tok/s.
- The quality, long-answer and 952,604-token prompt tests were not repeated for this
  version.

## v1.2.1 (2026-12-23)

Fixes a slowdown in very long chats. Same weights, same install steps.

- Past 131,072 tokens, the copy step re-read most of the chat before every step. In a
  154,862-token chat on one DGX Spark, writing speed goes from about 16 to about
  54 tok/s (medians of four answers).
- Shorter chats are not affected, so the v1.2.0 speeds below still stand. A clean
  install of v1.2.1 ran agent turns at 80.5 tok/s (81.7 for v1.2.0).
- On a second DGX Spark: 234 of 240 quality questions passed and 1 of 48 long answers
  got stuck repeating, the same counts as v1.2.0.
- A clean install passed the feature checks and a 250,814-token prompt. The
  952,604-token prompt test was not repeated for this version.

## v1.2.0 (2026-12-22)

Faster file edits, up to 12 users at once, and lower memory use. Same weights, same
install steps. Both versions below ran on the same Spark.

| Tokens per second | v1.1.0 | v1.2.0 |
|---|---:|---:|
| **Editing a file** | 97.8 | **120.1** |
| **Twelve users at once, total** | 165.5 | **203.0** |
| Eight users at once, total | 176.5 | 178.5 |
| Agent turns | 81.1 | 81.7 |
| Chat | 60.7 | 63.8 |
| Code | 66.7 | 68.1 |
| Reasoning | 69.7 | 68.4 |

- When an answer repeats text from earlier in the chat, the repeated part is now
  copied, up to 8 tokens at a time. Every copied token is still checked exactly.
- Up to 12 requests run together, up from 8. With v1.1.0, some of 12 users waited up
  to 23 seconds for their first token. Now the longest wait is 0.6 seconds.
- Peak memory is 109 GiB, down from 113. `HIBANA_HOST_FLOOR_GIB` is now 14.
- Agent turns, chat, code and reasoning run at about the same speed as before. The
  small differences are within normal variation. The v1.1.0 agent figure combines its
  release test (79.9) with a new run beside v1.2.0 (83.8).
- Quality on the same 240 questions: 234, against 235 for v1.1.0 and 233 for
  Mistral's vLLM build. Of 48 answers of 4,096 tokens, 1 got stuck repeating, against
  3 for v1.1.0 and 4 for the vLLM build.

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
- The drafter picks its words faster. Every drafted token is still checked exactly.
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
