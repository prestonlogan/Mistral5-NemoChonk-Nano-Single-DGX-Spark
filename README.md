<p align="center">
  <img alt="Mistral 5 Nano 95B on one DGX Spark: 107 tokens per second on agent turns, 4 times Mistral's vLLM build" src="media/header.jpg">
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> · <a href="#speed">Speed</a> · <a href="#quality">Quality</a> · <a href="CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <a href="https://x.com/iamprestonlogan"><img alt="Follow @iamprestonlogan on X" src="https://img.shields.io/badge/Follow-%40iamprestonlogan-000000?style=for-the-badge&logo=x&logoColor=white"></a>
</p>

# Mistral 5 Nano (NemoChonk 95B) on a Single NVIDIA DGX Spark

Run Mistral's [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(95B total, 7B active) on **one DGX Spark** at **107 tokens per second** on agent turns,
4 times the speed of Mistral's own vLLM build. It serves
an OpenAI-compatible API with the [Hibana](https://github.com/sharar-project/hibana)
engine.

Some of the published weights are used through smaller copies, and in testing the
answers were as good as the published model's. Long context (up to 1M tokens), image
input, tool calling, all reasoning levels and the model's own drafter all work.

## Quickstart

You need a DGX Spark with about 100 GB of free memory and 90 GB of free disk,
the CUDA 13 toolkit that ships with it, `git`, and
[uv](https://docs.astral.sh/uv/getting-started/installation/). Stop any other
model first.

```bash
git clone https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark.git
cd Mistral5-NemoChonk-Nano-Single-DGX-Spark
./start.sh             # installs, downloads the weights and starts the server
./tools/check.py       # tests chat, reasoning, tools, streaming, images and a long prompt
```

The first run downloads about 65 GB of weights and 8 GB of packages. After that,
starting takes about 100 seconds. `./stop.sh` stops the server.

The server listens on `http://127.0.0.1:8000/v1` and only on this machine. To
change that, copy `.env.example` to `.env` and edit it. There is no password, so
only open it to a network you trust. Already have the weights? Set `MODEL_PATH`.

### The uncensored version

The recipe can also run
[NemoChonk-Nano-95B-A7B-Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic),
synthetic0x's version of this model with most refusals removed. Put this in `.env` and
run `./stop.sh`, then `./start.sh`:

```bash
MODEL_VARIANT=uncensored
```

Only 73 of the 60,861 weights differ from Mistral's, so it downloads those (0.8 GB) and
its own smaller copies (1 GB) and shares the rest. The speed is the same. To go back, set
`MODEL_VARIANT=mistral`. It will answer requests Mistral's model turns down, so you decide
what is safe and legal to do with it.

The Hibana dashboard can also install and update this recipe. It reads
`hibana-recipe.json` and runs it behind llama-swap as `nemochonk-nano-95b-hibana`, always with Mistral's model.

## Speed

Measured with the same test scripts at the model card's sampling settings with high
reasoning. Tokens per second, higher is better. Each number is the best run of each setup;
every run is in [`bench/results`](bench/results). v1.5.0 ran on two DGX Sparks: the
one used for the vLLM column, and a second one that gave v1.4.0 numbers 0 to 7% lower.

| | Mistral's vLLM build | This recipe | Speedup |
|---|---:|---:|---:|
| **Agent turns** | 26.5 | **106.9** | 4.0× |
| Editing a file | 34.2 | **165.7** | 4.8× |
| Prose | not measured | **91.6** | |
| Chat | 19.8 | **90.7** | 4.6× |
| Code | 20.9 | **96.2** | 4.6× |
| Reasoning | 22.2 | **95.1** | 4.3× |
| Four users at once, total | 66.1 | **168.6** | 2.6× |
| Twelve users at once, total | 119.9 | **203.1** | 1.7× |
| Reading a long prompt (27K and 32K tokens) | 2,507 | **4,754** | 1.9× |

v1.5.0 mostly helps when several people or agents use the Spark together. Total tokens per
second, both versions on the same Spark:

| Users at once | v1.4.0 | v1.5.0 | Change |
|---|---:|---:|---:|
| 2 | 110.2 | **122.8** | +11% |
| 3 | 121.3 | **145.7** | +20% |
| 4 | 150.9 | **164.9** | +9% |
| 8 | 193.4 | **206.1** | +7% |
| 12 | 195.5 | **203.1** | +4% |

The first token of a short prompt arrives in 204 ms, against 452 ms.

An **agent turn** is one step of an AI agent: it reads what happened so far, then
calls a tool or replies. Most turns in this test are short tool calls, which are
easy for the drafter to predict, so they run faster than chat. When an agent
writes a long new file, expect something closer to the code speed. Editing a file
is the fastest case, because most of the text is copied from the original.

<details><summary><b>How this was measured</b></summary>

- **Agent turns:** `bench/bench_agent.py`, four coding tasks with tools, two turns each,
  one at a time. A run is the median of 8 tasks (4 in the last one here). This recipe: 106.0
  and 106.9 on the first Spark, installed fresh from GitHub. On the second Spark, 101.0 on the
  release build, and 104.1 and 103.0 on two builds before it with the same settings and
  weights. vLLM: one run.
- **Prose:** `bench/bench_prose.py`, 10 essays, stories, letters and explanations, each
  written to the end, one at a time. 91.6 on the first Spark, and 86.3 on the second; in both
  runs one answer stopped at the 6,000-token limit. 88.8 and 85.3 on the builds before it.
- **Chat, code, reasoning:** `bench/eval_suite.py --mode bench`, two prompts of each
  kind, 512 tokens each, averaged. This recipe: 7 runs (chat 85.2 to 90.7, code 92.6 to 96.2,
  reasoning 91.5 to 95.1). vLLM: two runs.
- **Editing a file:** `bench/bench_extra.py edit`, four files with one small change
  each, the whole file written back. Median of the edits in a run. Every edit was correct.
- **Four users:** part of `bench/eval_suite.py`, 384 tokens each, total output
  divided by wall time. Seven runs, 156.8 to 168.6.
- **The table by number of users:** 2 to 4 users write long prose, two waves each. 8 and 12
  are `bench/bench_extra.py users`, different requests started together, best of three waves.
- **Prompt reading:** prompt tokens divided by time to first token, nothing cached. The
  vLLM prompt was 27K tokens and this recipe's was 32K.
- **Setup:** v1.5.0 was measured on 2026-12-31. Agent turns, prose, chat and four users in
  the first table are from the first Spark. Editing, code, twelve users, prompt reading and
  the table by number of users are from the second, where v1.4.0 ran next to it. The vLLM build is the one Mistral published, with its drafter on, on the first Spark
  (editing and twelve users measured 2026-12-22, agent turns 2026-12-19, the rest
  2026-12-17).
- **Builds:** the release build has one fix that the builds before it lacked: those stopped
  when many prompts arrived together. Their files are named `before-fix` and `dev`.

Raw results are in [`bench/results`](bench/results).
</details>

## Quality

This recipe is **quality-matched, not bit-exact**. Some of the weights also get a
smaller 5-bit, 6-bit or 8-bit copy that is used while writing the answer, the output layer
scores only its best 256 candidate words in full, and some math runs in a different
order. Both setups got the same questions with the same seeds:

| Test | Mistral's vLLM build | This recipe |
|---|---:|---:|
| Math | 80/80 | 79/80 |
| Python code that must run and pass | 60/64 | 60/64 |
| Tool calling | 32/32 | 32/32 |
| Long answers without repetition loops | 31/32 | 32/32 |
| JSON, 32K needle, images, reasoning levels | 30/32 | 31/32 |
| **Total** | **233/240** | **234/240** |
| 4,096-token answers without a loop | 44/48 | 45/48 |

The 240 questions ran on the development build with the same settings and weights, before
the fix for many prompts at once. The release build was not asked them again, but it wrote the
4,096-token answers. The uncensored version got 238/240 on the release build.

Gaps this small can easily be chance, in either direction, and tests this size
cannot rule out a small real difference: v1.4.0 got 237 on the questions and 48/48 on the
4,096-token answers. The three answers flagged for v1.5.0 repeat some code lines or a phrase,
but they were not stuck and still made sense at the length limit.

<p align="center">
  <img alt="Drift from Mistral's published model, lower is better. Writing: 0.0089 in v1.3, 0.0079 in v1.4, 12% closer. Reading: 0.0124 in v1.3, 0.0104 in v1.4, 16% closer." src="media/quality.png">
</p>

On 3,072 fixed positions, next-token predictions differed from the published
build's by a mean KL of 0.0080 while writing and 0.0104 while reading the prompt
(v1.4.0: 0.0079 and 0.0104; v1.3.0: 0.0089 and 0.0124; lower is closer).
Two runs of the published build differ from each other by 0.010.

**In long agent sessions**, v1.4.0 stayed as close to the published build as that build is
to itself (not repeated for v1.5.0). This is the mean KL on 21,989 tokens the model wrote in five real coding-agent
sessions, each 32K to 39K tokens long (lower is closer):

| Place in the session | Published build vs itself | v1.3.0 | v1.4.0 |
|---|---:|---:|---:|
| First 10K tokens | 0.0036 | 0.0042 | **0.0037** |
| 10K to 20K | 0.0048 | 0.0051 | **0.0048** |
| 20K to 30K | 0.0087 | 0.0103 | **0.0081** |
| 30K to 39K | 0.0086 | 0.0099 | **0.0080** |
| **All** | **0.0073** | **0.0086** | **0.0070** |

The sessions were replayed, so this shows the difference at each token, not where a freely
running session would end up. They contain local files, so only the
[scores](bench/results/v1.4.0-agent-session-closeness.json) are published.

Drafted and copied tokens are always checked exactly, so they do not change the
output distribution. To use only 8-bit copies, put `HIBANA_NEMOCHONK_REQUANT_DIR=none`,
`HIBANA_NEMOCHONK_MXFP6_FAMILIES=none` and `HIBANA_NEMOCHONK_Q8_6BIT=0` in `.env`.
That is slower.

## Using it

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "NemoChonk-Nano-95B",
  "messages": [{"role": "user", "content": "What is 17*23?"}],
  "reasoning_effort": "high",
  "temperature": 1.0,
  "min_p": 0.005
}'
```

- **Sampling:** the model card recommends `temperature` 1.0, `top_p` 1.0 and
  `min_p` 0.005. Send `min_p` yourself; the server's default is 0.
- **Reasoning:** `reasoning_effort` can be `low`, `high` or `max`. The model has no
  thinking-off mode. Reasoning comes back in `reasoning_content`.
- **Short limits:** reasoning counts toward `max_tokens`, so a small limit can
  run out before the answer starts. Allow at least 1,024.
- **Tools and images** use the normal OpenAI fields. Send images as base64
  `data:` URLs.

## Memory

The server uses most of the Spark: the whole machine peaked at 109 GiB of its 123 GiB
in the v1.5.0 tests. A 984,749-token prompt worked. For more free memory, raise
`HIBANA_HOST_FLOOR_GIB` in `.env` (14 by default); that leaves less room for long or parallel chats. `start.sh` refuses to start with
less than 100 GiB available, and a watchdog stops the server if available memory falls
below 3 GiB, because a Spark that runs out of memory can freeze.

If Docker and the `busybox:1` image are present, `start.sh` also clears the file
cache first. It skips that step otherwise.

## What it runs

| Part | Version |
|---|---|
| Weights | `mistralai/NemoChonk-Nano-95B-A7B-Preview` @ `734979ee6f2e51b194a223139ce58b00f7a6dde2` |
| Uncensored weights | 73 weights from `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic` @ `10de1c683c072e9aa50965cd629faad8e1e76a1c`, only with `MODEL_VARIANT=uncensored` |
| Smaller copies | `gdp5.safetensors` from this repo's [v1.4.0 release](https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark/releases/tag/v1.4.0) and `mxfp6.safetensors` or `mxfp6-uncensored.safetensors` from [v1.5.0](https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark/releases/tag/v1.5.0) (2.3 GB), checked by SHA-256 |
| Engine | [prestonlogan/hibana](https://github.com/prestonlogan/hibana/tree/recipe/nemochonk-v1.5.1) @ `5d68d22216fdc2ccd6c173018b210697fd40839f`, a fork of Hibana |
| Kernel library | [b12x](https://github.com/local-inference-lab/flashinfer) @ `5c93d1018ecea3faacf9feacf222daf058a4e535` plus the one-line fix in `patches/` |
| PyTorch, CUDA | 2.13.0, 13.0 (every Python package is locked in the engine's `uv.lock`) |
| Tested on | NVIDIA driver 580.196.07 |

Hibana itself also supports this model since version 0.4.0. This recipe pins a
separate fork with its own kernels.

- `start.sh`, `stop.sh`: install, start and stop
- `hibana-recipe.json`, `tools/dashboard-*.sh`: the same install and start for the Hibana dashboard
- `.env.example`: address, port, which model, folders and limits
- `tools/fetch_uncensored.py`: gets the uncensored model's 73 weights
- `tools/engine.env`: every engine setting, with what it does
- `bench/`: the speed and quality tests and their results

## Credits and license

- [Hibana](https://github.com/sharar-project/hibana) by Chi-Chih Chang, Yahya Emara
  and contributors. One of the prompt-reading kernels here is adapted from Chi-Chih
  Chang's NemoChonk work.
- [spark.cu](https://github.com/andginja/spark.cu) by André Ginja (MIT). Parts of the
  prompt-reading kernel are adapted from it, and running the experts beside the other
  layers is an idea from its writing path.
- [NemoChonk-Nano-95B-A7B-Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic)
  by synthetic0x, the uncensored version.
- [b12x](https://github.com/local-inference-lab/flashinfer) by Luke Alonso.
- The prediction-difference test is adapted from
  [tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark)
  (Apache-2.0).

The files in this repo are under the [MIT License](LICENSE), except the adapted parts of
`bench/eval_kl_and_loops.py` and the b12x excerpt in `patches/`, which stay under
Apache-2.0. The weights are downloaded from Mistral, and the files of smaller copies are made from them.
Those, and the uncensored weights, all have
[Mistral's own license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).
Read it before commercial use: companies with over $1 billion in yearly revenue, and anyone
selling access to the model itself, need a separate license from Mistral.

Unofficial community recipe, not affiliated with Mistral AI, NVIDIA or the Hibana project.

More recipes for the same machine:
[Qwen4-35B](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark) and
[Qwen4-35B FP8](https://github.com/prestonlogan/Qwen4-35B-FP8-Single-DGX-Spark).
