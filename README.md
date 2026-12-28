# V100 Mega Speed Honeypot V-12: DeepSeek-V4.1-Flash-1214 on twelve V100-SXM2 32 GB cards, all routed experts from the NVFP4 pack (PP3 x TP4)

![V100 Mega Speed Honeypot V-12, DeepSeek V4.1 Flash on twelve V100s: at 128K it reads 10,652 tokens a second, writes 330 on code in one chat and 727 in three, and begins to answer a next turn after 0.45 seconds](docs/img/banner.png)

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

The number is the number of cards: [V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4), [V-8](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4), V-12. Until December 28, 2026 this build was called **Volta 12X AmPLIfy**. Old links lead here, and the model files keep that name on Hugging Face.

DeepSeek-V4.1-Flash-1214 served from twelve Tesla V100 cards: three pipeline stages of four tensor-parallel cards, all
15,360 routed experts in card memory (MXFP4 with the exact values of the NVFP4 source), eight slots for chats of up to 524,288 tokens, DSpark speculative decoding, and
vLLM's OpenAI and Anthropic APIs. The engine is PLI Labs' copy of [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), the
SM70 fork of vLLM; its whole source with every change of this build is in [`engine/src`](engine/src), the kernels are in [`kernels/`](kernels).

## Run it

```sh
sudo apt-get update && sudo apt-get install -y git          # Ubuntu 24.04
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4 honeypot-v-12
cd honeypot-v-12
sudo apt-get install -y $(cat config/apt-packages.txt)
scripts/install.sh                                          # check, compiler, engine, model, start, smoke test
```

The [converted model](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4) is ready to download.
`scripts/install.sh` builds the engine and 61 kernel libraries, then runs `scripts/model.sh` to download 415 GB and check each file against [its SHA-256](config/model.txt).
For the model alone, run `scripts/model.sh`. To convert the original checkpoint yourself, use `scripts/install.sh --convert`.

You need twelve V100-SXM2 32 GB on three NVLink boards of four, an NVIDIA driver from 550 to 580, twelve processor cores,
152 GiB of memory and about 450 GB of drive space, plus room for saved conversations ([what it needs](#what-it-needs)).
[RUNNING.md](RUNNING.md) covers each step, settings and troubleshooting.

If a kernel fails to build, gives wrong answers or runs slowly, see [LLM-README.md](LLM-README.md).

The December 27 benchmark used the installed three-stage engine. The benchmark used local copies of the model files.

We built the wheel and 61 libraries from a fresh checkout on Ubuntu 24.04.4 with existing CUDA toolkits. Both installer checks passed 44 card pairs, all six smoke tests passed and the CPU suite passed 41 tests. Compared with the benchmark package, all 58 libraries containing GPU code had matching GPU instruction listings. One host library was identical. The host code in `v41bt23_engram` and `k3s4_blas` differed, as did the compiler versions.

We used installed system packages and a mix of local and downloaded files checked against the published hashes. We did not repeat the full model download, original checkpoint conversion, optional configurations or the 48-case benchmark on the fresh checkout.

Weights: [LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4)
@ `cfb4d6fa`, made from [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
@ `8108c1f4` (MIT). The experts, dense weights, Engram table and drafter are converted from that pack by [`convert/`](convert).

## Speed

At 128K, one request wrote **329.8 tokens/s for code and 181.9 for prose**. Three requests wrote 727 and 423 tokens/s together. Four were slower than three. See the [full measurements](docs/speed-1214.md) for ranges and the cost of running more chats.

<!-- speed:begin -->
Conditions: DeepSeek-V4.1-Flash-1214 on twelve V100-SXM2 32 GB, 27 December 2026. Eight cards at 185 W and four at 200 W. Memory at 1,053 MHz on eight and 877.5 MHz on four. Greedy, thinking off, cold prompts, 1,024 output tokens. Medians of three runs.

**One request** (writing is the request's own output rate after its first token; reading is the prompt over the time to the first token):

| Context | Code: writing, tok/s | Prose: writing, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First token |
|---|---:|---:|---:|---:|---:|
| 1K | 312.0 | 169.2 | 3,182 | 3,283 | 0.3 s |
| 8K | 355.6 | 169.0 | 7,713 | 7,751 | 1.1 s |
| 32K | 325.9 | 164.1 | 10,186 | 10,173 | 3.2 s |
| 64K | 355.4 | 166.4 | 10,537 | 10,536 | 6.2 s |
| 128K | 329.8 | 181.9 | 10,652 | 10,637 | 12.3 s |
| 256K | 292.6 | 174.2 | 10,300 | 10,279 | 25.5 s |

**Several requests at once, 32K tokens each**, released together (each request's own writing rate, their sum, and the first tokens from the first to the last request):

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|
| 1 | 325.9 | 326 | 164.1 | 164 | 3.2 s |
| 2 | 267.9 to 319.2 | 587 | 145.8 to 160.7 | 306 | 5.4 to 6.5 s |
| 3 | 200.2 to 287.5 | 743 | 114.7 to 140.6 | 387 | 7.2 to 9.9 s |
| 4 | 122.9 to 177.5 | 604 | 58.6 to 69.6 | 258 | 9.0 to 13.6 s |
| 8 | in turn | - | 33.6 to 42.4 | 291 | 14.6 to 31.0 s |
<!-- speed:end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-1214-dark.svg">
  <img alt="Writing and reading speed of one request by prompt length, code and prose" src="docs/img/speed-1214-light.svg" width="880">
</picture>

[All 48 cases and ranges](docs/speed-1214.md) come from three runs on the serving port. Each case started with the hottest card at 68 °C or cooler. The figures are medians, including each position in a sorted list of request rates. We report a sum only when all writers overlapped for at least a second in every run. For charts alone, use `python3 docs/img/make_charts.py --1214 BENCH.jsonl --no-repo --svg-dir DIR`. See [the table generator](tools/speed_tables.py) for comparison and follow-up inputs. Without `--no-repo` it replaces the tables, including the file containing the ranges.

At eight concurrent 1K prompts, total writing fell from 704 to 447 tokens/s for code and from 392 to 246 for prose. With eight 8K or 32K code prompts, some answers finished before all eight began writing.

## Before and after this release

The December 24 run used 185 W on every card. On December 27 four cards had a 200 W limit and the other eight stayed at 185 W. Memory clocks were unchanged. The comparison includes both the software and power changes. December 24 used one run per case.

At 128K, writing gained 15.0% for code and 17.4% for prose with one request. With four requests the total fell by 14.6% and 26.2% respectively. The time until all four began answering fell from 54.9 to 50.0 seconds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-1214-change-dark.svg">
  <img alt="Reading and writing speed of one chat by prompt length, before and after this release" src="docs/img/speed-1214-change-light.svg" width="880">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-1214-chats-dark.svg">
  <img alt="What one to four chats write together at 128K tokens each, before and after this release" src="docs/img/speed-1214-chats-light.svg" width="880">
</picture>

<!-- change:begin -->
**One chat**, Dec 24 -> Dec 27:

| Context | Reading, tok/s | Writing code, tok/s | Writing prose, tok/s | First token, code prompt |
|---|---:|---:|---:|---:|
| 1K | 2,191 -> 3,182 (+45.2 %) | 274 -> 312 (+14.1 %) | 146 -> 169 (+15.9 %) | 0.47 -> 0.32 s |
| 8K | 6,348 -> 7,713 (+21.5 %) | 308 -> 356 (+15.6 %) | 146 -> 169 (+15.7 %) | 1.29 -> 1.06 s |
| 32K | 9,062 -> 10,186 (+12.4 %) | 284 -> 326 (+14.9 %) | 142 -> 164 (+16.0 %) | 3.62 -> 3.22 s |
| 64K | 9,543 -> 10,537 (+10.4 %) | 310 -> 355 (+14.7 %) | 142 -> 166 (+17.0 %) | 6.87 -> 6.22 s |
| 128K | 9,715 -> 10,652 (+9.6 %) | 287 -> 330 (+15.0 %) | 155 -> 182 (+17.4 %) | 13.49 -> 12.30 s |
| 256K | 9,442 -> 10,300 (+9.1 %) | 252 -> 293 (+16.1 %) | 148 -> 174 (+17.9 %) | 27.76 -> 25.45 s |

**Several chats at once, 128K tokens each**:

| Chats | Code: sum, tok/s | Prose: sum, tok/s | Last first token |
|---|---:|---:|---:|
| 1 | 287 -> 330 (+15.0 %) | 155 -> 182 (+17.4 %) | 13.5 -> 12.3 s |
| 2 | 503 -> 586 (+16.5 %) | 285 -> 336 (+17.9 %) | 27.2 -> 24.8 s |
| 3 | 652 -> 727 (+11.7 %) | 381 -> 423 (+10.9 %) | 40.9 -> 37.3 s |
| 4 | 695 -> 594 (-14.6 %) | 393 -> 290 (-26.2 %) | 54.9 -> 50.0 s |
<!-- change:end -->

**Follow-ups.** Two public chats began with 131,072 tokens each. Each then added two 1,024-token turns and two 4,096-token turns. For the shorter turns, median time to first token fell from 0.52 to 0.45 seconds (0.431–0.491). For the longer turns it fell from 1.00 to 0.84 seconds (0.831–0.853). All ten answer digests matched December 24 in all three runs. The twelve cards used 48.86 kJ for those ten requests on December 24 and a median 43.81 kJ on December 27 (43.30–44.19 kJ).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-1214-followup-dark.svg">
  <img alt="Seconds to the first word of a follow-up in a long chat, and the energy of the whole test, before and after this release" src="docs/img/speed-1214-followup-light.svg" width="880">
</picture>

**What changed.** The server prepares inputs for the next round earlier, reuses chat encoding work and shares graph memory across slots. New kernels handle prompt attention, normalization, expert weights and the drafter’s choices. The [kernel guide](LLM-README.md) explains which switches select them.

### Reading beside chats that write

One chat reads 128,000 tokens while one to three others write prose, code and legal text in that order. The first four laps ran with read slicing on, off, off and on. The overlapping portions of all answers matched. A separate third run with slicing on measured the spread in pauses.

|Writers|Read slices|Read (s)|Writing sum (tok/s)|Longest pause (ms)|
|---:|---|---:|---:|---:|
|1|off|20.11–20.14|55.4–55.7|897–900|
|1|on|14.2–14.37|71.4–72.2|61–149|
|2|off|20.9–20.93|168.2–168.6|911–912|
|2|on|16.68–16.82|195.3–198|68–148|
|3|off|21.79–21.91|210.4–212.3|921–923|
|3|on|20.78–21|206.2–208.6|73–79|

With three writers, slicing reduced the worst pause from 923 to 79 ms. Total writing fell slightly. The highest measured total with slicing was 208.6 tokens/s, below the lowest without it at 210.4.

The earlier [five-stage experiment](options/prefill-five-stages/README.md) has not been qualified with these changes. Its sampled answer quality remains unestablished. The December 24 RealMark and random-prompt tests were not repeated.

## What it needs

- Twelve V100-SXM2 32 GB cards as three NVLink boards of four. Tensor parallelism stays inside a board; the two pipeline
  hand-offs go over PCIe. Cooling that holds every card under load: a hot card throttles and slows the whole pipeline.
- Optional: a higher memory clock, on cards that pass its tests. How ours is set and checked at boot, and the card that failed: [v100-memory-clock](https://github.com/ProprietaryLegal/v100-memory-clock).
- PCIe ACS redirect cleared above the cards (with it set, card-to-card copies hang). On our host, direct copies between
  cards behind two different PCIe root ports lost about 1 % of the words with no error; `NCCL_P2P_LEVEL=PXB` keeps direct
  copies inside a switch and sends the other hand-off through host memory. `scripts/check.sh` compares full messages between the cards of your machine. The rank order inside a board is part of the arithmetic (large sums are added in FP16
  by rank): `scripts/cards.py` keeps it fixed.
- An NVIDIA driver from 550 to 580 (580 is the last series for the V100), twelve processor cores, 152 GiB of memory, and drive space: 30 GB for the build,
  415 GB for the model and up to 430 GB for saved conversations. Allow another 432 GB for the 429 GB checkpoint if you use `--convert`. The compiler (CUDA 12.8, 12.6 and 12.4) and Python packages come with the scripts.
- Volta has FP16 tensor cores only: every 4-bit format is decoded in software, including the MXFP4 layout used here.

## How it works

- Layers 0-13, 14-27 and 28-39 on the three boards, the cuts of PLI Labs' 1Cat-vLLM pull request
  [#1031](https://github.com/1CatAI/1Cat-vLLM/pull/1031). The first stage holds the embedding and the Engram of layers 1
  and 14; the last the drafter, the head and a mirror of KV source 20. 5,376 / 5,376 / 4,608 routed experts by stage, none
  in host memory.
- Eight slots keep eight conversations warm; a chat's next turn reads only what it added. Eight chats of 524,272 tokens each fit at once: the fullest card used 30,593 of the 31,998 MiB we allow it, at 75 C at most. A conversation store saves
  finished prompts to host memory and disk and restores them later.
- Custom SM70 kernels for the six-row decode step (the drafter's five rows plus one) and for 4,096-row prompt chunks:
  experts, router, attention, the sparse index and its top-512 selection, the mHC transition. The [default configuration](config/engine.env) selects the optimized paths ([kit README](kit/PP3KIT23-over-cut/README.md)).
- Data between cards goes by our own kernels where they beat NCCL, checked word for word on the cards; where two boards sit
  behind different PCIe root ports it goes through host memory, never directly.

## What is in this repository

| Folder | What it is |
|---|---|
| [`engine/src`](engine/src) | the engine that serves, whole: 1Cat-vLLM with every change of this build, the conversation store included ([engine/README.md](engine/README.md)) |
| [`kernels/`](kernels) | the source of the 61 kernel libraries, the table of their build flags and one program that builds them |
| [`convert/`](convert) | from the public checkpoint to the files the server reads |
| [`scripts/`](scripts), [`config/`](config) | install, start, stop, smoke test; settings, switches, checksums |
| [`docs/`](docs), [`tools/`](tools), [`tests/`](tests) | measurements, history, our judges and probes. `make test` runs their CPU tests |
| [`kit/`](kit) | history: each release's changes as a set of files. Nothing in it is needed to run the build; the [kit notes](kit/PP3KIT23-over-cut/README.md) describe the changes |
| [`options/prefill-five-stages`](options/prefill-five-stages/README.md) | the experimental option above |

## Quality, as tested on 1214

The previous 1214 checks reproduced seven long reference answers and verified the conversation store and prefix cache. On December 27 all ten answers in the follow-up test matched their earlier digests in every run. No benchmark set for answer quality has been run on 1214; the published scores below are of the 1017 build.

## Limits

The saved-chat store ignores `cache_salt`. Use separate server processes and store directories for callers who require isolation. An unusable longer match can hide a shorter usable one. Allow pending writes to complete before shutdown.

- **A bare "Hi" often gets a broken answer.** Without a system prompt, 17 of 36 short greetings in the December 24 test came back with stray line breaks or tags ("Hi" 9 of
  12, "Hello" 8 of 12, "Good morning" 0 of 12; 2026-12-24). This is a fault of the 1214 weights, not of the installation: others report it on other engines,
  [sglang #58929](https://github.com/sgl-project/sglang/pull/58929) and [vLLM #77409](https://github.com/vllm-project/vllm/pull/77409), both open on that day. Longer first
  messages are the way round it: with the same model on other cards of ours, our check marked none of 94 prompts of 20 tokens or more as broken and left two open.
  This build has no fix for it.
- Prompts released together share one reading speed, so the last first token waits for all of them (see the tables).
- A cached or restored turn is not token-identical to a cold read of the same text: the new rows are read in another
  chunk, so the four-card sums round in another order.
- A burst of short requests can leave a queue of saved chats in host memory. Stop new traffic before running `scripts/stop.sh`. The script waits for the workers to finish saving and checks the shutdown receipt.
- Hours-long serving under load, and slot counts above eight, are not measured.
- Answer quality in use is not established beyond the checks above.

## Related builds and research

[Volta Max uPLIft](https://github.com/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-NVFP4-8xV100-SXM2-PP2xTP4) ·
[Volta Full NVFP4](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100) ·
[Volta sPLIt](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017) ·
[volta-v100-research](https://github.com/ProprietaryLegal/volta-v100-research)

## Work with PLI Labs

[PLI Labs](https://proprietarylegal.ai/labs.html) is the open research arm of Proprietary Legal Intelligence, which builds
AI around an organization's own work product and runs it privately on hardware it owns. For private, on-prem LLM
serving of your own, from the hardware to the measured stack: [proprietarylegal.ai](https://proprietarylegal.ai).

## Licence and credits

Original documentation and code are Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); the engine is 1Cat-vLLM and vLLM with our changes and
keeps their licence, and parts of it have their own ([LICENSES](LICENSES)). Thanks to DeepSeek (the model, the drafter, the Engram design, the 1214
encoder), LibertAIDAI (the 1214 NVFP4 pack), NVIDIA (the 1017 NVFP4 pack), 1CatAI and the authors of 1Cat-vLLM's SM70
work, Dennis Vertzyas ([v100-skinny](https://github.com/dnv2003/v100-skinny)), ISTA-DASLab, ggml, OpenMMLab and the vLLM
project. Every source: [CREDITS.md](CREDITS.md).

## The 1017 build (legacy)

Until 2026-12-16 this build served DeepSeek-V4.1-Flash-1017 (NVIDIA's NVFP4 experts with the ISTA-DASLab GGUF, four
slots, 175 W; kit 11 at the end). It measured 135 to 138 tok/s for one request on fresh text and 324 to 329 tok/s summed
over four, read cold prompts of 60K to 426K tokens at 4,300 to 4,760 tok/s, and scored 92.7 on HumanEval+, 97.0 on
MATH-500 and 86.4 on MMLU-Pro (community sets, run on 1017 only). Its full page, release history, measurements and
benchmarks are in [docs/legacy-1017.md](docs/legacy-1017.md).
