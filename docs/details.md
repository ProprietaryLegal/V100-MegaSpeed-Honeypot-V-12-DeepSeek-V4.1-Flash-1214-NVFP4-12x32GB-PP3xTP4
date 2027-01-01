# V-12 in detail: DeepSeek V4.1 Flash on twelve V100s

[Back to the front page](../README.md) · [Then and now](#then-and-now) · [Run it](#run-it) · [Speed](#speed) · [Quality](#quality) · [Limits](#limits) · [Before our engine](#before-our-engine)

The number in the name is the number of cards. Until December 28, 2026 this build was called **Volta 12X AmPLIfy**. Old links lead here, on Hugging Face too.

Since December 29, 2026 it runs on our own engine, the [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine): one program in Rust with CUDA kernels for the V100, and no Python while it serves. It runs DeepSeek-V4.1-Flash-1214 on three boards of four cards, with all 15,360 routed experts in card memory as DeepSeek published them, DeepSeek's own drafter, and the OpenAI and Anthropic APIs. Attention and the shared experts are rounded to 8 and 5 bits.

## Then and now

Then is this page as it stood on December 28, 2026, at the hour of our last Reddit post (figures of December 27). Now is version 5.1 of the engine, January 1, 2027. The same twelve cards, eight at 185 W and four at 200 W, memory at 1,053 MHz on eight and 877.5 MHz on four; greedy, thinking off, prompts the server had never seen, 1,024 tokens of answer.

**One chat**, tokens a second, then → now:

| Prompt | Reads | Writes code | Writes prose | First word after |
|---|---:|---:|---:|---:|
| 1K | 3,182 → 3,886 | 312 → 445 | 169 → 208 | 0.32 → 0.26 s |
| 8K | 7,713 → 9,062 | 356 → 467 | 169 → 226 | 1.06 → 0.90 s |
| 32K | 10,186 → 13,950 | 326 → 421 | 164 → 227 | 3.22 → 2.35 s |
| 64K | 10,537 → 15,653 | 355 → 433 | 166 → 216 | 6.22 → 4.19 s |
| 128K | 10,652 → 16,474 | 330 → 373 | 182 → 222 | 12.3 → 7.96 s |
| 256K | 10,300 → 16,336 | 293 → 399 | 174 → 215 | 25.5 → 16.0 s |

**Several chats at once**, tokens a second together, then → now:

| Chats | Code, 32K each | Prose, 32K each | Code, 128K each | Prose, 128K each |
|---|---:|---:|---:|---:|
| 2 | 587 → 793 | 306 → 459 | 586 → 719 | 336 → 448 |
| 3 | 743 → 1,081 | 387 → 616 | 727 → 967 | 423 → 608 |
| 4 | 604 → 1,083 | 258 → 617 | 594 → 967 | 290 → 609 |
| 8 | not together → 1,340 | 291 → 995 | – | – |

**The next turn** of a chat of 131,072 tokens began after 0.45 → 0.33 s with 1,024 new tokens, and after 0.84 → 0.70 s with 4,096.

One release lies between the two, later on December 28 and still before our engine: it read 128K at 14,577 tokens a second and wrote code at 373 after 8K ([its figures](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/docs/speed-1214.md)).

## Run it

`run.sh` fetches the engine in the version that the file [ENGINE](../ENGINE) names and starts its [`scripts/deepseek.sh`](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/scripts/deepseek.sh). That script builds the engine, fetches DeepSeek's weights, checks every file, packs them for the cards and starts the server. To update: stop the server, `git pull`, and the same line again.

- **Memory.** At the first start it asks where the n-gram tables shall lie: in 203 GB of locked memory (`ulimit -l unlimited`), or on the drive, which is slower. [How much memory it needs](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/deepseek-engram.md).
- **Settings** go in front of the line: `PORT`, `CHATS` (8), `LONGEST` (524,288 tokens a chat), `ENGRAM=memory` or `drive`, `HONEYPOT_HOME` for the weights and packs, `CUDA` for the toolkit, `OPTIONS` for anything else the server takes.
- **Pictures.** With `PICTURES=1` it [reads pictures too](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/deepseek-pictures.md).
- **A pack from before version 5.1 goes on working.** New packs give the three boards 14, 15 and 11 layers instead of 14, 14 and 12. Both gave the same ten answers in our test. One chat runs about equally fast on both; three to eight chats writing together are 2 to 5 % faster on the new one. [How to change an old pack](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/crates/deepseek/README.md#a-twelve-card-pack-from-before-version-51).

**What was tried.** On December 29 we cloned the engine afresh, built it and started it with its `scripts/deepseek.sh` on our twelve cards. It answered over both APIs, held a Claude Code session, stopped cleanly, and no card reported an error. On January 1, 2027 we made the whole pack anew from DeepSeek's published files with the packer of version 5.1: its weights are those of the pack our figures were taken with, checksum by checksum. Only the 510 GB download has not been tried with it.

## Speed

Measured on January 1, 2027 with [version 5.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.1) of the engine.

A prompt of 128K tokens is read at **16,474 tokens/s**: the answer begins after 8.0 seconds. One chat of that length then writes **373 tokens/s of code or 222 of prose**; three together write 967 and 608. Eight chats of 32K tokens each write **1,340 tokens/s of code** together, or 995 of prose. A next turn with 1,024 new tokens begins to answer after **0.33 seconds**. [Every figure](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/deepseek-bench.md).

Conditions: twelve V100-SXM2 32 GB, 1 January 2027, over HTTP. Eight cards at 185 W and four at 200 W. Memory at 1,053 MHz on eight ([how](https://github.com/ProprietaryLegal/v100-memory-clock)) and 877.5 MHz on four. Greedy, thinking off, prompts the server has never seen, 1,024 output tokens. Each figure is the middle of two runs, the next turn of eight.

**One chat:**

| Prompt | Reads, tok/s | Writes code, tok/s | Writes prose, tok/s | First word after |
|---|---:|---:|---:|---:|
| 1K | 3,886 | 445 | 208 | 0.26 s |
| 8K | 9,062 | 467 | 226 | 0.90 s |
| 32K | 13,950 | 421 | 227 | 2.35 s |
| 64K | 15,653 | 433 | 216 | 4.19 s |
| 128K | 16,474 | 373 | 222 | 7.96 s |
| 256K | 16,336 | 399 | 215 | 16.0 s |

**Several chats at once, 32K tokens each:**

| Chats | Code, together, tok/s | Prose, together, tok/s | Reads, tok/s | Last first word |
|---|---:|---:|---:|---:|
| 2 | 793 | 459 | 13,788 | 4.75 s |
| 3 | 1,081 | 616 | 13,711 | 7.17 s |
| 4 | 1,083 | 617 | 13,677 | 9.58 s |
| 8 | 1,340 | 995 | 13,604 | 19.3 s |

**Several chats at once, 128K tokens each:**

| Chats | Code, together, tok/s | Prose, together, tok/s | Reads, tok/s | Last first word |
|---|---:|---:|---:|---:|
| 2 | 719 | 448 | 16,415 | 16.0 s |
| 3 | 967 | 608 | 16,412 | 24.0 s |
| 4 | 967 | 609 | 16,387 | 32.0 s |

**Beside a long read:** one chat reads 128,000 tokens while others write.

| Writers | The read takes | They write, together, tok/s | Longest pause |
|---|---:|---:|---:|
| 1 | 10.0 s | 113 | 46 ms |
| 2 | 11.9 s | 301 | 56 ms |
| 3 | 13.0 s | 351 | 52 ms |

## Quality

Public test sets on our own engine, December 29, 2026: the twelve cards, thinking on, temperature 0, eight questions at a time.

| HumanEval | HumanEval+ | MBPP | MBPP+ | GSM8K | MATH-500 |
|---:|---:|---:|---:|---:|---:|
| 98.2 % | 93.3 % | 97.6 % | 83.3 % | 96.2 % | 97.0 % |

GSM8K is all 1,319 questions, 8-shot, strict match. [How they were run](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/deepseek-bench.md#public-test-sets).

## Limits

- For the quality of its answers we have the test sets above and nothing more. On one short prompt we checked all forty layers against DeepSeek's own code.
- It keeps chats on the cards only. It has no store for finished DeepSeek chats in memory or on disk.
- The script starts with eight chats of up to 524,288 tokens each. We measured speed through 256K. In [one longer test](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/deepseek-bench.md#one-very-long-chat) the engine read 478,156 tokens in 33.3 seconds and found all five hidden lines. The next turn began after 0.13 seconds.
- **A bare "Hi" often gets a broken answer.** Without a system prompt, 17 of 36 short greetings in a test of December 24, 2026 came back with stray line breaks or tags ("Hi" 9 of 12, "Hello" 8 of 12, "Good morning" 0 of 12). This is a fault of the 1214 weights: others report it on other engines, [sglang #58929](https://github.com/sgl-project/sglang/pull/58929) and [vLLM #77409](https://github.com/vllm-project/vllm/pull/77409). Longer first messages are the way round it.
- Three boards with NVLink inside each. Between the boards it goes over PCIe. Cooling has to hold every card under load: a hot card throttles and slows all twelve.

## Before our engine

Until December 29, 2026 this build ran as a package on another server, with our kernels. It left the main branch on January 1, 2027. Its last state, with its source, scripts, measurements and history, is [here](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/tree/17f5e027f460a7cef1cd5724d9f847789846ed95).

- It can do one thing that our engine cannot do yet: save finished chats to memory and disk and bring them back later.
- The [converted weights on Hugging Face](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4) (415 GB) are for that package. Our engine makes its own pack from DeepSeek's files.
- [How it ran](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/RUNNING.md), [its kernels](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/LLM-README.md), [its speeds](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/docs/speed-1214.md), and [the build for DeepSeek's October model](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/docs/legacy-1017.md), which it served until December 16.

Earlier builds of ours for the October model, superseded: [Volta Max uPLIft](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/tree/7ccbffd782da9239582e56ce165b01593d6fe71e) · [Volta Full NVFP4](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100) · [Volta sPLIt](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017). Research: [volta-v100-research](https://github.com/ProprietaryLegal/volta-v100-research).
