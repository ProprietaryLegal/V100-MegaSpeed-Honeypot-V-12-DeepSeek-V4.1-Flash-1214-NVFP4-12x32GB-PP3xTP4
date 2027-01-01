# Changes

## 2027-01-01: this repository holds our own build only

The package of December 28, 2026, on which this build ran before our engine, left the main branch. [Its last state](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/tree/17f5e027f460a7cef1cd5724d9f847789846ed95), with [its own changelog](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/blob/17f5e027f460a7cef1cd5724d9f847789846ed95/CHANGELOG.md) back to November 16. `run.sh` starts the build from here; it fetches version [5.1.1](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.1.1) of the engine, whose program is the one of 5.1. The front page is shorter; the details are in [docs/details.md](docs/details.md).

## 2027-01-01: version 5.1 of the engine: faster reading, faster writing, several people at once

At 128K one chat reads 16,474 tokens a second (15,239 before) and writes 373 on code (360); three chats together write 967 (916), eight of 32K 1,340 (999). New packs give the three boards 14, 15 and 11 layers instead of 14, 14 and 12. Both gave the same ten answers in our test. One chat runs about equally fast on both; three to eight chats writing together are 2 to 5 % faster on the new one. A pack from before goes on working. [Release notes](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/releases/tag/v5.1)

## 2026-12-30: version 4 of the engine

Version 4 accepts text only for DeepSeek. We tested it on four, eight and twelve cards. `scripts/deepseek.sh` makes the twelve-card text pack from DeepSeek’s own checkpoint. We measured speed and accuracy on our own engine on December 29, before version 4.

## 2026-12-29: the build runs on our own engine

DeepSeek-V4.1-Flash-1214 is served on twelve cards by the [V100 Megaspeed Honeypot engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine), one program in Rust with CUDA kernels, and no Python while it serves.

- one chat reads a prompt of 128K tokens at 15,239 tokens/s: the answer begins after 8.6 seconds
- one chat writes 360 tokens/s of code and 213 of prose at 128K, three together 916 and 561
- a next turn of 1,024 tokens in a chat of 128K begins to answer after 0.35 seconds

Public test sets on that engine the same day: HumanEval 98.2 %, HumanEval+ 93.3 %, MBPP 97.6 %, MBPP+ 83.3 %, GSM8K 96.2 %, MATH-500 97.0 %.
