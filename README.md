# V100 Megaspeed Honeypot V-12: DeepSeek V4.1 Flash on twelve V100s

![V100 Megaspeed Honeypot V-12, DeepSeek V4.1 Flash on twelve V100s: at 128K it reads 16,474 tokens a second, writes 373 on code in one chat; eight chats of 32K together write 1,340; it begins to answer a next turn after 0.33 seconds](docs/img/banner.png)

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

DeepSeek-V4.1-Flash-1214 on three boards of four used Tesla V100s, with all 15,360 experts in card memory in DeepSeek's own 4 bits. It runs on [our own engine](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine) in Rust and CUDA, with DeepSeek's drafter, tools, pictures if you ask for them, and the OpenAI and Anthropic APIs.

<picture>
  <source media="(max-width: 600px)" srcset="docs/img/then-now-narrow.png">
  <img alt="Then and now, DeepSeek V4.1 Flash on the same twelve V100s. On December 28, 2026, the day of our last Reddit post: reading a 128K prompt 10,652 tokens a second, writing code 356 in one chat and 604 in four, the next turn after 0.45 seconds. Now: 16,474, 467, 1,083 and 0.33 seconds" src="docs/img/then-now.png" width="100%">
</picture>

## Run it

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4 honeypot-v-12
cd honeypot-v-12
./run.sh 0 1 2 3 4 5 6 7 8 9 10 11      # as nvidia-smi numbers them, four per NVLink board
```

`run.sh` fetches and builds the engine, downloads DeepSeek's weights (510 GB), checks every file, packs them for the cards and serves on 127.0.0.1:8000. Put `PICTURES=1` in front to read pictures.

You need twelve V100-SXM2 32 GB on three NVLink boards of four, NVIDIA driver 570 to 580, the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive), g++ 13, Rust with `rustup`, Python 3.9 or later, and 1.1 TB of disk. [Memory, settings and updates](docs/details.md#run-it).

## Speed

| Prompt | Reads | Writes code | Writes prose | First word after |
|---|---:|---:|---:|---:|
| 1K | 3,886 | 445 | 208 | 0.26 s |
| 8K | 9,062 | 467 | 226 | 0.90 s |
| 32K | 13,950 | 421 | 227 | 2.35 s |
| 128K | 16,474 | 373 | 222 | 7.96 s |

Tokens a second, one chat, January 1, 2027. Eight chats of 32K write 1,340 of code together. [Every figure, and how it was measured](docs/details.md#speed).

On public tests it solves 98.2 % of HumanEval, 97.0 % of MATH-500 and 96.2 % of GSM8K. [All six](docs/details.md#quality).

## Good to know

- We built the engine from a fresh clone and started it on our own twelve cards. The 510 GB download is the one step not tried.
- A bare "Hi" without a system prompt often gets a broken answer. That is a fault of the 1214 weights.
- Finished chats stay on the cards only, as long as there is room. No login unless you set one, and no TLS.

## More

[Details](docs/details.md) · [Changes](CHANGELOG.md) · [Asking it over HTTP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine/blob/main/docs/http.md) · [How we built the first version](https://proprietarylegal.github.io/volta-v100-research/posts/volta-12x-amplify.html)

DeepSeek on fewer cards: [V-8 FP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4) and [V-8](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4) on eight, [V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4) on four.

<a id="run-the-package"></a><a id="speed-of-the-package"></a><a id="what-it-needs"></a>The package of December 28, from before our engine, for the [converted weights on Hugging Face](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4): [its last state](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4/tree/17f5e027f460a7cef1cd5724d9f847789846ed95).

## Work with PLI Labs

[PLI Labs](https://proprietarylegal.ai/labs.html) is the open research arm of Proprietary Legal Intelligence, which builds
AI around an organization's own work product and runs it privately on hardware it owns. For private, on-prem LLM
serving of your own, from the hardware to the measured stack: [proprietarylegal.ai](https://proprietarylegal.ai).

## Credits and licence

[Apache License 2.0](LICENSE). The model, its drafter and its n-gram design are DeepSeek's ([MIT](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)). Whose work is in the engine: [its credits](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-Engine#credits). Thanks to 1CatAI, on whose server this build began, to the vLLM project, Dennis Vertzyas ([v100-skinny](https://github.com/dnv2003/v100-skinny)), LibertAIDAI, NVIDIA, ISTA-DASLab, ggml and OpenMMLab.
