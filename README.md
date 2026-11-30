# GPU GPT-2: a predictive text editor on an iCEBreaker FPGA

A tiny word-level **GPT-2** runs on a RISC-V soft CPU (PicoRV32, RV32IM, 12 MHz). Every matrix goes to the accelerator on the iCE40UP5K, the "GPU" of this SoC. In **v2** that is a tiled INT4 SIMD engine that streams packed weights straight from SPRAM, and the model is trained on stories plus everyday conversations. You type with a **PmodJSTK2** joystick on an on-screen keyboard shown over HDMI. After every word the model runs one forward pass and scores its whole vocabulary. While you type letters, the CPU filters those scores by your prefix and shows the **three best next words**, like an iPhone QuickType bar.

## Demo (v2 on the board)

### 1. Predictive typing: suggestions before any letter, UBTN accepts the best word
![predictive typing](gifs/01-predictive-typing.gif)

### 2. PmodJSTK2: move over the keyboard, click letters, click a suggestion, DEL, punctuation
![joystick keyboard](gifs/02-joystick-keyboard.gif)

### 3. JSTK2 trigger = backspace (letters, then whole words with KV-cache rollback), unknown words kept as typed
![backspace and unknown words](gifs/03-backspace-and-unknown-words.gif)

### 4. A longer conversation, including the context re-window when 16 words are used, then CLEAR
![conversation with re-window](gifs/04-long-conversation-rewindow.gif)

*Every frame is the board's own screen: the 40x25 text memory the CPU wrote, mirrored over USB and rendered with the same font ROM and colours as the HDMI video hardware (a pixel reconstruction, not a camera recording). Inputs were sent over the USB UART remote-key channel, which the firmware handles exactly like the physical joystick, trigger and UBTN. The caption bar names the physical input and the real time the board took; waits longer than 2.2 s are shortened and labelled with their real length.*

## v2: INT4 SIMD matrix engine and an everyday-conversation model

Version 2 replaces the per-row dot-product path with a **tiled, weight-streaming INT4 matrix-vector engine** and retrains the model on far more text, weighted toward the words people use in everyday conversation. The re-window step is unchanged: when the 16-word context fills, the editor still refills it with the last 10 words, which now takes about 0.7 s instead of 2.9 s.

### The engine (`soc/rtl/accel_mv.v`)

The input vector is loaded once per layer into the accelerator's 8 scratch banks and stays there (tiling: x is stationary). The weights are stored in SPRAM as packed INT4, eight per 32-bit word, and the engine reads them itself, one word per cycle. Each word feeds all eight MAC lanes at once (SIMD across the K dimension), the lanes are summed, and the int32 result of each row is written back to SPRAM. While the engine owns the SPRAM port, the CPU's next fetch simply waits (`soc/rtl/soc.v`, `MATVEC=1`), so the firmware issues one command per matrix instead of one per row and never copies weights. A row of 64 weights costs 11 cycles (8 streaming, 2 pipeline, 1 write-back). The legacy dot command is removed in this build (`DOT=0`), which frees enough logic that v2 uses fewer LCs than v1.

### The model

| | v1 | v2 |
|---|---|---|
| Training text | TinyStories validation, 4.9 M tokens | TinyStories V2 train (300 MB) plus SODA dialogues (440 k conversations), 131 M tokens, sampled 50/50 |
| Vocabulary | 768 words, 91.7% coverage | 1,536 words, 94.3% coverage, conversation counts weighted ×2 |
| Layers, d, MLP, heads, context | 1, 64, 128, 4, 16 | 2, 64, 128, 4, 16 |
| Parameters | 83,776 | 166,400 |
| Weights | INT8 per-row scale | INT4 per-row scale, 8 k steps of quantization-aware fine-tuning |
| Weight and scale bytes | 94 KB | 91 KB for twice the parameters |

The 768 words that are new in v2 include yeah, hey, thanks, alright, fine and awesome, contractions such as I've, I'll, what's, we're and you'll, and conversational words like definitely, appreciate, lately, busy and tough. Training took 21 minutes on a laptop CPU.

### Results

| Check | Kind | v1 | v2 |
|---|---|---|---|
| top-3 next word, held-out stories (same windows, real words only) | host | 56.3% | 55.3% (INT4) |
| top-3 next word, held-out everyday dialogue (same windows) | host | 25.3% | **50.4%** (INT4) |
| typing a 49-token conversation, keystrokes needed vs 176 characters | **physical board** | 85 (52% saved) | **69 (61% saved)** |
| words picked before typing any letter | physical board | 20 of 39 | 25 of 39 |
| engine vs CPU on 1,728 real model rows at boot | physical board | n/a | 0 mismatches |
| one forward pass (whole model, all 2,432 rows) | physical board | 288 to 302 ms | 59 to 96 ms (engine 2.3 ms of it) |
| key press to new suggestions on screen | physical board | 0.38 s | 0.20 s |
| context re-window (10 tokens) | physical board | about 3.0 s | about 0.79 s |
| firmware C vs Python integer reference | native build | 1,024 / 1,024 | 1,024 / 1,024 identical top-3 |
| engine unit test (random INT4 x INT8, K 8 to 256, up to 97 rows, extremes, error paths) | Icarus | | 452 / 452 and 451 / 451 (DOT=1, DOT=0) |
| baseline accelerator regression (untouched v0 engine) | Icarus | | PASS, 33,679 cycles (unchanged) |
| utilisation | nextpnr | 4,891 / 5,280 LC | **4,757 / 5,280 LC**, 30/30 EBR, 8/8 DSP, 4/4 SPRAM |
| timing (post-route estimate) | nextpnr | pixel 29.2, CPU 25.6 MHz | pixel 27.75 (target 25.14), CPU 23.5 MHz (target 12) |

The story accuracy dropped by about one point, which is the accuracy cost of INT4 and of sharing a small model between two kinds of text. Everyday conversation doubled. With the engine, the matrix work is only about 3% of each forward pass. The rest is CPU arithmetic (LayerNorm, softmax, 64-bit requantization) on the 12 MHz PicoRV32, which is where any further speed-up would come from. On the screen the model is shown as `INT4 MV8`.

### Build and flash v2

```sh
cd soc
curl -L -r 0-299999999 -o ts.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
curl -L -o soda.parquet https://huggingface.co/api/datasets/allenai/soda/parquet/default/train/0.parquet
venv/bin/python gpu_gpt2/train_word2.py --stories ts.txt --dialogs soda.parquet --vocab 1536 --layers 2 --ff 128 --out gpu_gpt2/out-v2
venv/bin/python gpu_gpt2/quantize_word4.py gpu_gpt2/out-v2 --out gpu_gpt2/q4-v2
iverilog -g2012 -s mv_tb -Pmv_tb.DOT=0 -o mv rtl/accel_mv.v tests/mv_tb.v && vvp mv   # engine unit test
python3 scripts/build_gpu2.py --model-dir gpu_gpt2/q4-v2                                # native check + bitstream
iceprog -o 0x180000 evidence/gpu-gpt2-v2-2026-11-29/app-flash.bin && iceprog evidence/gpu-gpt2-v2-2026-11-29/gpu2-8.bin
python3 scripts/demo_gpu2.py /dev/cu.usbserial-XXXX1 conversation.jsonl                 # typing benchmark
python3 scripts/record_session.py /dev/cu.usbserial-XXXX1 demo/plan-editor.json demo/editor-session.jsonl && python3 scripts/make_gifs.py demo/editor-session.jsonl ../gifs
```

Evidence (build logs, UART captures, both typing runs, engine and regression logs) is in `soc/evidence/gpu-gpt2-v2-2026-11-29`. The held-out evaluation arrays are regenerated by `train_word2.py` and are not committed. SODA is by Kim et al. (2023), CC BY 4.0, and like TinyStories it is downloaded at build time and not redistributed here.

## v1 (first release)

The sections below describe v1, which is still buildable with `scripts/build_gpu.py` and `gpu_gpt2/out-A`.

## Controls

| Input | Action |
|---|---|
| PmodJSTK2 stick | move the highlight over the keyboard; push up past the top row to reach the suggestion bar |
| JSTK2 click | type the highlighted letter / pick the highlighted suggestion (`DEL`, `CLEAR`, `SPACE` keys on the bottom row) |
| **UBTN** (iCEBreaker button) | accept the highlighted suggestion (default: the best prediction) |
| JSTK2 trigger | backspace: deletes a letter, or the last word when nothing is typed (KV-cache rollback) |
| JSTK2 RGB LED | blue while the GPT is thinking, green when suggestions are ready |

The suggestion bar shows the best predictions first. If the typed letters are not a vocabulary word, they appear in quotes as the last option; pick that (or the on-screen SPACE key) to keep the letters exactly as typed. Unknown words are kept in the text as typed and are fed to the model as `<unk>`. Deleting a word rolls the KV cache back one position, which costs one forward pass instead of re-reading the whole text.

## Where it comes from

This project builds on my FPGA graphics and compute work:

- **[Silicon Performance Lab](https://hranjan004.github.io/projects/silicon-performance-lab.html)** ([repository](https://github.com/hranjan004/silicon-performance-lab)). The iCEBreaker graphics backend with a triangle rasterizer and 640×480 RGB444 DVI scanout, plus its integer compute lanes. GPU GPT-2 keeps that display pipeline (12-bit DVI Pmod on P1A/P1B, 25.125 MHz pixel clock) and that hardware/benchmark discipline.
- The **RISC-V INT8 accelerator SoC** that grew from it: PicoRV32 with an 8-lane banked INT8 dot-product engine and MMIO control, physically measured on this board.
- **[Smart Calculator](https://github.com/hranjan004/smart-calculator)**: the same SoC running a tiny GPT-2 on the CPU, with SPRAM loading from flash. GPU GPT-2 reuses its exact integer GPT-2 inference rules.
- Portfolio: **[hranjan004.github.io](https://hranjan004.github.io/)**

## Model ("widest" that fits the chip)

Word-level GPT-2 architecture: learned token and position embeddings, a pre-LayerNorm block with 4-head causal self-attention and a GELU MLP, a final LayerNorm, and an output head tied to the token embedding. **83,776 parameters**, d = 64, context 16 words. The **vocabulary is 768**: `<bos>`, `<unk>`, `. , ! ?` and the 762 most frequent words, which cover 91.7% of the training tokens. It was trained from scratch on TinyStories (V2, GPT-4 validation split, 4.92 M training tokens, story-level 95/5 split), 30,000 AdamW steps, 12.5 min on a laptop CPU.

The board is full: all 8 DSPs and all 8 accelerator lanes, all 4 SPRAM blocks (128 KiB: 114 KB app and model image plus data and stack) and all 30 EBRs. Three sizes were trained and the largest vocabulary that fits was deployed:

| Variant | Params | Vocab coverage | Held-out top-3 (float) | Fits the chip? |
|---|---:|---:|---:|---|
| **1 layer, MLP 128, 768 words (deployed)** | 83,776 | 91.7% | 59.9% | yes |
| 2 layers, MLP 64, 640 words | 92,544 | 90.2% | 61.7% | no, 9.7 KB over the SPRAM image limit and too large a KV cache for EBR |
| 1 layer, MLP 64, 1,024 words | 91,904 | 93.6% | 58.2% | no, too large with the vocabulary strings |

## Results

| Check | Kind | Result |
|---|---|---|
| next-word accuracy, 2,000 held-out windows × 16 positions | host, float | top-1 40.2%, top-3 60.3% |
| same, INT8 bit-exact integer reference | host, INT8 | top-1 40.1%, top-3 60.1%; same top-1 word as float in 92.8% |
| firmware C engine vs Python integer reference | native build | 1,024 / 1,024 positions with identical top-3 |
| one forward pass per word | **physical board** | 288–302 ms, 1,216 accelerator dot products |
| context re-window (every 6 words once 16 are used) | physical board | about 2.9 s, 12,160 dot products |
| utilisation | nextpnr | 4,891/5,280 LC, 30/30 EBR, 8/8 DSP, 4/4 SPRAM, 1 PLL |
| timing (post-route estimate) | nextpnr | pixel 29.17 MHz (target 25.14), CPU 25.6 MHz (target 12) |

Accuracy is next-word prediction on held-out children's stories: the right word is among the three suggestions about 60% of the time, before you type any letters. Typing the first letters raises that sharply because the bar is then filtered by prefix. The model is not OpenAI's GPT-2 checkpoint, and its vocabulary is small. Bring-up findings are in `soc/gpu_gpt2/README-dev.md`.

## Hardware

```text
iCEBreaker V1.1a (iCE40UP5K)
  P1A + P1B : 12-bit DVI Pmod  -> HDMI monitor, 40x25 text UI (font ROM in logic, 3-stage pixel pipeline)
  P2 top row: PmodJSTK2        -> CS 27, MOSI 25, MISO 21, SCK 19 (SPI mode 0, bit-banged by the CPU < 1 MHz)
  UBTN (pin 10)                -> accept word (reset is power-on only in this build)
  SPI flash @1.5 MiB            -> app + INT8 model, copied to SPRAM by the 2 KiB boot ROM
CPU: PicoRV32 RV32IM | "GPU": 8-lane INT8 MAC array (8 DSPs) | 128 KiB SPRAM | UART 1 Mbaud (mirror + remote keys)
```

## Build and flash

```sh
cd soc
curl -L -o tinystories.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
venv/bin/python gpu_gpt2/train_word.py tinystories.txt --vocab 768 --layers 1 --ff 128 --out gpu_gpt2/runs/A-v768-L1-ff128
venv/bin/python gpu_gpt2/quantize_word.py gpu_gpt2/runs/A-v768-L1-ff128 --out gpu_gpt2/out-A
python3 scripts/build_gpu.py --model-dir gpu_gpt2/out-A            # native check + bitstream
iceprog -o 0x180000 evidence/gpu-gpt2-2026-11-29/app-flash.bin      # app + model at 1.5 MiB
iceprog evidence/gpu-gpt2-2026-11-29/gpu-8.bin                      # bitstream
python3 scripts/demo_gpu.py /dev/cu.usbserial-XXXX1 shots.jsonl                       # v1 scripted session
```

Toolchain: Yosys 0.55, nextpnr-ice40, IceStorm, Icarus Verilog 12, riscv32-esp-elf-gcc 14.2, PyTorch 2.15. Third-party: PicoRV32 (ISC), font8x8 (public domain). Training data: TinyStories (Eldan & Li, 2023), downloaded at build time and not redistributed here.
