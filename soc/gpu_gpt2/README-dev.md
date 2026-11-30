# GPU GPT-2: bring-up notes

## Integer inference
`gpu_gpt2/quantize_word.py` defines the integer model (`WordInt`). It reuses the calculator's rules from `gpt/quantize.py`: LayerNorm with integer isqrt and 1/32 output scale, INT8 linear layers with per-row scales, softmax from an exp table, GELU from an interpolated table, and power-of-two requantization. The word model adds one shared INT8 embedding/output table with a per-row scale. It is used as `h = (E_q[t]·ME[t] + 2^15) >> 16` for input and as the tied output head after the final LayerNorm's γ/β (Q.8) and a requantization shift. `firmware/gpu_gpt2/gpt_word.c` mirrors it, and `native_test.c` checks it against 64 held-out windows (1,024 positions, identical top-3 at every position).

## Memory plan (all of the UP5K)
| Region | Size | Holds |
|---|---|---|
| SPRAM 0x4000_0000 | 128 KiB | app image 113,968 B (code 12 KB, INT8 weights/scales ~94 KB, vocabulary strings 4.6 KB) + bss + 4.4 KB stack |
| EBR RAM 0x0000 | 8 KiB | 1.8 KB boot ROM; after boot: attention K cache, screen shadow, text layout buffer |
| EBR (other) | 22 blocks | CPU register file, 8 accelerator banks, 1 KiB text screen |
| DSP | 8 | the 8 INT8 MAC lanes |

## Findings during bring-up
1. **Pixel-clock timing.** With the JSTK2 top, post-route timing became seed dependent: pixel clock 24.7–25.7 MHz against 25.14. The DVI path was split with one more pipeline stage (registered selected font pixel + character class). All video signals move by one pixel together, and the pixel clock is now 27.7–29.6 MHz on seeds 1–3. Registering the whole font ROM word was tried first. Yosys then mapped the font to an EBR and placement failed (31/30 EBR), so the stage registers the single selected bit instead.
2. **Linker stack guard.** The `ASSERT(. <= …)` stack check in `firmware/gpt/app.ld` was evaluated after the `.ebr` section, so `.` pointed into EBR and the check could not fail. It now tests `__bss_end`. The calculator image had 4.6 KB of headroom and was unaffected.
3. **Suggestion order.** The first version put the literal typed text in slot 1, so UBTN accepted it. Slots are now ordered like a phone keyboard: best prediction first (UBTN), literal last.
4. **Joystick axes.** X larger = right, Y larger = up are assumptions from the JSTK2 data format. The live x/y/button readout on screen and the UART `J` lines are there to confirm them on the physical stick.

## Model selection
Three sizes were trained (`gpu_gpt2/runs/*/train-log.json`). The 2-layer, 640-word model had the best held-out top-3 (61.7% float, 61.8% INT8), but its 103.8 KB of weights exceed the 120 KiB image budget once code and vocabulary are added, and its second-layer KV cache does not fit in EBR. The deployed 1-layer, 768-word model scores 59.9% (training-log evaluation) and 60.1% INT8 on the 32,000-position quantization evaluation.
