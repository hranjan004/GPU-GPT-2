# Physical iCEBreaker measurement interface

Target: iCEBreaker V1.1a, iCE40UP5K-SG48, USB FT2232 UART interface B. Pin constraints are copied from the working SPL2 board port. Uses the native nominal 12 MHz oscillator, without a PLL; UART is 1 Mbaud, 8N1. Oscillator frequency has not been independently instrumented.

The wrapper waits for the ASCII byte `R`, resets PicoRV32 for eight clocks, then boots the same C firmware tested by the SoC regression. It captures 75 mailbox words into a local report RAM. After firmware exits (or traps/times out), it sends one CRC-protected result packet. UART transmission occurs after execution and therefore does not stall firmware or change its internal performance counters. No DMA or host-uploaded operand path is added.

Each run covers the same 15 deterministic vectors, including negative extremes and partial lengths. Fresh firmware stores load scratchpad every run. The completed measurement protocol used five warmups followed by 200 measured runs for each tested lane count; see [results](../HARDWARE.md). The host independently checks every signed result and kernel counter against the Python reference. Reset-and-repeat also exercises successive CPU boots without reprogramming.

## Commands

From `soc/`, first build firmware and run the original tests:

```sh
make test
python3 scripts/build_board.py --lanes 8
```

The board build first runs a two-transaction UART pin simulation, validating CRC and all mailbox reports against the CPU simulation. It then synthesizes, places/routes at 12 MHz using the actual PCF, and packs the bitstream. It fails on compilation, simulation, synthesis or timing errors. Builds and logs are in `evidence/hardware-2026-11-29/`.

The following commands access hardware and replace the saved flash image. Select the correct board serial and port, obtain authorization, back up the current image, and restore it afterward. The attempted `-S` SRAM upload did not configure this attached board.

```sh
iceprog -d s:0x0403:0x6010:ib0K3xH8 evidence/hardware-2026-11-29/board-8.bin
python3 scripts/measure_board.py --port /dev/cu.usbserial-ib0K3xH81 --lanes 8 --runs 200
```

Use `--lanes 1` in both build/measurement commands for the one-lane control. The host script uses Python's standard library and macOS IOSSIOSPEED (or Linux B1000000); pyserial is not required. Device permissions are required.

Programming temporarily replaces the running design. Before this session's tests, the first 256 KiB of flash was read and saved as `original-flash-256k.bin`. This is an image-area backup, not a copy of the entire 16 MiB flash. The initial SRAM attempt returned configuration-done low and produced no UART data. Flash programming was explicitly approved, both variants were measured, and the saved original image was restored and verified afterward. A board reset or power cycle reloads the flash design.

## Packet

All words and the CRC are little-endian. CRC-16/CCITT uses polynomial 0x1021 and initial 0xffff over the entire header and payload, excluding the two CRC bytes.

| Word | Meaning |
|---|---|
| 0 | ASCII `SCR1` |
| 1 | Lane count |
| 2 | Nominal clock Hz (12,000,000) |
| 3 | Number of report words (75 on success) |
| 4 | CPU execution cycle count |
| 5 | Firmware exit code (zero on success) |
| 6 | Trap/overflow flags |
| 7 onward | Five words per workload: index, INT32 result, kernel cycles, CPU load/config cycles, CPU launch/poll cycles |

A successful packet is 330 bytes: seven header words, 75 report words, and two CRC bytes. A hardware timeout/trap returns a diagnostic packet with fewer reports; the measurement script deliberately treats it as failure. Commands received during a run/transmission are ignored. This is a single-request test interface, not a queued production transport.

Power-on reset holds the wrapper for 255 input clocks; the board reset input is synchronized. CPU reset is synchronous to the same clock. UART RX is double-synchronized by the preserved UART module. No new clock domain is introduced.

After the measurements, the original image was restored with:

```sh
iceprog -d s:0x0403:0x6010:ib0K3xH8 evidence/hardware-2026-11-29/original-flash-256k.bin
```

Only use your own verified backup for the same board. The local backup is deliberately not included in the source ZIP. The programmer log must contain `VERIFY OK` and `cdone: high`; an exit code alone did not establish successful SRAM configuration.
