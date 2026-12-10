# LUNA (CSK6 NPU library)

LUNA is ListenAI's driver/math library for the CSK6 NPU (also called MVA or
"Accelerator"; CP IRQ 5, registers at `0x4A100000`).

- `lib/libluna.a`: prebuilt for `venus_hifi4` (Xtensa RI-2020.4, core
  `venus_hifi4_fpga`; links fine with our RI-2021.7 `venus_hifi4` toolchain)
- `include/`: its headers

Both come from https://github.com/LISTENAI/thinker (Apache-2.0, see `LICENSE`),
commit `b9961deb1a49fdadf713cd10081ead5c82bff59a`:
`executor/libs/venus/chip/libluna.a` and `executor/core/ops/venus/luna/*.h`.
The stock c62 DSP firmware contains the same library (plus the Thinker runtime).

## What the library does (from disassembly)

- `luna_init()`: writes `0x4A1000C0/D0/D4`, returns the ID register `0x4A1000A0`
  (the header declares it `void`)
- `luna_start(cmd)`: `[0x4A100004] = cmd & 0x480FFFFF`, `[0x4A1000A4] = 0x07010700`,
  `[0x4A10001C] = 0`, `[0x4A100000] = 0xE01` (go)
- `luna_wait()`: polls bit 0 of `0x4A1000D8` (up to 1e6 iterations, then -1),
  then acknowledges via `0x4A1000D0`
- Operand pointers get `+0xA0200000`, so CP `0x5FE00000` (HiFi4 Data RAM 1 =
  AP SHMEM `0x28000000`) is NPU address 0. **Operands and LUNA's own
  `.sharedmem.*` sections must be in Data RAM 1**; `boards/c62/c62_dsp.ld`
  places `.sharedmem.*` at `0x5FEA0000` (ListenAI's "sharedmem1" segment) and `entry.S` copies/zeroes it at boot.
- Needs `printf`, `clock`, `__vec_memcpy/__vec_memset`, `__udivdi3` from the
  environment. `luna_api_cifft64_*` (FFT) are missing, so the FFT
  functions can't be linked as-is.
