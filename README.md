# checkMAC

On-device chess AI for STM32 microcontrollers: a compact transformer model running on a custom inference engine written in C.

The name combines *checkmate* with **MAC**, the multiply-accumulate operation at the core of neural network inference.

## Goal

Play a complete game of chess against a transformer running entirely on a Cortex-M4 microcontroller, with no network connection and no operating system. Moves are entered on the board's touchscreen, and the model's reply is computed on the chip.

Design targets:

- **Integer inference:** int8 weights stored in flash and read in place
- **Static memory:** no dynamic allocation
- **Portable engine:** the same C code runs on a desktop host and on the microcontroller
- **Verifiable optimization:** optimized kernels produce output bit-identical to the plain C baseline

## Hardware

Target board: **STM32F429I-DISC1**

| Resource | Specification |
|---|---|
| Processor | Arm Cortex-M4F, up to 180 MHz |
| Flash | 2 MB |
| Internal RAM | 256 KB (192 KB main, 64 KB CCM) |
| External SDRAM | 8 MB |
| Display | 240 × 320 touchscreen |

## Planned model

| Parameter | Value |
|---|---|
| Vocabulary | 2,048 (one token per move) |
| Embedding width | 128 |
| Layers / heads | 6 / 4 |
| Context length | 256 moves |
| Parameters | 1,484,800 (about 1.48 MB at int8) |

## Progress

- [x] Toolchain and command-line build
- [x] 180 MHz clock configuration
- [x] Button input and LED output
- [x] Serial output over the on-board ST-LINK
- [x] Display and touchscreen checked with ST's board example
- [ ] Remaining board checks (SDRAM, CCM, cycle counter)
- [ ] Model training and export
- [ ] Float32 reference engine in C
- [ ] int8 quantization
- [ ] On-device inference
- [ ] Kernel optimization and benchmarks
- [ ] Touchscreen chess interface

## Repository layout

```text
firmware/
└── board_test/    Board bring-up firmware
    ├── Core/      Application and startup code
    ├── Drivers/   STM32 HAL and CMSIS
    └── Makefile   Build and flash commands
```

## Building

Requires macOS with [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) installed in `/Applications`. The Makefile uses its bundled compiler and programmer.

```bash
cd firmware/board_test
make          # build
make flash    # build and program the connected board
```

Serial output is available at 115200 baud:

```bash
screen /dev/tty.usbmodemXXXX 115200
```

## Third-party code

`firmware/board_test/Drivers` contains the STM32 HAL and CMSIS, distributed under their respective licenses.
