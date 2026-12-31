# checkMAC

On-device chess AI for STM32 microcontrollers: a compact transformer model running on a custom inference engine written in C.

The name combines *checkmate* with **MAC**, the multiply-accumulate operation at the core of neural network inference.

![Cat drawings generated token by token](docs/images/generation.gif)

*Selected samples from the 1.46M-parameter warm-up model, generated on the host one 4 × 4 patch at a time.*

**Running on the board**

<img src="docs/images/board_demo.gif" width="160" alt="STM32F429I-DISC1 drawing a cat on its display">

*The same model on the STM32F429I-DISC1, with all inference on the microcontroller. Shown at 8× speed; one drawing takes about 65 seconds.*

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
- [x] SDRAM, CCM and cycle counter checks
- [x] Display drivers, chessboard and piece rendering
- [x] Touch input mapped to board squares
- [x] Touch accuracy test (72 of 80 taps, 90%)
- [x] Warm-up image model: data preparation, tokenizer and training code
- [x] Warm-up image model: trained and evaluated
- [x] int8 inference engine in C, checked against PyTorch
- [x] On-device inference with the warm-up model
- [x] Chess dataset: 1,000,000 games from the Lichess open database
- [ ] Chess model training and export
- [ ] Kernel optimization and benchmarks
- [ ] Touchscreen chess interface

## Repository layout

```text
engine/            Portable int8 transformer inference in C
firmware/
├── cat_drawing/   Warm-up model demo: press the button to generate a drawing
└── board_test/    Board bring-up firmware
    ├── Core/      Application and startup code
    ├── Drivers/   STM32 HAL, CMSIS and board drivers (display, touch, SDRAM)
    ├── Utilities/ Display fonts
    └── Makefile   Build and flash commands
docs/
└── images/        README figures
training/
├── chess/         Chess model data preparation
└── sketch/        Warm-up image model (PyTorch)
```

## Building

Requires macOS with [STM32CubeIDE](https://www.st.com/en/development-tools/stm32cubeide.html) installed in `/Applications`. The Makefile uses its bundled compiler and programmer.

```bash
cd firmware/board_test
make          # build
make flash    # build and program the connected board
```

To run the warm-up model on the board, train and export it first (see [Warm-up model](#warm-up-model)), then:

```bash
cd firmware/cat_drawing
make flash
```

Press the blue button to generate a drawing.

Serial output is available at 115200 baud:

```bash
screen /dev/tty.usbmodemXXXX 115200
```

## Warm-up model

`training/sketch` contains a small transformer that generates cat line drawings one token at a time. It exercises the next-token training pipeline (tokenization, training, validation and sampling) before the chess model. It fits in the board's 2 MB flash at int8 and is the first model run on the device.

| Parameter | Value |
|---|---|
| Image size | 96 × 96, grayscale |
| Tokens | 4 × 4 pixel patches, 576 per image |
| Vocabulary | 2,048 patches, learned with k-means |
| Embedding width | 128 |
| Layers / heads | 6 / 4 |
| Parameters | 1,458,304 (about 1.46 MB at int8) |

### How it works

![Photo, line drawing, tokens and reconstruction](docs/images/tokenization.png)

1. Each photo is converted to a line drawing.
2. The drawing is split into 576 patches, and each patch is replaced by the index of its nearest vocabulary entry.
3. The transformer learns to predict each token from the ones before it.
4. To generate an image, tokens are sampled one at a time and decoded back into patches.

### Results

Two model sizes were trained to measure the cost of fitting the flash budget. The smaller model matched the larger one, so it was selected for the board.

| | Large | Board |
|---|---|---|
| Parameters | 5,802,240 | 1,458,304 |
| Embedding width | 256 | 128 |
| Weights at int8 | 5.80 MB | 1.46 MB |
| Fits in 2 MB flash | No | Yes |
| Training time (Apple M4 Pro) | 30 min | 25 min |
| Epochs | 16.3 | 23.1 |
| Validation loss (nats per token) | 4.866 | **4.848** |

For reference, uniform random guessing gives a loss of 7.62. The large model used a dropout of 0.2 and a separate output layer; the board model uses a dropout of 0.1 and shares its output layer with the token embedding.

![Validation loss by epoch for both models](docs/images/loss_curve.png)

Training and validation loss of the final board model:

| Split | Images | Loss (nats per token) |
|---|---|---|
| Training | 2,000 (random subset) | 4.782 |
| Validation | 500 (all) | 4.848 |

The gap of 0.066 indicates little overfitting. Training loss was measured on the final checkpoint with dropout disabled; it was not recorded during training.

![Unselected samples from both models](docs/images/model_comparison.png)

*Unselected samples: eight from each model.*

### On-device inference

The engine in `engine/` is a single portable C file with no dynamic allocation. Weights are int8 with one scale per row and are read in place from flash. Activations are quantized to int16 for the matrix products, and the KV cache is stored in external SDRAM. On the Cortex-M4 the dot products use the DSP instruction `SMLAD`.

| Measurement | Value |
|---|---|
| Exported model, including codebook | 1,576,100 bytes |
| Firmware size | 1.61 MB of 2 MB flash |
| Mean inference time per token | 111 ms |
| Slowest token | 184 ms |
| Time per image (576 tokens) | 65 s |
| Loss on 24 validation images, PyTorch float32 | 4.6808 |
| Loss on 24 validation images, C engine int8 | 4.6807 |

With the same random seed, the board and the host produced identical sequences of 576 tokens (one seed tested).

### Data

- **Images:** the cat subset of [AFHQ](https://github.com/clovaai/stargan-v2), 5,153 training and 500 validation photos. Place them in `data/afhq/train` and `data/afhq/val`.
- **Line-drawing weights:** `sk_model2.pth` from [lllyasviel/Annotators](https://huggingface.co/lllyasviel/Annotators), saved as `data/afhq/line_model.pth`.

The `data/` directory is not tracked by git.

### Usage

Requires Python 3 with PyTorch, NumPy and Pillow.

```bash
python training/sketch/prepare_images.py      # convert photos to line drawings
python training/sketch/build_vocab.py         # learn the vocabulary and tokenize
python training/sketch/train.py --minutes 25  # train and save sample images
python training/sketch/test_tokenizer.py      # run the tokenizer tests
python training/sketch/export.py              # quantize and export the model
python training/sketch/test_engine.py         # compare the C engine with PyTorch
```

Checkpoints and sample images are written to `data/afhq/cats_small`.

## Chess dataset

One million rated standard games from the [Lichess open database](https://database.lichess.org), 250,000 from each month from August to November 2026.

| | |
|---|---|
| Player rating | 1800 or higher for both players |
| Time controls | All except bullet and ultrabullet |
| Minimum length | 10 plies |
| Total plies | 75,105,887 |
| Median game length | 70 plies |

Moves are converted to UCI notation, such as `e2e4`. A ply is one move by one player. Each line holds the two ratings, the result and the moves; player names are not stored.

Requires `chess` and `zstandard` (`pip install chess zstandard`). Run once per month:

```bash
python training/chess/download_games.py --month 2026-11 --games 250000
```

The archive is streamed and filtered during the download. Output is written to `data/lichess/games_<month>.tsv`.

## Serial link

The board sends text to the host over a UART at 115200 baud, using 8 data bits, no parity and 1 stop bit (8N1). With the start bit, each character takes 10 bits on the wire.

### Parity

Parity is an optional extra bit that helps detect transmission errors. With even parity, the sender sets it so that the total number of 1s is even, and the receiver checks that count on arrival:

| Character | Data bits | Number of 1s | Even parity bit |
|---|---|---|---|
| `A` | `01000001` | 2 | 0 |
| `C` | `01000011` | 3 | 1 |

These two characters differ by a single bit, so without parity a one-bit error could turn `A` into `C` unnoticed. With parity, the count becomes odd and the receiver can flag the error.

Parity cannot identify which bit is wrong, and it misses errors that flip an even number of bits. It is disabled here because the link is a short on-board connection where errors are unlikely, and leaving it out keeps each character at 10 bits instead of 11.

### Baud rate

The baud rate is the number of bits sent over the wire each second. Both sides must use the same value, or the received text is garbled.

**Characters per second.** Each character takes 10 bits: 1 start, 8 data and 1 stop.

```text
115,200 bits per second / 10 bits per character = 11,520 characters per second
```

**Maximum rate.** The receiver samples each bit 16 times so that it can read the value near the middle, where the signal is stable. The limit therefore depends on the clock feeding the UART, which is 90 MHz here:

```text
90,000,000 samples per second / 16 samples per bit = 5,625,000 bits per second
```

This is the limit of the microcontroller's UART at these settings. The debugger and the host may support less. 115200 is widely supported and more than enough for text output.

## Third-party code

`firmware/board_test/Drivers` and `firmware/board_test/Utilities` contain STMicroelectronics drivers and fonts, and Arm CMSIS, distributed under their respective licenses.

The Lichess open database is released under the Creative Commons CC0 license.

The AFHQ dataset is licensed under CC BY-NC 4.0 by NAVER Corporation. The line-drawing network follows *Informative Drawings* (Chan et al., 2022).
