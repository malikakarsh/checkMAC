# make         build the program
# make flash   build it, then program the connected board
BOARD   := ../board_test
ENGINE  := ../../engine
MODEL   ?= ../../data/afhq/cats_small/model.bin

PLUGINS := /Applications/STM32CubeIDE.app/Contents/Eclipse/plugins
GCC     := $(lastword $(sort $(wildcard $(PLUGINS)/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.*/tools/bin/arm-none-eabi-gcc)))
CLI     := $(lastword $(sort $(wildcard $(PLUGINS)/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.*/tools/bin/STM32_Programmer_CLI)))

CPU     := -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
CFLAGS  := $(CPU) -std=gnu11 -g3 -O2 -Wall -ffunction-sections -fdata-sections -MMD -MP \
           -DUSE_HAL_DRIVER -DSTM32F429xx -DUSE_STM32F429I_DISCOVERY_REVD \
           $(foreach m,DMA2D I2C LTDC SDRAM SPI,-DHAL_$(m)_MODULE_ENABLED) \
           -I$(BOARD)/Core/Inc -I$(ENGINE) \
           -I$(BOARD)/Drivers/STM32F4xx_HAL_Driver/Inc -I$(BOARD)/Drivers/STM32F4xx_HAL_Driver/Inc/Legacy \
           -I$(BOARD)/Drivers/CMSIS/Device/ST/STM32F4xx/Include -I$(BOARD)/Drivers/CMSIS/Include \
           -I$(BOARD)/Drivers/BSP/STM32F429I-Discovery
LDFLAGS := $(CPU) -T$(BOARD)/STM32F429ZITX_FLASH.ld --specs=nano.specs -Wl,--gc-sections -Wl,-Map=build/cat_drawing.map

BOARD_SRCS := $(filter-out %/main.c,$(wildcard $(BOARD)/Core/Src/*.c)) \
              $(wildcard $(BOARD)/Drivers/STM32F4xx_HAL_Driver/Src/*.c $(BOARD)/Core/Startup/*.s \
              $(BOARD)/Drivers/BSP/STM32F429I-Discovery/*.c $(BOARD)/Drivers/BSP/Components/*/*.c)
OBJS := $(patsubst $(BOARD)/%,build/board/%.o,$(BOARD_SRCS)) build/main.o build/transformer.o build/model_data.o
ELF  := build/cat_drawing.elf

all: $(ELF)

$(ELF): $(OBJS) $(BOARD)/STM32F429ZITX_FLASH.ld
	@"$(GCC)" $(OBJS) $(LDFLAGS) -lc -lm -o $@
	@echo "Build OK: $@"

build/board/%.o: $(BOARD)/% Makefile
	@mkdir -p $(dir $@)
	@"$(GCC)" $(CFLAGS) -c $< -o $@

build/main.o: main.c Makefile
	@mkdir -p $(dir $@)
	@"$(GCC)" $(CFLAGS) -c $< -o $@

build/transformer.o: $(ENGINE)/transformer.c Makefile
	@mkdir -p $(dir $@)
	@"$(GCC)" $(CFLAGS) -O3 -c $< -o $@

build/model_data.o: model_data.S $(MODEL) Makefile
	@mkdir -p $(dir $@)
	@"$(GCC)" $(CPU) -DMODEL_PATH='"$(MODEL)"' -c $< -o $@

# WHY mode=UR: connect while the chip is held in reset, so a running program can't block us.
flash: $(ELF)
	@"$(CLI)" -c port=SWD mode=UR reset=HWrst -w $(ELF) -v -rst

clean:
	rm -rf build

-include $(OBJS:.o=.d)
.PHONY: all flash clean
