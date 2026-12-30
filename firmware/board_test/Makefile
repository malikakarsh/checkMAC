# Build and flash without opening CubeIDE.
#   make         build the program
#   make flash   build it, then put it on the board
# WHY: CubeIDE already contains the compiler and flasher, so we borrow them.
PLUGINS := /Applications/STM32CubeIDE.app/Contents/Eclipse/plugins
GCC     := $(lastword $(sort $(wildcard $(PLUGINS)/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.*/tools/bin/arm-none-eabi-gcc)))
CLI     := $(lastword $(sort $(wildcard $(PLUGINS)/com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.*/tools/bin/STM32_Programmer_CLI)))

CPU     := -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
CFLAGS  := $(CPU) -std=gnu11 -g3 -O0 -Wall -ffunction-sections -fdata-sections -MMD -MP \
           -DUSE_HAL_DRIVER -DSTM32F429xx -ICore/Inc \
           -IDrivers/STM32F4xx_HAL_Driver/Inc -IDrivers/STM32F4xx_HAL_Driver/Inc/Legacy \
           -IDrivers/CMSIS/Device/ST/STM32F4xx/Include -IDrivers/CMSIS/Include \
           -IDrivers/BSP/STM32F429I-Discovery
# WHY here and not in hal_conf.h: CubeMX rewrites that file, which would switch the screen drivers off.
CFLAGS  += $(foreach m,DMA2D I2C LTDC SDRAM SPI,-DHAL_$(m)_MODULE_ENABLED)
# WHY REVD: touch did not respond on this board with ST's default setting.
CFLAGS  += -DUSE_STM32F429I_DISCOVERY_REVD
LDFLAGS := $(CPU) -TSTM32F429ZITX_FLASH.ld --specs=nano.specs -Wl,--gc-sections -Wl,-Map=build/board_test.map

SRCS := $(wildcard Core/Src/*.c Drivers/STM32F4xx_HAL_Driver/Src/*.c Core/Startup/*.s \
        Drivers/BSP/STM32F429I-Discovery/*.c Drivers/BSP/Components/*/*.c)
OBJS := $(addprefix build/,$(addsuffix .o,$(SRCS)))
ELF  := build/board_test.elf

all: $(ELF)

$(ELF): $(OBJS) STM32F429ZITX_FLASH.ld
	@"$(GCC)" $(OBJS) $(LDFLAGS) -lc -lm -o $@
	@echo "Build OK: $@"

build/%.o: % Makefile
	@mkdir -p $(dir $@)
	@"$(GCC)" $(CFLAGS) -c $< -o $@

# WHY mode=UR: connect while the chip is held in reset, so a running program can't block us.
flash: $(ELF)
	@"$(CLI)" -c port=SWD mode=UR reset=HWrst -w $(ELF) -v -rst

clean:
	rm -rf build

-include $(OBJS:.o=.d)
.PHONY: all flash clean
