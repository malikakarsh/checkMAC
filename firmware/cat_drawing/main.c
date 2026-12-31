/* Generates and displays one cat drawing each time the blue button is pressed. */
#include "main.h"

#include <stdio.h>

#include "stm32f429i_discovery_lcd.h"
#include "transformer.h"

#define TOP_K        200
#define PIXEL_SCALE  2       /* screen pixels per image pixel */
#define IMAGE_LEFT   24
#define IMAGE_TOP    40
#define PENDING_GRAY 0xE0
#define FRAME_BUFFER ((volatile uint32_t *)LCD_FRAME_BUFFER)
/* WHY: the KV cache is too large for internal RAM; this address is above the display buffers. */
#define KV_CACHE     ((KVCache *)0xD0200000)

extern const uint32_t model_data[];

UART_HandleTypeDef huart1;
static Model model;

int __io_putchar(int ch) {
    uint8_t c = (uint8_t)ch;
    HAL_UART_Transmit(&huart1, &c, 1, HAL_MAX_DELAY);
    return ch;
}

void Error_Handler(void) {
    __disable_irq();
    while (1) {
    }
}

static void clock_init(void) {
    RCC_OscInitTypeDef osc = {0};
    RCC_ClkInitTypeDef clk = {0};
    __HAL_RCC_PWR_CLK_ENABLE();
    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);
    osc.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    osc.HSEState = RCC_HSE_ON;
    osc.PLL.PLLState = RCC_PLL_ON;
    osc.PLL.PLLSource = RCC_PLLSOURCE_HSE;
    osc.PLL.PLLM = 4;
    osc.PLL.PLLN = 180;
    osc.PLL.PLLP = RCC_PLLP_DIV2;
    osc.PLL.PLLQ = 7;
    if (HAL_RCC_OscConfig(&osc) != HAL_OK) Error_Handler();
    if (HAL_PWREx_EnableOverDrive() != HAL_OK) Error_Handler();
    clk.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    clk.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    clk.AHBCLKDivider = RCC_SYSCLK_DIV1;
    clk.APB1CLKDivider = RCC_HCLK_DIV4;
    clk.APB2CLKDivider = RCC_HCLK_DIV2;
    if (HAL_RCC_ClockConfig(&clk, FLASH_LATENCY_5) != HAL_OK) Error_Handler();
}

static void uart_init(void) {
    huart1.Instance = USART1;
    huart1.Init.BaudRate = 115200;
    huart1.Init.WordLength = UART_WORDLENGTH_8B;
    huart1.Init.StopBits = UART_STOPBITS_1;
    huart1.Init.Parity = UART_PARITY_NONE;
    huart1.Init.Mode = UART_MODE_TX_RX;
    huart1.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    huart1.Init.OverSampling = UART_OVERSAMPLING_16;
    if (HAL_UART_Init(&huart1) != HAL_OK) Error_Handler();
}

static void button_init(void) {
    GPIO_InitTypeDef pin = {0};
    __HAL_RCC_GPIOA_CLK_ENABLE();
    pin.Pin = GPIO_PIN_0;
    pin.Mode = GPIO_MODE_INPUT;
    pin.Pull = GPIO_NOPULL;
    HAL_GPIO_Init(GPIOA, &pin);
}

static int button_down(void) {
    return HAL_GPIO_ReadPin(GPIOA, GPIO_PIN_0) == GPIO_PIN_SET;
}

static void display_init(void) {
    BSP_LCD_Init();   /* also initializes the SDRAM */
    BSP_LCD_LayerDefaultInit(0, LCD_FRAME_BUFFER);
    BSP_LCD_SelectLayer(0);
    BSP_LCD_Clear(LCD_COLOR_WHITE);
    BSP_LCD_SetBackColor(LCD_COLOR_WHITE);
    BSP_LCD_SetTextColor(LCD_COLOR_BLACK);
    BSP_LCD_SetFont(&Font16);
}

static void show_status(const char *text) {
    BSP_LCD_ClearStringLine(16);
    BSP_LCD_DisplayStringAt(0, 16 * Font16.Height, (uint8_t *)text, CENTER_MODE);
}

static void fill_square(int x, int y, int size, uint8_t gray) {
    uint32_t color = 0xFF000000u | (uint32_t)gray << 16 | (uint32_t)gray << 8 | gray;
    for (int row = y; row < y + size; row++)
        for (int col = x; col < x + size; col++) FRAME_BUFFER[row * 240 + col] = color;
}

static void draw_patch(int token, int position) {
    const uint8_t *pixels = model_patch(&model, token);
    int size = model.patch_size;
    int left = IMAGE_LEFT + position % model.grid_size * size * PIXEL_SCALE;
    int top = IMAGE_TOP + position / model.grid_size * size * PIXEL_SCALE;
    for (int y = 0; y < size; y++)
        for (int x = 0; x < size; x++)
            fill_square(left + x * PIXEL_SCALE, top + y * PIXEL_SCALE, PIXEL_SCALE, pixels[y * size + x]);
}

static void generate_image(uint32_t seed) {
    uint32_t rng = seed, slowest = 0, begin = HAL_GetTick();
    uint64_t total = 0;
    int token = model_bos_token(&model);

    show_status("Drawing...");
    fill_square(IMAGE_LEFT, IMAGE_TOP, model.grid_size * model.patch_size * PIXEL_SCALE, PENDING_GRAY);
    printf("seed %lu\r\ntokens", (unsigned long)seed);
    for (int i = 0; i < model.seq_len; i++) {
        uint32_t start = DWT->CYCCNT;
        const float *logits = model_forward(&model, KV_CACHE, token, i);
        uint32_t cycles = DWT->CYCCNT - start;
        total += cycles;
        if (cycles > slowest) slowest = cycles;
        token = sample_token(logits, model.vocab_size, TOP_K, &rng);
        draw_patch(token, i);
        printf(" %d", token);
    }
    printf("\r\ninference: mean %lu us, slowest %lu us per token | image: %lu ms\r\n",
           (unsigned long)(total / (uint32_t)model.seq_len / 180), (unsigned long)(slowest / 180),
           (unsigned long)(HAL_GetTick() - begin));
    show_status("Press for another");
}

int main(void) {
    HAL_Init();
    clock_init();
    uart_init();
    button_init();
    display_init();
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

    if (model_load(&model, model_data) != 0) {
        show_status("Model error");
        Error_Handler();
    }
    printf("\r\nready\r\n");
    show_status("Press the blue button");

    int was_down = 0;
    while (1) {
        int down = button_down();
        uint8_t command;
        if (down && !was_down) {
            generate_image(DWT->CYCCNT | 1u);   /* WHY: press timing varies, so every seed differs */
        } else if (HAL_UART_Receive(&huart1, &command, 1, 10) == HAL_OK && command >= '1' && command <= '9') {
            generate_image((uint32_t)(command - '0'));   /* fixed seeds for comparison with the host */
        }
        was_down = down;
    }
}
