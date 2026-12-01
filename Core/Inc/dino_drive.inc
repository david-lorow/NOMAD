/*
 * CubeMX / STM32F446 drive control for the four-byte little-endian float SPI link.
 *
 * Copy to the CubeMX project's Core/Inc directory and include "dino_drive.inc"
 * in Core/Src/main.c at USER CODE BEGIN 0, after the hspi1 and htim3 handles
 * are visible. Call DriveControl_Start() in USER CODE BEGIN 2 after MX_SPI1_Init()
 * and MX_TIM3_Init(). Call DriveControl_Poll() inside while (1) in USER CODE BEGIN 3.
 *
 * Use this start, poll and callback code in place of the old SPI/PWM handling.
 * Keep the generated IRQ handlers and enable SPI1 and TIM3 global interrupts.
 */

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

_Static_assert(sizeof(float) == 4, "The Pi SPI protocol uses 32-bit floats");

enum {
    DINO_REVERSE = 1425U,
    DINO_NEUTRAL = 1515U,
    DINO_CRAWL = 1540U,
    DINO_FORWARD = 1545U,
    DINO_MAX = 1605U,
    /* Crawl pulses the throttle, one frame per 20 ms TIM3 period: 80 ms on in
     * every 900 ms. Raise TOTAL_FRAMES to go slower. */
    DINO_CRAWL_ON_FRAMES = 4U,
    DINO_CRAWL_TOTAL_FRAMES = 45U,
    DINO_RAMP_STEP_US = 30U,
    DINO_SPI_TIMEOUT_MS = 250U
};

static uint8_t dino_spi_rx[4], dino_spi_tx[4];
static volatile bool dino_spi_done, dino_spi_error;
static bool dino_spi_needs_arm;
static volatile uint32_t dino_requested_pwm = DINO_NEUTRAL;
static volatile uint32_t dino_current_pwm = DINO_NEUTRAL;
static volatile uint32_t dino_last_command_ms;

static void DriveControl_SetTarget(uint32_t target)
{
    /* TIM3 reads the command and timestamp as one update. */
    const uint32_t previous_mask = __get_PRIMASK();
    __disable_irq();
    dino_requested_pwm = target;
    dino_last_command_ms = HAL_GetTick();
    __set_PRIMASK(previous_mask);
}

static void DriveControl_Poll(void)
{
    if (dino_spi_error) {
        DriveControl_SetTarget(DINO_NEUTRAL);
        dino_spi_error = false;
        dino_spi_done = false;
        (void)HAL_SPI_Abort(&hspi1);
        dino_spi_needs_arm = true;
    } else if (dino_spi_done) {
        dino_spi_done = false;
        float target;
        memcpy(&target, dino_spi_rx, sizeof target);
        if (target == DINO_REVERSE || target == DINO_NEUTRAL || target == DINO_CRAWL
            || target == DINO_FORWARD || target == DINO_MAX) {
            DriveControl_SetTarget((uint32_t)target);
        } else if (target != 0.0f) {
            DriveControl_SetTarget(DINO_NEUTRAL);
        }
        /* Zero is a read-only request and does not renew the motion timeout. */
        dino_spi_needs_arm = true;
    }

    if (dino_spi_needs_arm) {
        const float reply = (float)dino_current_pwm;
        memcpy(dino_spi_tx, &reply, sizeof reply);
        dino_spi_needs_arm = HAL_SPI_TransmitReceive_IT(
            &hspi1, dino_spi_tx, dino_spi_rx, sizeof dino_spi_rx) != HAL_OK;
    }
}

static void DriveControl_Start(void)
{
    __HAL_TIM_SET_COMPARE(&htim3, TIM_CHANNEL_1, DINO_NEUTRAL);
    if (HAL_TIM_PWM_Start(&htim3, TIM_CHANNEL_1) != HAL_OK) {
        Error_Handler();
    }
    HAL_Delay(2000U);
    __HAL_TIM_CLEAR_FLAG(&htim3, TIM_FLAG_UPDATE);
    __HAL_TIM_ENABLE_IT(&htim3, TIM_IT_UPDATE);
    dino_spi_needs_arm = true;
    DriveControl_Poll();
}

void HAL_SPI_TxRxCpltCallback(SPI_HandleTypeDef *hspi)
{
    if (hspi == &hspi1) {
        dino_spi_done = true;
    }
}

void HAL_SPI_ErrorCallback(SPI_HandleTypeDef *hspi)
{
    if (hspi == &hspi1) {
        dino_spi_error = true;
    }
}

void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim)
{
    if (htim != &htim3) {
        return;
    }

    static uint32_t crawl_frame;
    uint32_t pwm = dino_current_pwm;
    const uint32_t target = dino_requested_pwm;
    const bool stopped = target == DINO_NEUTRAL || dino_spi_error ||
        (uint32_t)(HAL_GetTick() - dino_last_command_ms) >= DINO_SPI_TIMEOUT_MS;
    const bool crawling = !stopped && target == DINO_CRAWL;

    /* An interrupted crawl cycle still runs out its off time, so brief stops
     * from the Pi cannot restart the burst early and speed the car up. */
    if (!crawling && crawl_frame != 0U) {
        if (crawl_frame < DINO_CRAWL_ON_FRAMES) {
            crawl_frame = DINO_CRAWL_ON_FRAMES;
        }
        crawl_frame = (crawl_frame + 1U) % DINO_CRAWL_TOTAL_FRAMES;
    }

    if (stopped) {
        pwm = DINO_NEUTRAL;
    } else if (crawling) {
        pwm = crawl_frame < DINO_CRAWL_ON_FRAMES ? DINO_CRAWL : DINO_NEUTRAL;
        crawl_frame = (crawl_frame + 1U) % DINO_CRAWL_TOTAL_FRAMES;
    } else {
        if (pwm < target) {
            pwm += target - pwm < DINO_RAMP_STEP_US ? target - pwm : DINO_RAMP_STEP_US;
        } else if (pwm > target) {
            pwm -= pwm - target < DINO_RAMP_STEP_US ? pwm - target : DINO_RAMP_STEP_US;
        }
    }

    __HAL_TIM_SET_COMPARE(htim, TIM_CHANNEL_1, pwm);
    dino_current_pwm = pwm;
}
