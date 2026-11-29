// Test-only startup and libc hooks for the bare-metal QEMU Hexagon virt board.
#include <stddef.h>
#include <stdint.h>

int hexagon_test_main(void);

static void uart_puts(const char * text) {
    // QEMU's Hexagon virt machine exposes PL011 at this fixed MMIO address.
    volatile uint32_t * const uart = (volatile uint32_t *) 0x10000000;
    while (*text) {
        while (uart[0x18 / 4] & (1u << 5)) {
        }
        uart[0] = (unsigned char) *text++;
    }
}

int puts(const char * text) {
    uart_puts(text);
    uart_puts("\n");
    return 0;
}

void * memset(void * dest, int byte, size_t count) {
    unsigned char * out = dest;
    for (size_t i = 0; i < count; ++i) {
        out[i] = (unsigned char) byte;
    }
    return dest;
}

void hexagon_witness(void) {
    volatile uint32_t * const uart = (volatile uint32_t *) 0x10000000;
    uart[0x2c / 4] = 0x60;  // Eight data bits.
    uart[0x30 / 4] = 0x101; // Enable UART and TX.
    puts(hexagon_test_main() == 0 ? "HEXAGON_WITNESS_PASS" : "HEXAGON_WITNESS_FAIL");
}

__attribute__((naked, noreturn)) void _start(void) {
    __asm__ volatile("r29 = ##0x800000\n\tcall hexagon_witness\n1:\n\tjump 1b");
}
