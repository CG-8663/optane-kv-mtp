#include "engine.h"
#include <string.h>

/* Portable Castagnoli CRC32C (table-driven, zero arch assumptions). */
static uint32_t g_crc_table[256];
static int g_crc_init = 0;

static void init_crc_table(void) {
    if (g_crc_init) return;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) {
            c = (c & 1U) ? (0x82F63B78U ^ (c >> 1)) : (c >> 1);
        }
        g_crc_table[i] = c;
    }
    g_crc_init = 1;
}

uint32_t optane_crc32c(const void *data, size_t len) {
    init_crc_table();
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; i++) {
        c = g_crc_table[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFU;
}

uint32_t optane_page4k_checksum(const optane_page4k_t *page) {
    optane_page4k_hdr_t hdr = page->hdr;
    hdr.crc32c = 0;
    init_crc_table();
    uint32_t c = 0xFFFFFFFFU;
    const uint8_t *h = (const uint8_t *)&hdr;
    for (size_t i = 0; i < sizeof(hdr); i++) {
        c = g_crc_table[(c ^ h[i]) & 0xFFU] ^ (c >> 8);
    }
    const uint8_t *b = (const uint8_t *)&page->body;
    for (size_t i = 0; i < sizeof(page->body); i++) {
        c = g_crc_table[(c ^ b[i]) & 0xFFU] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFU;
}

bool optane_page4k_verify(const optane_page4k_t *page) {
    if (page->hdr.magic != OPTANE_PAGE_MAGIC || page->hdr.version != OPTANE_PAGE_VERSION) {
        return false;
    }
    return optane_page4k_checksum(page) == page->hdr.crc32c;
}

/* 64-bit SplitMix/FNV hybrid hash for n-gram token windows (never returns 0). */
uint64_t optane_hash_tokens(const int32_t *tokens, size_t n) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < n; i++) {
        uint64_t v = (uint32_t)tokens[i];
        h ^= v;
        h *= 0x100000001B3ULL;
        h ^= h >> 33;
    }
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return h ? h : 1ULL;
}
