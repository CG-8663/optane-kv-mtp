#include "engine.h"
#include <stdlib.h>
#include <string.h>

typedef struct idx_slot {
    uint64_t key;     /* 0 = empty */
    uint32_t page_id;
    uint32_t pad;
} idx_slot_t;

struct optane_ram_index {
    idx_slot_t *slots;
    size_t      mask;
    size_t      cap;
    size_t      count;
};

static size_t next_pow2(size_t v) {
    size_t p = 64;
    while (p < v) p <<= 1;
    return p;
}

optane_ram_index_t *optane_ram_index_create(size_t capacity_pow2) {
    size_t cap = next_pow2(capacity_pow2);
    optane_ram_index_t *idx = calloc(1, sizeof(*idx));
    if (!idx) return NULL;
    idx->slots = calloc(cap, sizeof(idx_slot_t));
    if (!idx->slots) {
        free(idx);
        return NULL;
    }
    idx->cap = cap;
    idx->mask = cap - 1;
    return idx;
}

void optane_ram_index_destroy(optane_ram_index_t *idx) {
    if (!idx) return;
    free(idx->slots);
    free(idx);
}

bool optane_ram_index_put(optane_ram_index_t *idx, uint64_t key, uint32_t page_id) {
    if (!idx || key == 0) return false;
    /* Keep load factor <= 0.70 for flat O(1) 1-hop probes. */
    if ((idx->count + 1) * 10 > idx->cap * 7) return false;
    size_t pos = (size_t)key & idx->mask;
    for (;;) {
        if (idx->slots[pos].key == 0) {
            idx->slots[pos].key = key;
            idx->slots[pos].page_id = page_id;
            idx->count++;
            return true;
        }
        if (idx->slots[pos].key == key) {
            idx->slots[pos].page_id = page_id;
            return true;
        }
        pos = (pos + 1) & idx->mask;
    }
}

bool optane_ram_index_get(const optane_ram_index_t *idx, uint64_t key, uint32_t *out_page_id) {
    if (!idx || key == 0) return false;
    size_t pos = (size_t)key & idx->mask;
    for (;;) {
        uint64_t k = idx->slots[pos].key;
        if (k == 0) return false;
        if (k == key) {
            if (out_page_id) *out_page_id = idx->slots[pos].page_id;
            return true;
        }
        pos = (pos + 1) & idx->mask;
    }
}

size_t optane_ram_index_count(const optane_ram_index_t *idx) {
    return idx ? idx->count : 0;
}
