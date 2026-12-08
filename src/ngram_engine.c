#include "engine.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>

struct optane_ngram_engine {
    optane_pagestore_t *store;
    optane_ram_index_t *index;
    uint32_t            ngram_order;
    uint32_t            next_page_id;
    uint32_t            epoch;
};

optane_ngram_engine_t *optane_ngram_engine_create(optane_pagestore_t *store,
                                                  size_t index_capacity_pow2,
                                                  uint32_t ngram_order) {
    if (!store || ngram_order == 0) return NULL;
    optane_ngram_engine_t *eng = calloc(1, sizeof(*eng));
    if (!eng) return NULL;
    eng->index = optane_ram_index_create(index_capacity_pow2);
    if (!eng->index) {
        free(eng);
        return NULL;
    }
    eng->store = store;
    eng->ngram_order = ngram_order;
    eng->next_page_id = 0;
    eng->epoch = 1;
    return eng;
}

void optane_ngram_engine_destroy(optane_ngram_engine_t *eng) {
    if (!eng) return;
    optane_ram_index_destroy(eng->index);
    free(eng);
}

static bool cont_matches(const optane_cont_entry_t *e, const int32_t *toks, uint16_t len) {
    if (e->token_len != len) return false;
    return memcmp(e->tokens, toks, (size_t)len * sizeof(int32_t)) == 0;
}

static void bubble_up_hot(optane_page4k_t *page, uint32_t idx) {
    /* Keep highest hit_count continuations in slots 0..2 (first 256 B DAX hot-slot). */
    while (idx > 0 && page->body.conts[idx].hit_count > page->body.conts[idx - 1].hit_count) {
        optane_cont_entry_t tmp = page->body.conts[idx - 1];
        page->body.conts[idx - 1] = page->body.conts[idx];
        page->body.conts[idx] = tmp;
        idx--;
    }
}

int optane_ngram_engine_ingest(optane_ngram_engine_t *eng,
                               const int32_t *tokens,
                               size_t len,
                               uint32_t cont_len) {
    if (!eng || !tokens || len <= eng->ngram_order) return -EINVAL;
    if (cont_len == 0 || cont_len > OPTANE_CONT_MAX_TOKENS) cont_len = OPTANE_CONT_MAX_TOKENS;

    /* Ensure any pending writes are visible before read-modify-write during batch ingest. */
    eng->store->ops->append_flush(eng->store);

    for (size_t i = 0; i + eng->ngram_order < len; i++) {
        uint64_t key = optane_hash_tokens(tokens + i, eng->ngram_order);
        size_t avail = len - (i + eng->ngram_order);
        uint16_t clen = (uint16_t)(avail < cont_len ? avail : cont_len);
        const int32_t *ctoks = tokens + i + eng->ngram_order;

        optane_page4k_t page;
        uint32_t page_id = 0;
        bool exists = optane_ram_index_get(eng->index, key, &page_id);
        if (exists) {
            /* Flush if we just updated this page earlier in the same ingest call */
            eng->store->ops->append_flush(eng->store);
            if (eng->store->ops->read_page(eng->store, page_id, &page) != 0) return -EIO;
        } else {
            if (eng->next_page_id >= eng->store->max_pages) return -ENOSPC;
            page_id = eng->next_page_id++;
            memset(&page, 0, sizeof(page));
            page.hdr.magic = OPTANE_PAGE_MAGIC;
            page.hdr.version = OPTANE_PAGE_VERSION;
            page.hdr.page_type = OPTANE_PAGE_NGRAM;
            page.hdr.flags = 0x02U; /* hot_sorted */
            page.hdr.ngram_hash = key;
            page.hdr.next_page_id = OPTANE_PAGE_NONE;
            if (!optane_ram_index_put(eng->index, key, page_id)) return -ENOSPC;
        }

        eng->epoch++;
        page.hdr.epoch = eng->epoch;

        bool found = false;
        for (uint32_t c = 0; c < page.hdr.entry_count && c < OPTANE_PAGE_MAX_CONTS; c++) {
            if (cont_matches(&page.body.conts[c], ctoks, clen)) {
                page.body.conts[c].hit_count++;
                page.body.conts[c].last_epoch = eng->epoch;
                bubble_up_hot(&page, c);
                found = true;
                break;
            }
        }
        if (!found) {
            uint32_t slot = (page.hdr.entry_count < OPTANE_PAGE_MAX_CONTS)
                                ? page.hdr.entry_count++
                                : (OPTANE_PAGE_MAX_CONTS - 1);
            memset(&page.body.conts[slot], 0, sizeof(optane_cont_entry_t));
            page.body.conts[slot].hit_count = 1;
            page.body.conts[slot].last_epoch = eng->epoch;
            page.body.conts[slot].token_len = clen;
            page.body.conts[slot].confidence = 32768;
            memcpy(page.body.conts[slot].tokens, ctoks, (size_t)clen * sizeof(int32_t));
            bubble_up_hot(&page, slot);
        }

        page.hdr.crc32c = optane_page4k_checksum(&page);
        int rc = eng->store->ops->append_enqueue(eng->store, page_id, &page);
        if (rc != 0) return rc;
    }
    return 0;
}

int optane_ngram_engine_flush(optane_ngram_engine_t *eng) {
    if (!eng) return -EINVAL;
    return eng->store->ops->append_flush(eng->store);
}

int optane_ngram_engine_prefetch(optane_ngram_engine_t *eng,
                                 const int32_t *ctx_tokens,
                                 size_t ctx_len,
                                 uint64_t req_tag) {
    if (!eng || !ctx_tokens || ctx_len < eng->ngram_order) return -EINVAL;
    uint64_t key = optane_hash_tokens(ctx_tokens + (ctx_len - eng->ngram_order), eng->ngram_order);
    uint32_t page_id = 0;
    if (!optane_ram_index_get(eng->index, key, &page_id)) return -ENOENT;
    return eng->store->ops->prefetch_submit(eng->store, page_id, req_tag);
}

int optane_ngram_engine_propose_hybrid(optane_ngram_engine_t *eng,
                                       const int32_t *ctx_tokens,
                                       size_t ctx_len,
                                       const int32_t *mtp_draft,
                                       size_t mtp_len,
                                       uint32_t min_hits,
                                       optane_hybrid_draft_t *out) {
    if (!eng || !out) return -EINVAL;
    memset(out, 0, sizeof(*out));

    /* 1. Try 1-hop RAM index -> Optane payload lookup (256 B hot-slot on PMem DAX!) */
    if (ctx_tokens && ctx_len >= eng->ngram_order) {
        uint64_t key = optane_hash_tokens(ctx_tokens + (ctx_len - eng->ngram_order), eng->ngram_order);
        uint32_t page_id = 0;
        if (optane_ram_index_get(eng->index, key, &page_id)) {
            if (eng->store->ops->kind == OPTANE_BACKEND_PMEM_DAX) {
                uint8_t hot[OPTANE_HOT_SLOT_SIZE];
                if (eng->store->ops->read_hot256(eng->store, page_id, hot) == 0) {
                    const optane_page4k_hdr_t *hdr = (const optane_page4k_hdr_t *)hot;
                    const optane_cont_entry_t *top = (const optane_cont_entry_t *)(hot + sizeof(optane_page4k_hdr_t));
                    if (hdr->magic == OPTANE_PAGE_MAGIC && hdr->ngram_hash == key &&
                        hdr->entry_count > 0 && top->hit_count >= min_hits) {
                        out->used_hot256 = true;
                        out->ngram_hits = top->hit_count;
                        for (uint16_t i = 0; i < top->token_len && out->count < OPTANE_MAX_DRAFT_TOKENS; i++) {
                            out->tokens[out->count] = top->tokens[i];
                            out->source[out->count] = 1;
                            out->count++;
                        }
                    }
                }
            } else {
                optane_page4k_t page;
                if (eng->store->ops->read_page(eng->store, page_id, &page) == 0 &&
                    optane_page4k_verify(&page) && page.hdr.ngram_hash == key &&
                    page.hdr.entry_count > 0 && page.body.conts[0].hit_count >= min_hits) {
                    const optane_cont_entry_t *top = &page.body.conts[0];
                    out->ngram_hits = top->hit_count;
                    for (uint16_t i = 0; i < top->token_len && out->count < OPTANE_MAX_DRAFT_TOKENS; i++) {
                        out->tokens[out->count] = top->tokens[i];
                        out->source[out->count] = 1;
                        out->count++;
                    }
                }
            }
        }
    }

    /* 2. Merge native MTP tokens as fallback/extension branch for novel tokens */
    if (mtp_draft && mtp_len > 0) {
        size_t start = 0;
        /* Deduplicate shared prefix if n-gram and MTP agree on leading tokens */
        while (start < mtp_len && start < out->count && mtp_draft[start] == out->tokens[start]) {
            start++;
        }
        for (size_t i = start; i < mtp_len && out->count < OPTANE_MAX_DRAFT_TOKENS; i++) {
            out->tokens[out->count] = mtp_draft[i];
            out->source[out->count] = 2;
            out->count++;
            out->mtp_tokens_used++;
        }
    }
    return 0;
}
