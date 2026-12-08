CC      ?= gcc
CFLAGS  ?= -O2 -Wall -Wextra -pthread
DAX_FLAGS ?= -march=native

.PHONY: all dax nvme check-header clean

all: dax nvme check-header

dax: optane_dax_bench
nvme: nvme_wear_safe_bench

optane_dax_bench: optane_dax_bench.c
	$(CC) $(CFLAGS) $(DAX_FLAGS) $< -o $@

nvme_wear_safe_bench: nvme_wear_safe_bench.c
	$(CC) $(CFLAGS) $< -o $@

check-header:
	printf '#include "page4k.h"\n' | $(CC) -std=c11 -Wall -Wextra -I../include -x c -c - -o /dev/null

clean:
	rm -f optane_dax_bench nvme_wear_safe_bench
