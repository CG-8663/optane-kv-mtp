CC       ?= cc
CFLAGS   ?= -std=c11 -O2 -Wall -Wextra -Werror -pthread -Iinclude
LDFLAGS  ?= -pthread

SRCS     := src/crc32c.c src/ram_index.c src/backend_pmem_dax.c src/backend_nvme_uring.c src/ngram_engine.c
OBJS     := $(SRCS:.c=.o)
LIB      := liboptane_kv_mtp.a
TEST_BIN := tests/test_engine

# Optional io_uring support on Linux when liburing-dev is installed: make USE_URING=1
ifeq ($(USE_URING),1)
CFLAGS  += -DHAVE_LIBURING
LDFLAGS += -luring
endif

.PHONY: all test bench clean

all: $(LIB) $(TEST_BIN)

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

%.o: %.c include/page4k.h include/engine.h
	$(CC) $(CFLAGS) -c $< -o $@

$(TEST_BIN): tests/test_engine.c $(LIB)
	$(CC) $(CFLAGS) $< $(LIB) $(LDFLAGS) -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

bench:
	$(MAKE) -C bench all

clean:
	rm -f $(OBJS) $(LIB) $(TEST_BIN)
	$(MAKE) -C bench clean
