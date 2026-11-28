CC := gcc
CFLAGS := -Wall -Wextra -Werror -O2 -std=c11
LDFLAGS := -lm

.PHONY: all test clean

all: add_model

add_model: main.c model.c model.h
	$(CC) $(CFLAGS) -o $@ main.c model.c $(LDFLAGS)

test_model: test_model.c model.c model.h
	$(CC) $(CFLAGS) -o $@ test_model.c model.c $(LDFLAGS)

test: test_model
	./test_model

clean:
	rm -f add_model test_model
