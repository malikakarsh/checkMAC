CFLAGS := -std=c11 -O3 -Wall -Wextra

build/host: host.c transformer.c transformer.h
	@mkdir -p build
	$(CC) $(CFLAGS) host.c transformer.c -lm -o $@

clean:
	rm -rf build

.PHONY: clean
