CC = clang
CFLAGS = -O3 -ffp-contract=fast -fno-math-errno -fno-trapping-math -Wall -Wextra -std=c11 -fPIC -Iinclude -DMLX_KANS_HAS_METAL=1
OBJCFLAGS = -O3 -ffp-contract=fast -fno-math-errno -fno-trapping-math -Wall -Wextra -fPIC -fobjc-arc -Iinclude -DMLX_KANS_HAS_METAL=1
LDFLAGS = -shared -framework Metal -framework Foundation -framework Accelerate -lm

LIB = libmlx_kans.dylib

all: $(LIB)

kan_math.o: csrc/kan_math.c include/mlx_kans.h
	$(CC) $(CFLAGS) -c $< -o $@

amx_backend.o: csrc/amx_backend.c include/mlx_kans.h
	$(CC) $(CFLAGS) -c $< -o $@

metal_runtime.o: csrc/metal_runtime.m include/mlx_kans.h
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(LIB): kan_math.o amx_backend.o metal_runtime.o
	$(CC) $(LDFLAGS) kan_math.o amx_backend.o metal_runtime.o -o $(LIB)

clean:
	rm -f *.o $(LIB)

.PHONY: all clean
