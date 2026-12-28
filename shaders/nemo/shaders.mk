# The NemoChonk kernels: make -f shaders/nemo/shaders.mk
NEMO = $(patsubst shaders/nemo/%.comp,build/nemo/%.spv,$(wildcard shaders/nemo/*.comp))
all: $(NEMO)
build/nemo/%.spv: shaders/nemo/%.comp shaders/nemo/common.glsl shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl
	@mkdir -p build/nemo
	glslc --target-env=vulkan1.3 -O $< -o $@
