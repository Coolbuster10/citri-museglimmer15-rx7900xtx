# NemoChonk Nano 95B on a Radeon 880M (beta)

This branch, `nemochonk`, is a fork of [Citri for Muse Glimmer 1.5](https://github.com/kazuho/citri-museglimmer15-rx7900xtx) by Kazuho Oku.
All credit for that engine, its Vulkan runtime and its design goes to that project. The branch adds:

- **An engine for NemoChonk Nano 95B, IQ2_XXS** (`lib/citri/engine/nemochonk`, `shaders/nemo`), started with `bin/nemochonk`. It keeps the
  whole model on the GPU, reads and writes the model's chat and tool-call format, and can draft text that was in the chat before.
- **Support for integrated RDNA3.5 GPUs** in the Muse engine: a compute-only queue, short GPU jobs, and all quantized formats.

It is made for [AIMD](https://github.com/Coolbuster10/aimd), which builds it with `aimd build nemochonk`. It needs the `aimd` branch of
[Coolbuster10/citri](https://github.com/Coolbuster10/citri) next to it in a folder named `core`, and the gems `puma`, `rack` and `base64`.

Tested on one laptop only: Ryzen AI 9 365, Radeon 880M, 32 GB of shared memory, Linux with Mesa RADV. It needs about 26 GiB of free memory.
The layers were checked against [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), whose tokenizer and GGUF reader it also uses.

MIT, like the original. See [LICENSE](LICENSE).

## Other files of the model

`bin/nemochonk --check --model FILE --context-size N` says how much GPU memory a file would take, as JSON, or why the engine cannot run it, without loading it. The engine writes the chats itself, so it compares its text with what the file's own chat template writes for conversations of every kind, and refuses a file where they differ. How much the model thinks by default is taken from the file.
