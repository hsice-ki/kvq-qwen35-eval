# Project rules

- CI (`.github/workflows/`) runs only the quick unit selftests. Never add real-model, GPU, or CPU model-inference jobs to CI; those tests run locally with `./test_gpu.sh` on gpu-server's 3060.
