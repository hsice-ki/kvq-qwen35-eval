# Project rules

- GitHub CI stays light: compile and syntax checks only, no torch install, done in seconds. Selftests, real-model and GPU tests run locally with `./test_gpu.sh` on gpu-server's 3060. Never add long-running or model jobs to CI.
