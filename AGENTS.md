# Instructions for KunlunK200 (kunlunK200_lib)

This repository (`UnagiDojyou/kunlunK200_lib`) is an independent C++ userspace device library for Baidu Kunlun K200 (KL1). Follow these rules on every change to preserve the architecture, safety invariants, and clean packaging established in 0.8.0.

## General Rules

- **Documentation language:** Write all repository documentation (READMEs, guides, specs, `DEFAULTS.md`, `CHANGELOG.md`, `AGENTS.md`, and new reports) in **English**.
- **Code style:** Use ASCII punctuation in code and comments (`-`, `->`, `x`, `...`). Keep comments concise and avoid redundant narration.
- **License hygiene:** Preserve `LICENSE` (MIT) and existing third-party / origin attribution comments in kernel sources. Never commit vendor SDK archives, shared libraries (`libxpuapi.so`, `libxpurt.so`), model files, build trees, or benchmark logs into Git.

## Architecture & API Invariants (Do Not Break)

1. **Strict independence from `llama.cpp` / GGML:**
   - This library must build and run without GGML, `llama.cpp`, or model files.
   - Do **not** add `llama.cpp`-specific graph scheduling, split policy, or `GGML_KUNLUN_*` environment-variable reads inside this repository.
2. **Environment variable contract:**
   - `KUNLUN_KERNEL_DIR` is the **sole** runtime environment variable read by the production library (overriding the default path relative to `libkunlunk200.so`).
   - All test/benchmark-only environment variables must use the `K200_TEST_*` prefix and must never be read by production library code. Keep `DEFAULTS.md` synchronized with any contract change.
3. **Configuration, freezing, and error handling:**
   - Pass `kunlun::DeviceConfig` on first initialization and `kunlun::WeightConfig` (`v7`, `ref`, `w8`, `gu`, `gud`) into `kunlun::Q4Plan` **before allocation** so size queries, handle creation, and upload share one frozen decision.
   - Store data-dependent transfer outcomes (NMSE `<= 0.02` selects W4; `> 0.02` evaluates allowed W8 fallback or fails cleanly) separately as the effective placement on `CommonQ4Weight`; execution paths must consult effective placement.
   - **Q4 failure contract:** Q4 planning, loading, and transfer must return explicit, reasoned errors for unsupported shapes/configurations, capacity failures, or disallowed NMSE fallbacks, and must never call `std::abort()` or expose an incomplete handle. (Low-level runtime `check` / `require` helpers in `src/k200.cpp` still abort on unrecoverable device errors; prefer explicit error returns in new public APIs.)
4. **Source layout and public headers:**
   - Do **not** add production `.inc` files back into `src/`; keep implementation split into regular `.cpp` and internal `.h` units.
   - Public headers under `include/kunlun/` must **not** include vendor SDK headers (`xpu/runtime.h`, XDNN headers, etc.).
   - Keep correctness validation under `tests/` (`KUNLUN_BUILD_TESTS`) and performance benchmarks under `bench/` (`KUNLUN_BUILD_BENCHMARKS`).
5. **Hardware & thermal safety:**
   - Guard raw `select` / `copy` / `wait` sequences with `runtime_mutex()`.
   - Run hardware workloads through `k200-thermal-guard` (`tools/thermal-guard.py`). Keep thermal-latch handling separate from device-fault recovery:
     - **Device fault (`714`/`713`, state `E`):** Stop launching immediately and recover with `setup/recover.sh` only after stopping other jobs and confirming with the host operator (it uses `sudo` to reset and reload `kunlun.ko`).
     - **Thermal stop latch (`THERMAL_ABORT`):** Never continue launching workloads or use `setup/recover.sh` to bypass `THERMAL_ABORT`. Investigate cooling and wait for safe idle temperatures before clearing the latch.
   - When testing the 80 C simulated thermal stop latch, always point `K200_TEST_LOG_DIR` to a dedicated temporary directory separate from normal benchmarks.
   - Keep individual HBM allocations `<= 1 GiB` per KL1 address-region limits; PD0 and PD1 are the only valid device indices.
   - In `.xpu` kernels: always brace `xfence_unlock` inside conditionals, never build with `-mcpu=xpu2`, and never use cluster `GM2LM_ASYNC`, `GM2SM`, or `LM2SM`.

## Required Verification Before Committing

- **Docs-only changes:** Verify relative links, shell script syntax (`bash -n` if scripts changed), and `git diff --check`.
- **Code, kernel, or CMake changes:**
  - Build and run standalone tests (`KUNLUN_BUILD_TESTS=ON`) on hardware when modifying kernels, layouts, or runtime code.
  - Verify the installed CMake package path in a clean build directory and fresh install prefix (`find_package(KunlunK200 <ver> CONFIG REQUIRED)`), confirming execution both **without** `KUNLUN_KERNEL_DIR` (using installed kernels relative to `libkunlunk200.so`) and **with** an explicit `KUNLUN_KERNEL_DIR` override.
- **Release / publish step (separate from local commits):** Push verified library commits before updating the submodule pin in `kunlunK200_llama.cpp`.
