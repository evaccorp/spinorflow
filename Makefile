# =============================================================================
# SpinorFlow v3 :: Zero-Dependency Developer Makefile (Linux/POSIX CPU + CUDA)
#   (For native Windows MSVC + CUDA builds, see `build_win.ps1` or Bazel.)
#   Targets:
#     make cpu             Build native C++20 compilers (v2/v3 + standalone v3)
#     make test            Run full CPU verification suite + hygiene check
#     make portable-test   Verify portable non-AVX scalar path (-mno-avx)
#     make gpu             Syntax/PTX-compile CUDA headers (CUDA_ARCH=sm_89|sm_120a)
#     make check-clean     Run strict zero-PII & repository hygiene audit
#     make clean           Remove local build artifacts
# =============================================================================

CXX        ?= g++
NVCC       ?= nvcc
PYTHON     ?= python3
CUDA_ARCH  ?= sm_89
BUILD_DIR  ?= build
export PYTHONDONTWRITEBYTECODE := 1

CXXFLAGS_COMMON := -std=c++20 -O3 -pthread -Wall -Wextra -Wpedantic -Werror -Iinclude -Iinclude/spinorflow
CXXFLAGS_NATIVE := $(CXXFLAGS_COMMON) -march=native
CXXFLAGS_PORT   := $(CXXFLAGS_COMMON) -mtune=generic -mno-avx

.PHONY: all cpu test portable-test gpu check-clean clean

all: cpu

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

cpu: $(BUILD_DIR)/spinor_ir_compiler $(BUILD_DIR)/spinor_v3_compiler_standalone

$(BUILD_DIR)/spinor_ir_compiler: tools/spinor_ir_compiler.cpp include/spinorflow/platform_compat.h include/spinorflow/ir.h include/spinorflow/spinor_ir.h include/spinorflow/mobius_ir.h include/spinorflow/fusion_ir.h include/spinorflow/schedule_autotuner.h include/spinorflow/codegen_avx2_cpp.h include/spinorflow/codegen_llglab_cpu.h include/spinorflow/codegen_ptx_cpp.h include/spinorflow/codegen_llglab_ptx.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_NATIVE) tools/spinor_ir_compiler.cpp -o $@

$(BUILD_DIR)/spinor_v3_compiler_standalone: tools/spinor_ir_compiler.cpp include/spinorflow/platform_compat.h include/spinorflow/fusion_ir.h include/spinorflow/schedule_autotuner.h include/spinorflow/codegen_avx2_cpp.h include/spinorflow/codegen_llglab_cpu.h include/spinorflow/codegen_ptx_cpp.h include/spinorflow/codegen_llglab_ptx.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS_NATIVE) -DSPINORFLOW_V3_STANDALONE -fno-exceptions -fno-rtti tools/spinor_ir_compiler.cpp -o $@

test: cpu check-clean
	@mkdir -p $(BUILD_DIR)/syn_ckpts $(BUILD_DIR)/v2_hdrs
	@for p in go9_hybrid_32k hex9_mobius_32k go9_poincare_16k chess_poincare_60k \
	          go9_wcycle_l1 go9_wcycle_l2 hex9_wcycle_l2 chess_wcycle_l2_60k \
	          chess_wcycle_l2_256k multiscale_1mb_l4 multiscale_4mb_l6; do \
	  $(PYTHON) tools/make_synthetic_ctrl1.py --preset $$p --out $(BUILD_DIR)/syn_ckpts/$$p.ctrl1; \
	done
	$(CXX) $(CXXFLAGS_NATIVE) tests/test_unified_ir_and_scale.cpp -o $(BUILD_DIR)/test_unified_ir_and_scale
	$(BUILD_DIR)/test_unified_ir_and_scale \
	  --hybrid $(BUILD_DIR)/syn_ckpts/go9_hybrid_32k.ctrl1 \
	  --mobius $(BUILD_DIR)/syn_ckpts/hex9_mobius_32k.ctrl1 \
	  --p16k $(BUILD_DIR)/syn_ckpts/go9_poincare_16k.ctrl1 \
	  --p60k $(BUILD_DIR)/syn_ckpts/chess_poincare_60k.ctrl1 \
	  --wc1 $(BUILD_DIR)/syn_ckpts/go9_wcycle_l1.ctrl1 \
	  --wc2-go $(BUILD_DIR)/syn_ckpts/go9_wcycle_l2.ctrl1 \
	  --wc2-hex $(BUILD_DIR)/syn_ckpts/hex9_wcycle_l2.ctrl1 \
	  --wc2-chess $(BUILD_DIR)/syn_ckpts/chess_wcycle_l2_60k.ctrl1 \
	  --wc2-256k $(BUILD_DIR)/syn_ckpts/chess_wcycle_l2_256k.ctrl1 \
	  --scale-1mb $(BUILD_DIR)/syn_ckpts/multiscale_1mb_l4.ctrl1 \
	  --scale-4mb $(BUILD_DIR)/syn_ckpts/multiscale_4mb_l6.ctrl1
	$(BUILD_DIR)/spinor_ir_compiler --ckpt $(BUILD_DIR)/syn_ckpts/hex9_mobius_32k.ctrl1 --name v2_hex9_mobius_32k --out $(BUILD_DIR)/v2_hdrs/v2_hex9_mobius_32k_avx2.h
	$(BUILD_DIR)/spinor_ir_compiler --ckpt $(BUILD_DIR)/syn_ckpts/go9_poincare_16k.ctrl1 --name v2_go9_poincare_16k --out $(BUILD_DIR)/v2_hdrs/v2_go9_poincare_16k_avx2.h
	$(BUILD_DIR)/spinor_ir_compiler --ckpt $(BUILD_DIR)/syn_ckpts/go9_wcycle_l2.ctrl1 --name v2_go9_wcycle_l2 --out $(BUILD_DIR)/v2_hdrs/v2_go9_wcycle_l2_avx2.h
	$(BUILD_DIR)/spinor_ir_compiler --ckpt $(BUILD_DIR)/syn_ckpts/chess_wcycle_l2_60k.ctrl1 --name v2_chess_wcycle_l2 --out $(BUILD_DIR)/v2_hdrs/v2_chess_wcycle_l2_avx2.h
	$(BUILD_DIR)/spinor_ir_compiler --ckpt $(BUILD_DIR)/syn_ckpts/multiscale_1mb_l4.ctrl1 --name v2_multiscale_1mb_l4 --out $(BUILD_DIR)/v2_hdrs/v2_multiscale_1mb_l4_avx2.h
	$(CXX) $(CXXFLAGS_NATIVE) -mavx2 -mfma -mavxvnni -mf16c -I$(BUILD_DIR)/v2_hdrs \
	  tests/test_v2_avx2_compiler.cpp -o $(BUILD_DIR)/test_v2_avx2_compiler
	$(BUILD_DIR)/test_v2_avx2_compiler \
	  --mobius $(BUILD_DIR)/syn_ckpts/hex9_mobius_32k.ctrl1 \
	  --poincare $(BUILD_DIR)/syn_ckpts/go9_poincare_16k.ctrl1 \
	  --wcycle-go $(BUILD_DIR)/syn_ckpts/go9_wcycle_l2.ctrl1 \
	  --wcycle-ch $(BUILD_DIR)/syn_ckpts/chess_wcycle_l2_60k.ctrl1 \
	  --scale-1mb $(BUILD_DIR)/syn_ckpts/multiscale_1mb_l4.ctrl1
	$(CXX) $(CXXFLAGS_NATIVE) tests/test_v3_general_fusion.cpp -o $(BUILD_DIR)/test_v3_general_fusion
	$(BUILD_DIR)/test_v3_general_fusion
	@mkdir -p $(BUILD_DIR)/v3_hdrs
	$(BUILD_DIR)/spinor_v3_compiler_standalone --preset katahex_128k --name v3_katahex_128k --autotune --emit-avx2 $(BUILD_DIR)/v3_hdrs/v3_katahex_128k_avx2.h --emit-ptx $(BUILD_DIR)/v3_hdrs/v3_katahex_128k_ptx.cuh --plan-out $(BUILD_DIR)/v3_hdrs/v3_katahex_128k_plan.json
	$(BUILD_DIR)/spinor_v3_compiler_standalone --preset s7_xaxb_128k --name v3_s7_xaxb_128k --autotune --emit-avx2 $(BUILD_DIR)/v3_hdrs/v3_s7_xaxb_128k_avx2.h --emit-ptx $(BUILD_DIR)/v3_hdrs/v3_s7_xaxb_128k_ptx.cuh --plan-out $(BUILD_DIR)/v3_hdrs/v3_s7_xaxb_128k_plan.json
	$(BUILD_DIR)/spinor_v3_compiler_standalone --preset s8_spinorflow_128k --name v3_s8_spinorflow_128k --autotune --emit-avx2 $(BUILD_DIR)/v3_hdrs/v3_s8_spinorflow_128k_avx2.h --emit-ptx $(BUILD_DIR)/v3_hdrs/v3_s8_spinorflow_128k_ptx.cuh --plan-out $(BUILD_DIR)/v3_hdrs/v3_s8_spinorflow_128k_plan.json
	$(CXX) $(CXXFLAGS_NATIVE) -fno-exceptions -fno-rtti -mavx2 -mfma -mavxvnni -mf16c -I$(BUILD_DIR)/v3_hdrs \
	  tests/test_v3_standalone_compiler.cpp -o $(BUILD_DIR)/test_v3_standalone_compiler
	$(BUILD_DIR)/test_v3_standalone_compiler
	$(BUILD_DIR)/spinor_v3_compiler_standalone --preset llg_10m_e0 --name v3_llg_10m_e0 --gpu-arch sm_120a --emit-avx2 $(BUILD_DIR)/v3_hdrs/v3_llg_10m_e0_avx2.h --quiet
	$(BUILD_DIR)/spinor_v3_compiler_standalone --preset llg_10m_e2 --name v3_llg_10m_e2 --gpu-arch sm_120a --emit-avx2 $(BUILD_DIR)/v3_hdrs/v3_llg_10m_e2_avx2.h --quiet
	$(BUILD_DIR)/spinor_v3_compiler_standalone --preset llg_10m_e5 --name v3_llg_10m_e5 --gpu-arch sm_120a --emit-avx2 $(BUILD_DIR)/v3_hdrs/v3_llg_10m_e5_avx2.h --quiet
	$(BUILD_DIR)/spinor_v3_compiler_standalone --preset llg_10m_e6 --name v3_llg_10m_e6 --gpu-arch sm_120a --emit-avx2 $(BUILD_DIR)/v3_hdrs/v3_llg_10m_e6_avx2.h --quiet
	$(CXX) $(CXXFLAGS_NATIVE) -fno-exceptions -fno-rtti -mavx2 -mfma -mavxvnni -mf16c -I$(BUILD_DIR)/v3_hdrs \
	  tests/test_llglab_v3_compiler.cpp -o $(BUILD_DIR)/test_llglab_v3_compiler
	$(BUILD_DIR)/test_llglab_v3_compiler
	$(PYTHON) tests/test_v3_fusion_planner.py
	$(PYTHON) tests/test_codegen_smoke.py
	$(PYTHON) tests/test_autotune_cpu.py
	$(PYTHON) tests/test_autotune_v2_cli.py

portable-test: | $(BUILD_DIR)
	@mkdir -p $(BUILD_DIR)/syn_ckpts
	@for p in go9_hybrid_32k hex9_mobius_32k go9_poincare_16k chess_poincare_60k \
	          go9_wcycle_l1 go9_wcycle_l2 hex9_wcycle_l2 chess_wcycle_l2_60k \
	          chess_wcycle_l2_256k multiscale_1mb_l4 multiscale_4mb_l6; do \
	  $(PYTHON) tools/make_synthetic_ctrl1.py --preset $$p --out $(BUILD_DIR)/syn_ckpts/$$p.ctrl1; \
	done
	$(CXX) $(CXXFLAGS_PORT) tests/test_unified_ir_and_scale.cpp -o $(BUILD_DIR)/test_unified_portable
	$(BUILD_DIR)/test_unified_portable \
	  --hybrid $(BUILD_DIR)/syn_ckpts/go9_hybrid_32k.ctrl1 \
	  --mobius $(BUILD_DIR)/syn_ckpts/hex9_mobius_32k.ctrl1 \
	  --p16k $(BUILD_DIR)/syn_ckpts/go9_poincare_16k.ctrl1 \
	  --p60k $(BUILD_DIR)/syn_ckpts/chess_poincare_60k.ctrl1 \
	  --wc1 $(BUILD_DIR)/syn_ckpts/go9_wcycle_l1.ctrl1 \
	  --wc2-go $(BUILD_DIR)/syn_ckpts/go9_wcycle_l2.ctrl1 \
	  --wc2-hex $(BUILD_DIR)/syn_ckpts/hex9_wcycle_l2.ctrl1 \
	  --wc2-chess $(BUILD_DIR)/syn_ckpts/chess_wcycle_l2_60k.ctrl1 \
	  --wc2-256k $(BUILD_DIR)/syn_ckpts/chess_wcycle_l2_256k.ctrl1 \
	  --scale-1mb $(BUILD_DIR)/syn_ckpts/multiscale_1mb_l4.ctrl1 \
	  --scale-4mb $(BUILD_DIR)/syn_ckpts/multiscale_4mb_l6.ctrl1

# Compile-check GPU PTX + cuBLAS headers (zero GPU execution; requires nvcc)
gpu: | $(BUILD_DIR)
	@printf '#include "spinorflow/mobius_fused_ptx.cuh"\nint main() { return 0; }\n' > $(BUILD_DIR)/gpu_compile_check.cu
	$(NVCC) -std=c++20 -O3 -arch=$(CUDA_ARCH) -Xptxas=-v -Iinclude -Iinclude/spinorflow \
	  -c $(BUILD_DIR)/gpu_compile_check.cu -o $(BUILD_DIR)/gpu_compile_check.o

check-clean:
	bash tools/check_clean_release.sh

clean:
	rm -rf $(BUILD_DIR)
	find . -maxdepth 4 -name '__pycache__' -exec rm -rf {} +
