PYTHON ?= python3
DOCS_OUT ?= build/docs

# Keep cleanup, documentation generation and non-FLINT helpers usable before
# dependencies are installed. Check the whole build before launching submakes.
FLINT_GOALS := all plane jung newton groebner gpu test test-gpu test-triton test-device-parity bench check-docs check-deps test-cohomology bench-cohomology
ifneq ($(filter $(FLINT_GOALS),$(if $(MAKECMDGOALS),$(MAKECMDGOALS),all)),)
include native/check-flint.mk
endif
# Every goal that builds the Groebner library also needs the Boost headers.
BOOST_GOALS := $(filter-out plane jung newton,$(FLINT_GOALS))
ifneq ($(filter $(BOOST_GOALS),$(if $(MAKECMDGOALS),$(MAKECMDGOALS),all)),)
include native/check-boost.mk
endif

.PHONY: all ordinary plane jung chain toric newton groebner gpu test check-deps check-native-boundary test-gpu test-triton test-device-parity bench docs check-docs clean test-cohomology bench-cohomology
all: ordinary plane jung chain toric newton groebner
check-deps:
	@echo "FLINT $(ATLAS_FLINT_VERSION) meets the minimum version $(ATLAS_FLINT_MIN_VERSION)."
	@echo "$(CXX) finds the Boost headers."
ordinary:
	$(MAKE) -C native
plane:
	$(MAKE) -C native -f plane.mk
jung:
	$(MAKE) -C native -f jung.mk
chain:
	$(MAKE) -C native -f chain.mk
toric:
	$(MAKE) -C native -f toric.mk
newton:
	$(MAKE) -C native -f face_gb.mk
	$(MAKE) -C native -f newton_fan.mk
groebner:
	$(MAKE) -C native -f groebner.mk
gpu: all
	$(MAKE) -C native gpu
	$(MAKE) -C native -f groebner.mk gpu
test-gpu: gpu
	$(PYTHON) -m unittest tests.test_native_opencl tests.test_native_chart_batch \
		tests.test_gpu_trace_rows tests.test_gpu_normal_form tests.test_replay_scope tests.test_gpu_resolution
test-triton: all
	$(PYTHON) -c 'import sys; from engine.gpu_replay import triton_available; sys.exit(0 if triton_available() else "No usable physical Triton device at the selected index")'
	$(PYTHON) -m unittest tests.test_native_chart_batch tests.test_gpu_trace_rows tests.test_gpu_normal_form \
		tests.test_gpu_rank tests.test_gpu_replay tests.test_gpu_resolution \
		tests.test_gpu_polynomial tests.test_gpu_marked_arithmetic tests.test_gpu_factor_division \
		tests.test_gpu_crt tests.test_matrix_analysis tests.test_modular_arithmetic tests.test_hensel_factors \
		tests.test_polynomial_arithmetic_modes tests.test_gpu_finite_fields tests.test_triton_native_ir \
		tests.test_gpu_matrix
# The device layers of native/DEVICE.md, then the algorithms built on them with every
# eligible operation forced onto the device. Answers must equal the host's.
DEVICE_PARITY_TESTS := tests.test_gpu_matrix tests.test_matrix_analysis tests.test_finite_saturation \
	tests.test_jacobian_ring tests.test_ae_graded tests.test_ae_special tests.test_ae_codimension_interface \
	tests.test_centre_selection tests.test_near_locus tests.test_small_extension_basis
DEVICE_PARITY_TESTS += tests.test_groebner_chow tests.test_groebner.ModularRouteTests.test_routes_taken_when_coefficients_swell
DEVICE_PARITY_TESTS += tests.test_bernstein_sato
test-device-parity: all
	$(PYTHON) -c 'import sys; from engine.gpu_replay import triton_available; sys.exit(0 if triton_available() else "No usable physical Triton device at the selected index")'
	ATLAS_DEVICE_MIN_WORK=0 RESOLUTION_GPU_BACKEND=triton $(PYTHON) -m unittest $(DEVICE_PARITY_TESTS)
# Jacobian rings, cycle classes and certificates: the native module through every public entry point.
COHOMOLOGY_TESTS = \
	tests.test_jacobian_ring \
	tests.test_jacobian_budgets \
	tests.test_jacobian_resources \
	tests.test_jacobian_nonlinear \
	tests.test_jacobian_certificates \
	tests.test_jacobian_records \
	tests.test_jacobian_operators \
	tests.test_jacobian_lifetime \
	tests.test_jacobian_ownership \
	tests.test_native_math_boundary.NativeMathBoundaryTests
test-cohomology: groebner
	$(PYTHON) -m unittest $(COHOMOLOGY_TESTS)
bench-cohomology: groebner
	$(PYTHON) benchmarks/jacobian_ring.py --trials 5
check-native-boundary:
	$(PYTHON) -m unittest tests.test_native_math_boundary
test: all
	$(MAKE) -C native -f groebner.mk test-verify
	$(PYTHON) -m unittest discover -s tests -v
bench: all
	$(PYTHON) benchmarks/resolve.py
docs:
	$(PYTHON) docs/site/build.py --out "$(DOCS_OUT)"
check-docs: all
	$(PYTHON) -c 'import markdown_it'
	$(PYTHON) -m unittest tests.test_docs_site tests.test_function_reference tests.test_documented_examples
clean:
	$(MAKE) -C native clean
