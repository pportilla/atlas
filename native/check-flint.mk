# Check while reading the Makefile so parallel builds cannot start compiler
# jobs before an incompatible dependency is rejected.
# Read the same checkout-specific settings from the root and native builds.
-include $(dir $(lastword $(MAKEFILE_LIST)))config.local.mk
PKG_CONFIG ?= pkg-config
ATLAS_FLINT_MIN_VERSION := 3.6

ifeq ($(shell $(PKG_CONFIG) --version >/dev/null 2>&1 && echo yes),)
$(error Atlas requires pkg-config to find FLINT >= $(ATLAS_FLINT_MIN_VERSION). Install pkg-config or set PKG_CONFIG to its executable. See docs/installation.md#build-atlas)
endif

ATLAS_FLINT_VERSION := $(shell $(PKG_CONFIG) --modversion flint 2>/dev/null)
ifeq ($(ATLAS_FLINT_VERSION),)
$(error Atlas requires FLINT >= $(ATLAS_FLINT_MIN_VERSION), but $(PKG_CONFIG) cannot find flint. Install the FLINT development files and set PKG_CONFIG_PATH to the directory containing flint.pc if needed. See docs/installation.md#build-atlas)
endif

ifeq ($(shell $(PKG_CONFIG) --atleast-version=$(ATLAS_FLINT_MIN_VERSION) flint >/dev/null 2>&1 && echo yes),)
$(error Atlas requires FLINT >= $(ATLAS_FLINT_MIN_VERSION), but $(PKG_CONFIG) found $(ATLAS_FLINT_VERSION). Install a supported FLINT version and ensure PKG_CONFIG_PATH selects its flint.pc. See docs/installation.md#build-atlas)
endif
