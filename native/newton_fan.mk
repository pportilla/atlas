include check-flint.mk

CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic
NORMALIZ_LIBS ?= -lnormaliz $(shell $(PKG_CONFIG) --exists e-antic && $(PKG_CONFIG) --libs e-antic || (test -e /usr/include/e-antic/renf_class.hpp && echo -leanticxx)) -lgmpxx -lgmp

.PHONY: all
HELPER_SUFFIX := $(if $(filter Darwin,$(shell uname -s)),dylib,so)
ifeq ($(shell uname -s),Darwin)
SMALL_FAN := build/libsmall_newton_fan.dylib
SMALL_FAN_SHARED := -dynamiclib
else
SMALL_FAN := build/libsmall_newton_fan.so
SMALL_FAN_SHARED := -shared
endif
all: build/newton_fan $(SMALL_FAN) build/libnewton_fan.$(HELPER_SUFFIX)
build/libnewton_fan.$(HELPER_SUFFIX): newton_fan.cpp
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(shell $(PKG_CONFIG) --cflags jsoncpp flint) -DATLAS_HELPER_LIBRARY -fPIC -fvisibility=hidden $(SMALL_FAN_SHARED) $< -o $@ $(LDFLAGS) $(NORMALIZ_LIBS) $(shell $(PKG_CONFIG) --libs jsoncpp flint)

$(SMALL_FAN): newton_fan.cpp
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(shell $(PKG_CONFIG) --cflags jsoncpp flint) -DATLAS_SMALL_NEWTON_FAN -fPIC $(SMALL_FAN_SHARED) $< -o $@ $(LDFLAGS) $(shell $(PKG_CONFIG) --libs jsoncpp flint) -lgmpxx -lgmp

build/newton_fan: newton_fan.cpp
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(shell $(PKG_CONFIG) --cflags jsoncpp flint) $< -o $@ $(LDFLAGS) $(NORMALIZ_LIBS) $(shell $(PKG_CONFIG) --libs jsoncpp flint)
