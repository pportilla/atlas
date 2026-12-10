# The Groebner library uses the header-only Boost.Multiprecision
# (binomial_fan.cpp). Preprocess its header while reading the Makefile, so a
# missing Boost stops the build before any compiler job starts.
ATLAS_BOOST_HEADER := boost/multiprecision/cpp_int.hpp
ATLAS_HASH := \#

ifeq ($(shell printf '$(ATLAS_HASH)include <$(ATLAS_BOOST_HEADER)>\n' | $(CXX) $(CPPFLAGS) -x c++ -E -o /dev/null - >/dev/null 2>&1 && echo yes),)
$(error Atlas requires the Boost headers, but $(CXX) cannot find <$(ATLAS_BOOST_HEADER)>. Install them (libboost-dev on Debian and Ubuntu, boost-devel on Fedora, RHEL and AlmaLinux, boost on Homebrew), or add -I and the directory that contains boost/ to CPPFLAGS. See docs/installation.md#build-atlas)
endif
