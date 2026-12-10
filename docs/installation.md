# Installation guide

Choose [Build Atlas](#build-atlas) to run the examples on Linux, or [Build the manual](#build-the-manual) for a browsable copy of the documentation.

## Build Atlas

You will need Python 3.10 or later, a C++17 compiler, GNU Make, pkg-config, and the development libraries for GMP (including gmpxx), FLINT, JsonCpp and Normaliz. The CPU runtime uses the Python standard library. On Debian or Ubuntu, install the prerequisites and check the version of FLINT.

```sh
sudo apt update
sudo apt install git build-essential pkg-config python3 libgmp-dev libmpfr-dev \
    libflint-dev libjsoncpp-dev libnormaliz-dev
pkg-config --modversion flint
```

Atlas requires FLINT 3.6 or later. The `apt` command installs your distribution's version, which may be older; `pkg-config --modversion flint` only reports the version it finds. If that version is too old, install FLINT 3.6.0, the version tested with Atlas. If pkg-config still finds the older installation, set `PKG_CONFIG_PATH` to the directory containing the newer installation's `flint.pc` file and use that environment for the build. [FLINT releases](https://flintlib.org/downloads.html) · [FLINT build instructions](https://flintlib.org/doc/guide/getting-started/building.html)

Clone the repository and compile Atlas.

```sh
git clone https://github.com/pportilla/atlas.git
cd atlas
make -j4
```

`make` automatically checks the FLINT version before starting any compiler jobs, including parallel builds. A missing or older FLINT installation stops the build with a message explaining how to select a supported version. Run `make check-deps` to check FLINT without compiling; set `PKG_CONFIG=/path/to/pkg-config` if you use a different pkg-config executable. `make clean` and `make docs` remain available without FLINT.

After changing the FLINT installation or its selection through pkg-config, run `make clean` before rebuilding, or `./atlas update --clean`, so every object uses the selected version.

In this directory, `./atlas` opens the mathematical prompt and `./atlas --help` lists the command-line interfaces. Take the [tour](tour.md) or [run an Atlas script](tutorial/prompt-and-scripts.md#run-or-save-a-calculation).

## Install the Resolution Zoo

To browse resolution records at `./atlas serve` or run `zoo_search` at the prompt, clone the catalogue once. Run this from the Atlas source directory.

```sh
git clone https://github.com/pportilla/resolution-zoo.git ../resolution-zoo
```

Atlas reads this checkout offline, and [`./atlas update`](#update-atlas) pulls it along with Atlas. If you keep the data elsewhere, set `ATLAS_ZOO_DIR` to that checkout's absolute path before starting Atlas. The solver itself can run independently of the catalogue. [Catalogue format and regeneration](thematic/resolution-records.md#resolution-zoo-catalogue)

## Update Atlas

Run `./atlas update` in your clone to bring Atlas up to date. It pulls the branch you are on from its upstream, pulls the [Resolution Zoo](#install-the-resolution-zoo) checkout that Atlas reads, and rebuilds Atlas with `make`.

```sh
./atlas update
```

Both pulls only fast-forward. If the clone has local commits, or uncommitted changes that the new version would overwrite, the update stops before building and leaves the clone as it was. A Zoo checkout that cannot fast-forward is reported and left unchanged, and Atlas is still rebuilt. The build runs one job per processor, up to eight; choose the number with `-j N`. After changing the FLINT installation, `./atlas update --clean` rebuilds every object.

If the build needs settings of its own, such as a compiler toolset or a FLINT installation outside the system directories, put them in a shell file and name it in `ATLAS_BUILD_ENV`. The update reads that file before running `make`.

```sh
ATLAS_BUILD_ENV=$HOME/atlas-build.env ./atlas update
```

The exit status is 0 when Atlas is updated and built, 1 when the pull or the build fails, and 2 for an invalid argument. `./atlas update --help` summarizes the options.

## Build the manual

The manual needs Python 3.10 or later and GNU Make. From the top of a source checkout or an unpacked archive, install the documentation dependencies in a virtual environment. On Debian and Ubuntu, the `python3-venv` package supplies the environment creator.

```sh
python3 -m venv build/docs-env
. build/docs-env/bin/activate
python -m pip install -r requirements-docs.txt
make docs
```

Open `build/docs/index.html` in a browser. The pages and search index are static. For typeset formulas and diagrams, the browser loads KaTeX and Mermaid from jsDelivr. To publish a copy, serve the contents of `build/docs/` with a static web server. To choose another output directory, use `make docs DOCS_OUT=path/to/site`.

## Check a build

Once Atlas and the documentation dependencies are installed, run `make check-docs` to check internal links, the function reference and the results printed in the worked examples. To run the full test suite, use the same virtual environment.

```sh
python -m pip install -r requirements-test.txt
make test
```

The comparison tests use Singular when it is installed. The [benchmark reports](../benchmarks/README.md) describe how to reproduce individual comparisons.
