#!/bin/sh
# `atlas update`: fast-forward this Atlas checkout to its upstream branch,
# fast-forward the Resolution Zoo checkout that Atlas reads, and rebuild.
# The launcher runs this before any Python starts, so it also repairs a
# checkout whose Python side or native build is broken.

usage() {
    cat <<'EOF'
usage: atlas update [--clean] [-j N]

Pull the latest Atlas into this checkout, pull the Resolution Zoo catalogue
that it reads, and rebuild Atlas. Pulls only fast-forward: a checkout with
local commits, or with uncommitted changes that the pull would overwrite,
stays as it is.

  --clean    run "make clean" first, as after changing the FLINT installation
  -j N       run N compiler jobs (default: the number of CPUs, at most 8)

ATLAS_BUILD_ENV names a shell file to read before building, for example one
that selects the compiler or the FLINT installation.
EOF
}

fail() {
    echo "atlas update: $*" >&2
    exit 1
}

clean=
jobs=
while [ $# -gt 0 ]; do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --clean) clean=1 ;;
        -j) [ $# -ge 2 ] || { usage >&2; exit 2; }; jobs=$2; shift ;;
        -j*) jobs=${1#-j} ;;
        *) echo "atlas update: unknown argument $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
case $jobs in
    '')
        jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null)
        case $jobs in ''|*[!0-9]*) jobs=4 ;; esac
        [ "$jobs" -gt 8 ] && jobs=8
        [ "$jobs" -lt 1 ] && jobs=1 ;;
    *[!0-9]*|0*) echo "atlas update: -j needs a positive number of jobs" >&2; usage >&2; exit 2 ;;
esac

# Relative paths in ATLAS_ZOO_DIR and ATLAS_BUILD_ENV mean what they mean to
# the caller, as when Atlas itself reads ATLAS_ZOO_DIR.
absolute() {
    case $1 in
        "~"|"~/"*) echo "$HOME${1#"~"}" ;;
        /*) echo "$1" ;;
        *) echo "$start_dir/$1" ;;
    esac
}
start_dir=$(pwd)
atlas_dir=$(cd "$(dirname "$0")/.." && pwd -P) || exit 1
[ -z "${ATLAS_BUILD_ENV-}" ] || ATLAS_BUILD_ENV=$(absolute "$ATLAS_BUILD_ENV")
cd "$atlas_dir" || exit 1
command -v git >/dev/null 2>&1 || fail "git is not installed."
[ "$(git rev-parse --show-toplevel 2>/dev/null)" = "$atlas_dir" ] ||
    fail "$atlas_dir is not a git checkout. Clone https://github.com/pportilla/atlas.git to update with atlas update."
branch=$(git symbolic-ref --quiet --short HEAD) ||
    fail "$atlas_dir is not on a branch. Check out main, then run atlas update again."
upstream=$(git rev-parse --abbrev-ref --symbolic-full-name '@{upstream}' 2>/dev/null) ||
    fail "branch $branch has no upstream. Run git branch --set-upstream-to=origin/main, then atlas update again."

# A failed pull leaves the checkout and the build as they were.
before=$(git rev-parse HEAD)
echo "Pulling $upstream into $atlas_dir"
git pull --ff-only --quiet ||
    fail "could not fast-forward $branch to $upstream; Atlas is unchanged and was not rebuilt."
after=$(git rev-parse HEAD)
if [ "$before" = "$after" ]; then
    echo "Atlas is already at $(git log -1 --format='%h %cs %s')"
else
    count=$(git rev-list --count "$before..$after")
    commits=commits
    [ "$count" = 1 ] && commits=commit
    echo "Atlas $(git rev-parse --short "$before") -> $(git log -1 --format='%h %cs'), $count new $commits:"
    git --no-pager log --format='  %h %s' -n 10 "$before..$after"
    [ "$count" -gt 10 ] && echo "  ... and $((count - 10)) more"
fi

# The catalogue is optional. Atlas reads $ATLAS_ZOO_DIR, else ../resolution-zoo.
if [ -n "${ATLAS_ZOO_DIR-}" ]; then
    zoo=$(absolute "$ATLAS_ZOO_DIR")
else
    zoo=$atlas_dir/../resolution-zoo
fi
zoo_failed=
if [ -d "$zoo" ]; then
    zoo=$(cd "$zoo" && pwd -P)
    if [ "$(git -C "$zoo" rev-parse --show-toplevel 2>/dev/null)" != "$zoo" ]; then
        echo "Resolution Zoo: $zoo is not a git checkout; not updated." >&2
        zoo_failed=1
    else
        echo "Pulling the Resolution Zoo into $zoo"
        zoo_before=$(git -C "$zoo" rev-parse HEAD)
        if git -C "$zoo" pull --ff-only --quiet; then
            if [ "$zoo_before" = "$(git -C "$zoo" rev-parse HEAD)" ]; then
                echo "Resolution Zoo is already at $(git -C "$zoo" log -1 --format='%h %cs')"
            else
                echo "Resolution Zoo $(git -C "$zoo" rev-parse --short "$zoo_before") -> $(git -C "$zoo" log -1 --format='%h %cs')"
            fi
        else
            echo "Resolution Zoo: could not fast-forward $zoo; it is unchanged." >&2
            zoo_failed=1
        fi
    fi
fi

if [ -n "${ATLAS_BUILD_ENV-}" ]; then
    [ -r "$ATLAS_BUILD_ENV" ] || fail "cannot read ATLAS_BUILD_ENV=$ATLAS_BUILD_ENV."
    . "$ATLAS_BUILD_ENV" || fail "reading ATLAS_BUILD_ENV=$ATLAS_BUILD_ENV failed."
fi
make=${MAKE:-make}
if [ -n "$clean" ]; then
    "$make" clean || fail "make clean failed."
fi
echo "Building Atlas with $jobs jobs"
"$make" -j"$jobs" ||
    fail "the build failed. The source is updated; fix the build environment and run atlas update again."
echo "Atlas is up to date at $(git log -1 --format='%h %cs')."
[ -z "$zoo_failed" ] || echo "The Resolution Zoo was not updated; see the message above." >&2
exit 0
