"""`atlas update` pulls Atlas and the Resolution Zoo by fast-forward and rebuilds.

Each test clones a throwaway Atlas (the real launcher and updater with a
recording Makefile) and a throwaway catalogue from local bare repositories.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]

MAKEFILE = """\
all:
\t@test -z "$(FAIL_BUILD)"
\t@echo "all $(BUILD_FLAVOUR)" >> "$(UPDATE_LOG)"
clean:
\t@echo clean >> "$(UPDATE_LOG)"
"""


@unittest.skipUnless(shutil.which("git") and shutil.which("make"), "needs git and make")
class UpdateCommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="atlas-update-"))
        self.addCleanup(shutil.rmtree, self.tmp)
        (self.tmp / "gitconfig").write_text("")
        self.log = self.tmp / "build.log"
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith(("GIT_", "MAKE", "ATLAS_")) and key != "MFLAGS"}
        self.env.update({
            "GIT_CONFIG_GLOBAL": str(self.tmp / "gitconfig"), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "Atlas", "GIT_AUTHOR_EMAIL": "atlas@example.org",
            "GIT_COMMITTER_NAME": "Atlas", "GIT_COMMITTER_EMAIL": "atlas@example.org",
            "UPDATE_LOG": str(self.log),
        })
        atlas_seed = self.tmp / "seed-atlas"
        (atlas_seed / "tools").mkdir(parents=True)
        shutil.copy2(ROOT / "atlas", atlas_seed / "atlas")
        shutil.copy2(ROOT / "tools" / "update.sh", atlas_seed / "tools" / "update.sh")
        (atlas_seed / "Makefile").write_text(MAKEFILE)
        (atlas_seed / "notes.txt").write_text("first\n")
        zoo_seed = self.tmp / "seed-zoo"
        zoo_seed.mkdir()
        (zoo_seed / "index.json").write_text("[]\n")
        self.checkout = self.tmp / "work" / "atlas"
        self.zoo = self.tmp / "work" / "resolution-zoo"
        for seed, clone in ((atlas_seed, self.checkout), (zoo_seed, self.zoo)):
            self.git(seed, "init", "-q", "-b", "main")
            self.git(seed, "add", "-A")
            self.git(seed, "commit", "-q", "-m", "first")
            bare = self.tmp / f"{seed.name}.git"
            self.git(self.tmp, "clone", "-q", "--bare", str(seed), str(bare))
            self.git(seed, "remote", "add", "origin", str(bare))
            self.git(self.tmp, "clone", "-q", str(bare), str(clone))

    def git(self, cwd, *args):
        reply = subprocess.run(["git", *args], cwd=cwd, env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(reply.returncode, 0, reply.stderr)
        return reply.stdout.strip()

    def publish(self, seed, name, text):
        seed = self.tmp / seed
        (seed / name).write_text(text)
        self.git(seed, "commit", "-q", "-am", f"change {name}")
        self.git(seed, "push", "-q", "origin", "main")
        return self.git(seed, "rev-parse", "HEAD")

    def update(self, *args, interpreter=False, cwd=None, **env):
        argv = [str(self.checkout / "atlas"), "update", *args]
        if interpreter:
            argv.insert(0, sys.executable)
        return subprocess.run(argv, cwd=cwd or self.tmp, env={**self.env, **env},
                              capture_output=True, text=True, timeout=60)

    def builds(self):
        return self.log.read_text().splitlines() if self.log.exists() else []

    def test_pulls_atlas_and_the_zoo_then_builds(self):
        atlas_head = self.publish("seed-atlas", "notes.txt", "second\n")
        zoo_head = self.publish("seed-zoo", "index.json", "[1]\n")
        reply = self.update("-j", "2")
        self.assertEqual(reply.returncode, 0, reply.stderr)
        self.assertEqual(self.git(self.checkout, "rev-parse", "HEAD"), atlas_head)
        self.assertEqual(self.git(self.zoo, "rev-parse", "HEAD"), zoo_head)
        self.assertIn("1 new commit:", reply.stdout)
        self.assertIn("change notes.txt", reply.stdout)
        self.assertIn("Building Atlas with 2 jobs", reply.stdout)
        self.assertEqual(self.builds(), ["all "])

    def test_an_interpreter_caller_runs_the_same_updater(self):
        reply = self.update(interpreter=True)
        self.assertEqual(reply.returncode, 0, reply.stderr)
        self.assertIn("Atlas is already at", reply.stdout)
        self.assertIn("Resolution Zoo is already at", reply.stdout)
        self.assertEqual(self.builds(), ["all "])

    def test_a_pull_that_would_overwrite_local_changes_stops_before_building(self):
        before = self.git(self.checkout, "rev-parse", "HEAD")
        self.publish("seed-atlas", "notes.txt", "second\n")
        (self.checkout / "notes.txt").write_text("mine\n")
        reply = self.update()
        self.assertEqual(reply.returncode, 1)
        self.assertIn("Atlas is unchanged and was not rebuilt", reply.stderr)
        self.assertEqual(self.git(self.checkout, "rev-parse", "HEAD"), before)
        self.assertEqual((self.checkout / "notes.txt").read_text(), "mine\n")
        self.assertEqual(self.builds(), [])

    def test_a_branch_without_upstream_is_not_updated(self):
        self.git(self.checkout, "switch", "-q", "-c", "experiment")
        reply = self.update()
        self.assertEqual(reply.returncode, 1)
        self.assertIn("branch experiment has no upstream", reply.stderr)
        self.assertEqual(self.builds(), [])

    def test_a_copy_outside_git_is_refused(self):
        copy = self.tmp / "unpacked"
        shutil.copytree(self.checkout, copy, ignore=shutil.ignore_patterns(".git"))
        reply = subprocess.run([str(copy / "atlas"), "update"], cwd=self.tmp, env=self.env,
                               capture_output=True, text=True, timeout=30)
        self.assertEqual(reply.returncode, 1)
        self.assertIn("is not a git checkout", reply.stderr)
        self.assertEqual(self.builds(), [])

    def test_a_zoo_that_cannot_fast_forward_is_reported_and_atlas_still_builds(self):
        atlas_head = self.publish("seed-atlas", "notes.txt", "second\n")
        zoo_before = self.git(self.zoo, "rev-parse", "HEAD")
        self.publish("seed-zoo", "index.json", "[1]\n")
        (self.zoo / "index.json").write_text("[2]\n")
        reply = self.update()
        self.assertEqual(reply.returncode, 0, reply.stderr)
        self.assertIn("could not fast-forward", reply.stderr)
        self.assertIn("The Resolution Zoo was not updated", reply.stderr)
        self.assertEqual(self.git(self.zoo, "rev-parse", "HEAD"), zoo_before)
        self.assertEqual((self.zoo / "index.json").read_text(), "[2]\n")
        self.assertEqual(self.git(self.checkout, "rev-parse", "HEAD"), atlas_head)
        self.assertEqual(self.builds(), ["all "])

    def test_atlas_zoo_dir_selects_the_catalogue(self):
        elsewhere = self.tmp / "catalogue"
        self.zoo.rename(elsewhere)
        zoo_head = self.publish("seed-zoo", "index.json", "[1]\n")
        reply = self.update(ATLAS_ZOO_DIR="catalogue")
        self.assertEqual(reply.returncode, 0, reply.stderr)
        self.assertEqual(self.git(elsewhere, "rev-parse", "HEAD"), zoo_head)

    def test_a_missing_zoo_is_skipped(self):
        shutil.rmtree(self.zoo)
        reply = self.update()
        self.assertEqual(reply.returncode, 0, reply.stderr)
        self.assertNotIn("Resolution Zoo", reply.stdout + reply.stderr)
        self.assertEqual(self.builds(), ["all "])

    def test_the_build_environment_and_clean(self):
        (self.tmp / "env.sh").write_text("BUILD_FLAVOUR=toolset\nexport BUILD_FLAVOUR\n")
        reply = self.update("--clean", ATLAS_BUILD_ENV="env.sh")
        self.assertEqual(reply.returncode, 0, reply.stderr)
        self.assertEqual(self.builds(), ["clean", "all toolset"])

    def test_a_failed_build_is_reported(self):
        head = self.publish("seed-atlas", "notes.txt", "second\n")
        reply = self.update(FAIL_BUILD="1")
        self.assertEqual(reply.returncode, 1)
        self.assertIn("the build failed", reply.stderr)
        self.assertEqual(self.git(self.checkout, "rev-parse", "HEAD"), head)

    def test_bad_arguments(self):
        for args in (["--bogus"], ["-j", "0"], ["-j", "many"], ["-j"]):
            with self.subTest(args=args):
                reply = self.update(*args)
                self.assertEqual(reply.returncode, 2)
                self.assertIn("usage: atlas update", reply.stderr + reply.stdout)
        self.assertEqual(self.builds(), [])


if __name__ == "__main__":
    unittest.main()
