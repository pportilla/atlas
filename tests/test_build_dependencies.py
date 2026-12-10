"""Build preflight checks, isolated from installed libraries and native outputs."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("make"), "GNU Make is required")
class BuildDependencyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.native = self.root / "native"
        self.native.mkdir()
        shutil.copy2(ROOT / "Makefile", self.root / "Makefile")
        # Keep the actual build rules, but no source or output is needed to
        # check rejection and dry-run acceptance of the dependency version.
        for source in (ROOT / "native").iterdir():
            if source.is_file() and source.name != "config.local.mk":
                destination = self.native / source.name
                if source.name == "Makefile" or source.suffix == ".mk":
                    shutil.copy2(source, destination)
                else:
                    destination.touch()
        self.pkg_config = self.root / "test-pkg-config"
        self.pkg_config.write_text("""#!/bin/sh
case "$1" in
    --version) echo 1.8.1 ;;
    --modversion)
        test "$ATLAS_TEST_FLINT" != missing || exit 1
        printf '%s\\n' "$ATLAS_TEST_FLINT" ;;
    --atleast-version=*)
        case "$ATLAS_TEST_FLINT" in
            3.6.0|3.7.0|4.0.0) exit 0 ;;
            *) exit 1 ;;
        esac ;;
    --exists) test "$ATLAS_TEST_FLINT" != missing ;;
    --cflags) echo -I/atlas-test-flint/include ;;
    --libs)
        case " $* " in
            *" flint "*) echo -L/atlas-test-flint/lib -lflint ;;
            *) echo -ljsoncpp ;;
        esac ;;
    *) exit 1 ;;
esac
""")
        self.pkg_config.chmod(0o755)
        self.compiler_called = self.root / "compiler-called"
        self.compiler = self.root / "test-compiler"
        # Preprocessing is the Boost header probe; anything else is a compiler job.
        self.compiler.write_text("""#!/bin/sh
case " $* " in
    *" -E "*)
        case "$ATLAS_TEST_BOOST" in
            missing) exit 1 ;;
            local) case " $* " in *" -I/atlas-test-boost/include "*) exit 0 ;; *) exit 1 ;; esac ;;
            *) exit 0 ;;
        esac ;;
esac
: > "$ATLAS_TEST_COMPILER_CALLED"
exit 91
""")
        self.compiler.chmod(0o755)

    def make(self, *goals, version="3.4.0", native_makefile=None,
             dry_run=False, pkg_config=None, boost="present"):
        environment = os.environ.copy()
        for name in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "GNUMAKEFLAGS"):
            environment.pop(name, None)
        environment.update(PKG_CONFIG=str(self.pkg_config), ATLAS_TEST_FLINT=version, ATLAS_TEST_BOOST=boost,
                           ATLAS_TEST_COMPILER_CALLED=str(self.compiler_called))
        command = ["make", "--no-print-directory", "-j16"]
        if dry_run:
            command.append("-n")
        if native_makefile:
            command.extend(["-f", native_makefile])
        if pkg_config:
            command.append(f"PKG_CONFIG={pkg_config}")
        command.extend([f"CXX={self.compiler}", f"PYTHON={sys.executable}", *goals])
        return subprocess.run(command, cwd=self.native if native_makefile else self.root,
                              env=environment, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=15)

    def assert_old_flint_rejected(self, result):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("FLINT", result.stdout)
        self.assertIn("3.6", result.stdout)
        self.assertIn("3.4.0", result.stdout)
        self.assertIn("docs/installation.md", result.stdout)
        self.assertFalse(self.compiler_called.exists(), result.stdout)

    def test_parallel_default_build_rejects_old_flint_before_compiling(self):
        self.assert_old_flint_rejected(self.make())
        self.assertFalse((self.native / "build").exists())

    def test_explicit_build_targets_reject_old_flint(self):
        for goal in ("all", "plane", "jung", "newton", "groebner", "gpu",
                     "test", "test-gpu", "test-triton", "bench", "check-docs", "check-deps"):
            with self.subTest(goal=goal):
                self.assert_old_flint_rejected(self.make(goal))

    def test_native_builds_cannot_bypass_version_check(self):
        for makefile in ("plane.mk", "jung.mk", "face_gb.mk", "newton_fan.mk", "groebner.mk"):
            with self.subTest(makefile=makefile):
                self.assert_old_flint_rejected(self.make(native_makefile=makefile))
        self.assert_old_flint_rejected(
            self.make("build/kernel/affine.o", native_makefile="groebner.mk"))

    def test_missing_flint_reports_dependency_error(self):
        result = self.make(version="missing")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("FLINT", result.stdout)
        self.assertIn("pkg-config", result.stdout)
        self.assertIn("docs/installation.md", result.stdout)
        self.assertFalse(self.compiler_called.exists(), result.stdout)

    def test_missing_pkg_config_reports_dependency_error(self):
        result = self.make(pkg_config=self.root / "missing-pkg-config")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("pkg-config", result.stdout)
        self.assertFalse(self.compiler_called.exists(), result.stdout)

    def test_supported_flint_versions_reach_compiler_dry_run(self):
        for version in ("3.6.0", "3.7.0", "4.0.0"):
            with self.subTest(version=version):
                result = self.make(version=version, dry_run=True)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn(str(self.compiler), result.stdout)
                self.assertIn("-I/atlas-test-flint/include", result.stdout)
                self.assertIn("-L/atlas-test-flint/lib", result.stdout)
                self.assertFalse(self.compiler_called.exists(), result.stdout)

    def test_dependency_check_can_run_without_compilation(self):
        result = self.make("check-deps", version="3.6.0")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertFalse(self.compiler_called.exists(), result.stdout)
        self.assertFalse((self.native / "build").exists())

    def test_checkout_settings_select_flint_for_preflight_and_native_builds(self):
        (self.native / "config.local.mk").write_text(
            f"PKG_CONFIG := env ATLAS_TEST_FLINT=3.6.0 {self.pkg_config}\n"
            "LDFLAGS += -Wl,-rpath,/atlas-test-flint/lib\n")
        result = self.make("check-deps")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("FLINT 3.6.0", result.stdout)
        for makefile in (None, "plane.mk"):
            with self.subTest(makefile=makefile):
                result = self.make(native_makefile=makefile, dry_run=True)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn("-Wl,-rpath,/atlas-test-flint/lib", result.stdout)
        self.assert_old_flint_rejected(self.make(pkg_config=self.pkg_config))

    def assert_missing_boost_rejected(self, result):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("Boost", result.stdout)
        self.assertIn("boost/multiprecision/cpp_int.hpp", result.stdout)
        self.assertIn("docs/installation.md", result.stdout)
        self.assertFalse(self.compiler_called.exists(), result.stdout)

    def test_missing_boost_stops_every_groebner_build_before_compiling(self):
        self.assert_missing_boost_rejected(self.make(version="3.6.0", boost="missing"))
        self.assertFalse((self.native / "build").exists())
        for goal in ("all", "groebner", "gpu", "test", "bench", "check-docs", "check-deps"):
            with self.subTest(goal=goal):
                self.assert_missing_boost_rejected(self.make(goal, version="3.6.0", boost="missing"))
        self.assert_missing_boost_rejected(
            self.make(native_makefile="groebner.mk", version="3.6.0", boost="missing"))

    def test_builds_without_the_groebner_library_do_not_need_boost(self):
        for goal in ("plane", "jung", "newton"):
            with self.subTest(goal=goal):
                result = self.make(goal, version="3.6.0", boost="missing", dry_run=True)
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertNotIn("Boost", result.stdout)

    def test_dependency_check_reports_boost(self):
        result = self.make("check-deps", version="3.6.0")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("finds the Boost headers", result.stdout)

    def test_checkout_settings_can_point_the_build_at_boost(self):
        self.assert_missing_boost_rejected(self.make("check-deps", version="3.6.0", boost="local"))
        (self.native / "config.local.mk").write_text("CPPFLAGS += -I/atlas-test-boost/include\n")
        result = self.make("check-deps", version="3.6.0", boost="local")
        self.assertEqual(result.returncode, 0, result.stdout)
        result = self.make(native_makefile="groebner.mk", version="3.6.0", boost="local", dry_run=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("-I/atlas-test-boost/include", result.stdout)

    def test_chart_expression_test_links_selected_flint(self):
        result = self.make("build/test_chart_expr", native_makefile="groebner.mk",
                           version="3.6.0", dry_run=True)
        self.assertEqual(result.returncode, 0, result.stdout)
        command = next(line for line in result.stdout.splitlines()
                       if str(self.compiler) in line and "test_chart_expr.cpp" in line)
        self.assertIn("-L/atlas-test-flint/lib", command)

    def test_clean_and_non_flint_targets_work_without_pkg_config(self):
        for goal in ("clean", "docs", "check-native-boundary", "ordinary", "chain", "toric"):
            with self.subTest(goal=goal):
                result = self.make(goal, dry_run=True,
                                   pkg_config=self.root / "missing-pkg-config")
                self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == "__main__":
    unittest.main()
