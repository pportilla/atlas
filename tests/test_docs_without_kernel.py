"""The documentation builds without a compiled kernel, as on the website's publishing runner."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

# Hide the kernel before anything imports the engine, then run the
# documentation site tests in that interpreter.
SCRIPT = """
import sys
from pathlib import Path
import engine.native_library as native
native._LIBRARY = Path("/nonexistent/atlas-kernel-hidden.so")
native._kernel.cache_clear()
import unittest
result = unittest.main(module="tests.test_docs_site", argv=["docs"], exit=False, verbosity=0).result
sys.exit(0 if result.wasSuccessful() else 1)
"""


class DocsWithoutKernel(unittest.TestCase):
    def test_the_documentation_site_builds_without_the_native_kernel(self):
        try:
            import markdown_it  # noqa: F401
        except ImportError:
            self.skipTest("Requires markdown-it-py")
        run = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, capture_output=True, text=True, timeout=600)
        self.assertEqual(run.returncode, 0, run.stderr[-4000:])

    def test_the_session_imports_without_the_native_kernel(self):
        script = SCRIPT.split("import unittest")[0] + "import engine.session\nassert native._kernel() is None\n"
        run = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr[-4000:])


if __name__ == "__main__":
    unittest.main()
