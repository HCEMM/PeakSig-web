import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class SetupEnvironmentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.site = root / "website checkout"
        self.site.mkdir()
        tool = root / "peaksig_tool"
        tool.mkdir()
        (tool / "Cargo.toml").touch()
        shutil.copy2(ROOT / "setup_example_site.sh", self.site)
        self.bin = root / "bin"
        self.bin.mkdir()
        self.trace = root / "trace"
        self.env = {"PATH": str(self.bin), "TRACE": str(self.trace)}
        for name in ("dirname", "mkdir", "ln"):
            (self.bin / name).symlink_to(shutil.which(name))
        self.stub("cargo", "exit 0")
        self.good_python = self.stub(
            "good-python",
            '''if [[ "$1" = -m && "$2" = venv ]]; then
    printf 'venv\n' >> "$TRACE"
    mkdir -p "$3/bin"
    ln -s "$0" "$3/bin/python"
fi
exit 0''',
        )

    def stub(self, name, body):
        path = self.bin / name
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)
        return path

    def run_setup(self):
        return subprocess.run(
            ["/bin/bash", str(self.site / "setup_example_site.sh")],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_existing_python312_environment_is_reused(self):
        env_bin = self.site / ".venv/bin"
        env_bin.mkdir(parents=True)
        (env_bin / "python").symlink_to(self.good_python)
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.trace.exists())

    def test_wrong_version_environment_is_preserved_and_explained(self):
        env_bin = self.site / ".venv/bin"
        env_bin.mkdir(parents=True)
        interpreter = env_bin / "python"
        interpreter.symlink_to(self.stub("wrong-python", "exit 1"))
        result = self.run_setup()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Move it aside", result.stderr)
        self.assertTrue(interpreter.is_symlink())

    def test_available_python312_creates_virtualenv(self):
        (self.bin / "python3.12").symlink_to(self.good_python)
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.trace.read_text(), "venv\n")

    def test_conda_creates_a_local_environment_when_python_is_too_new(self):
        self.stub("python3", "exit 1")
        self.env["GOOD_PYTHON"] = str(self.good_python)
        self.env["CONDA_EXE"] = str(self.stub(
            "conda",
            '''printf '%s\n' "$@" > "$TRACE"
while [[ "$1" != --prefix ]]; do shift; done
mkdir -p "$2/bin"
ln -s "$GOOD_PYTHON" "$2/bin/python"''',
        ))
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(self.site / ".venv"), self.trace.read_text().splitlines())
        self.assertIn("python=3.12", self.trace.read_text().splitlines())

    def test_invalid_explicit_override_does_not_fall_back_to_conda(self):
        self.env["PEAKSIG_PYTHON"] = str(self.stub("wrong-python", "exit 1"))
        self.stub("conda", 'printf "conda\n" > "$TRACE"')
        result = self.run_setup()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("PEAKSIG_PYTHON must point to a Python 3.12", result.stderr)
        self.assertFalse(self.trace.exists())

    def test_missing_python_and_conda_report_the_prerequisite(self):
        result = self.run_setup()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Python 3.12 and Conda were not found", result.stderr)


if __name__ == "__main__":
    unittest.main()
