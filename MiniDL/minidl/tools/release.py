"""Offline build and isolated wheel verification."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv


def build_distributions(project_dir, output_dir):
    project, output = Path(project_dir).resolve(), Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    code = "import sys; from setuptools import build_meta; destination=sys.argv[1]; build_meta.build_sdist(destination); build_meta.build_wheel(destination)"
    # Build in a short path to support Windows temporary directories near MAX_PATH.
    with tempfile.TemporaryDirectory(prefix=".minidl-build-", dir=Path.cwd()) as tmp:
        stage = Path(tmp)
        source = stage / "source"
        shutil.copytree(
            project,
            source,
            ignore=shutil.ignore_patterns(
                "build",
                "dist",
                "*.egg-info",
                ".git",
                "__pycache__",
                ".pytest_cache",
                ".minidl-build-*",
                ".minidl-wheel-*",
            ),
        )
        artifacts = stage / "dist"
        artifacts.mkdir()
        result = subprocess.run(
            [sys.executable, "-c", code, str(artifacts)],
            cwd=source,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError("Build failed:\n" + result.stdout + result.stderr)
        for artifact in artifacts.iterdir():
            shutil.copy2(artifact, output / artifact.name)


def verify_wheel(wheel_path, example_names, *, use_system_dependencies=False):
    wheel = Path(wheel_path).resolve()
    with tempfile.TemporaryDirectory(prefix=".minidl-wheel-", dir=Path.cwd()) as tmp:
        root = Path(tmp)
        environment = root / "env"
        venv.EnvBuilder(
            with_pip=True, system_site_packages=use_system_dependencies
        ).create(environment)
        python = environment / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        )
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        # Isolated by default. The explicit option reuses installed NumPy offline.
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                str(wheel),
            ],
            cwd=root,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        result = subprocess.run(
            [str(python), "-c", "import minidl; print(minidl.__file__)"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )
        origin = result.stdout.strip()
        installed = result.returncode == 0 and Path(origin).resolve().is_relative_to(
            environment.resolve()
        )
        report = dict(
            import_ok=installed,
            import_origin=origin,
            import_stderr=result.stderr,
            examples={},
        )
        for name in example_names:
            run = subprocess.run(
                [str(python), "-m", "minidl.examples", name],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            report["examples"][name] = dict(
                returncode=run.returncode, stdout=run.stdout, stderr=run.stderr
            )
        return report
