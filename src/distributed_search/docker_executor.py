"""Narrow Docker sandbox for future model-generated computational experiments."""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


class SandboxError(RuntimeError):
    """Raised when a sandboxed computation cannot be started or exceeds its budget."""


@dataclass(frozen=True, slots=True)
class DockerRunSpec:
    program: str
    input_directory: Path
    # A digest pin makes the interpreter image part of the replayable receipt.
    image: str = "python@sha256:ffb752e139c0a19692a43af8d8523b274222dd68eebad5d583b45c2201c6e30a"
    wall_time_seconds: int = 60
    memory_mebibytes: int = 256
    cpu_cores: float = 1.0


@dataclass(frozen=True, slots=True)
class DockerRunResult:
    exit_code: int
    stdout: str
    stderr: str
    output_directory: Path


class DockerSandbox:
    """Execute one Python program with no network and only declared mounted directories."""

    def run(self, spec: DockerRunSpec, output_directory: Path) -> DockerRunResult:
        if not 1 <= spec.wall_time_seconds <= 300:
            raise ValueError("wall time must be between 1 and 300 seconds")
        if not 32 <= spec.memory_mebibytes <= 1024:
            raise ValueError("memory must be between 32 and 1024 MiB")
        if not 0 < spec.cpu_cores <= 1:
            raise ValueError("CPU cores must be between 0 and 1")
        if not spec.input_directory.is_dir():
            raise ValueError("input_directory must exist and be a directory")
        output_directory.mkdir(parents=True, exist_ok=True)
        os.chmod(output_directory, 0o700)
        with tempfile.TemporaryDirectory(prefix="dcss-compute-") as temporary:
            workspace = Path(temporary)
            program_path = workspace / "program.py"
            program_path.write_text(spec.program, encoding="utf-8")
            command = self.command(spec, workspace, output_directory)
            try:
                completed = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=spec.wall_time_seconds + 5,
                )
            except subprocess.TimeoutExpired as error:
                raise SandboxError("container exceeded wall-time budget") from error
        return DockerRunResult(
            completed.returncode, completed.stdout, completed.stderr, output_directory
        )

    @staticmethod
    def command(spec: DockerRunSpec, workspace: Path, output_directory: Path) -> list[str]:
        uid_gid = f"{os.getuid()}:{os.getgid()}"
        return [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            "64",
            "--memory",
            f"{spec.memory_mebibytes}m",
            "--cpus",
            str(spec.cpu_cores),
            "--user",
            uid_gid,
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=16m",
            "--mount",
            f"type=bind,src={workspace},dst=/work,readonly",
            "--mount",
            f"type=bind,src={spec.input_directory},dst=/input,readonly",
            "--mount",
            f"type=bind,src={output_directory},dst=/output",
            "--workdir",
            "/work",
            spec.image,
            "python",
            "/work/program.py",
        ]
