from __future__ import annotations

from distributed_search.docker_executor import DockerRunSpec, DockerSandbox


def test_docker_command_disables_network_and_limits_capabilities(tmp_path) -> None:
    spec = DockerRunSpec("print('ok')", tmp_path / "input")
    command = DockerSandbox.command(spec, tmp_path / "work", tmp_path / "output")
    assert command[:6] == ["docker", "run", "--rm", "--network", "none", "--read-only"]
    assert "--cap-drop" in command and command[command.index("--cap-drop") + 1] == "ALL"
    assert "no-new-privileges" in command
    assert "--pids-limit" in command
    assert "/input,readonly" in " ".join(command)
    assert "/output" in " ".join(command)
