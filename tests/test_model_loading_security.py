"""Regression checks for model loading defaults and subprocess arguments."""
from types import SimpleNamespace

from soda.common.utils import get_args_parser
from soda.moe import nvbit_profiler


def test_remote_model_code_requires_opt_in():
    parser = get_args_parser()
    assert parser.parse_args([]).trust_remote_code is False
    assert parser.parse_args(["--trust-remote-code"]).trust_remote_code is True


def test_nvbit_passes_model_name_as_data(tmp_path, monkeypatch):
    nvbit_library = tmp_path / "nvbit.so"
    nvbit_library.touch()
    output_log = tmp_path / "profile.jsonl"
    model_name = str(tmp_path / "benchmark's model")

    def fake_run(cmd, **kwargs):
        assert cmd[1:3] == ["-c", nvbit_profiler._INFERENCE_SCRIPT]
        assert model_name not in cmd[2]
        assert cmd[3:] == [model_name, "2", "128", "1", "bfloat16", "0"]
        assert kwargs["env"]["SODA_NVBIT_LOG"] == str(output_log)
        compile(cmd[2], "<nvbit inference>", "exec")
        output_log.write_text("{}\n")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(nvbit_profiler.subprocess, "run", fake_run)
    success, path, _ = nvbit_profiler.nvbit_profile_inference(
        model_name, {"batch_size": 2}, {}, nvbit_library, output_log,
    )
    assert success and path == output_log
