from __future__ import annotations

import importlib.util
from dataclasses import fields
from pathlib import Path

import pytest

from relight_engine.contracts import EngineSettings


SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "run_renderer_ablation.py"
SPEC = importlib.util.spec_from_file_location("run_renderer_ablation", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def make_case(tmp_path: Path) -> tuple[Path, Path]:
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "scene_manifest.json").write_text("{}", encoding="utf-8")
    (scene / "scene_buffers.npz").write_bytes(b"placeholder")
    config = tmp_path / "config.json"
    config.write_text('{"approved_for_test": true}', encoding="utf-8")
    return scene, config


def test_parse_case_accepts_complete_scene_and_config(tmp_path: Path) -> None:
    scene, config = make_case(tmp_path)

    name, parsed_scene, parsed_config = runner.parse_case(
        f"portrait={scene}={config}"
    )

    assert name == "portrait"
    assert parsed_scene == scene.resolve()
    assert parsed_config == config.resolve()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("portrait", "Expected CASE=SCENE_DIR=CONFIG_JSON"),
        ("=scene=config", "Expected CASE=SCENE_DIR=CONFIG_JSON"),
    ],
)
def test_parse_case_rejects_malformed_input(raw: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        runner.parse_case(raw)


def test_parse_case_rejects_missing_manifest(tmp_path: Path) -> None:
    scene = tmp_path / "scene"
    scene.mkdir()
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="missing scene_manifest.json"):
        runner.parse_case(f"portrait={scene}={config}")


def test_parse_case_rejects_missing_buffers(tmp_path: Path) -> None:
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "scene_manifest.json").write_text("{}", encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="missing scene_buffers.npz"):
        runner.parse_case(f"portrait={scene}={config}")


def test_parse_case_rejects_missing_config(tmp_path: Path) -> None:
    scene = tmp_path / "scene"
    scene.mkdir()
    (scene / "scene_manifest.json").write_text("{}", encoding="utf-8")
    (scene / "scene_buffers.npz").write_bytes(b"placeholder")

    with pytest.raises(ValueError, match="config does not exist"):
        runner.parse_case(f"portrait={scene}={tmp_path / 'missing.json'}")


def test_ablation_matrix_keeps_renderer_and_settings_explicit() -> None:
    assert set(runner.ABLATIONS) == {
        "ratio_baseline",
        "ratio_wavelet",
        "intrinsic_baseline",
        "intrinsic_wavelet",
        "forward_baseline",
        "forward_full",
    }
    for spec in runner.ABLATIONS.values():
        assert spec["renderer_mode"] in {"ratio", "intrinsic", "forward"}
        assert isinstance(spec["settings"], dict)
        valid_fields = {field.name for field in fields(EngineSettings)}
        assert set(spec["settings"]).issubset(valid_fields)
