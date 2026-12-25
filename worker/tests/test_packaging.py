"""Packaging and distribution validation tests (Milestone 7)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_manifest_and_build_yaml_share_guid_and_target_abi() -> None:
    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    build_cfg = yaml.safe_load((REPO_ROOT / "build.yaml").read_text(encoding="utf-8"))

    assert isinstance(manifest, list) and len(manifest) == 1
    entry = manifest[0]
    assert entry["guid"] == build_cfg["guid"] == "e9d4f2a8-6b3c-4f91-9e5a-2c8d1f7b4a03"
    assert build_cfg["targetAbi"] == "12.4.0.0"
    assert build_cfg["framework"] == "net10.0"
    assert entry["versions"][0]["targetAbi"] == "12.4.0.0"


def test_docker_compose_and_dockerfiles_use_port_7865_within_1000_to_7999() -> None:
    compose = yaml.safe_load(
        (REPO_ROOT / "deploy" / "docker-compose.example.yml").read_text(encoding="utf-8")
    )
    assert compose["services"]["jellyfin"]["image"] == "jellyfin/jellyfin:12.4"
    worker_svc = compose["services"]["aiupscale-worker"]
    env_joined = "\n".join(worker_svc["environment"])
    assert "7865" in env_joined
    assert "AIUPSCALE_API_KEY=?" not in env_joined
    assert "${AIUPSCALE_API_KEY:?" in env_joined
    assert "change-me-to-a-long-random-secret" not in env_joined
    assert "AIUPSCALE_ALLOWED_MEDIA_ROOTS=/media" in env_joined
    assert any(str(p).startswith("127.0.0.1:") and "7865" in str(p) for p in worker_svc["ports"])

    modern_df = (REPO_ROOT / "worker" / "docker" / "Dockerfile.modern").read_text(encoding="utf-8")
    legacy_df = (REPO_ROOT / "worker" / "docker" / "Dockerfile.legacy").read_text(encoding="utf-8")

    for df in (modern_df, legacy_df):
        assert "AIUPSCALE_PORT=7865" in df
        assert "AIUPSCALE_ALLOWED_MEDIA_ROOTS=/media" in df
        assert "USER aiupscale" in df
        assert "EXPOSE 7865" in df
        assert "HEALTHCHECK" in df

    assert "python3.12" in modern_df
    assert "python3.11" in legacy_df


def test_requirements_pin_tensorrt_per_tier() -> None:
    modern_req = (REPO_ROOT / "worker" / "requirements" / "modern.txt").read_text(encoding="utf-8")
    legacy_req = (REPO_ROOT / "worker" / "requirements" / "legacy.txt").read_text(encoding="utf-8")

    assert "tensorrt>=10." in modern_req
    assert "cu128" in modern_req
    assert "tensorrt==8.6.1.post1" in legacy_req
    assert "cu126" in legacy_req


def test_release_workflow_uses_checkout_v6_and_safe_env_inputs() -> None:
    for wf in (REPO_ROOT / ".github" / "workflows").glob("*.yml"):
        text = wf.read_text(encoding="utf-8")
        assert "actions/checkout@v6" in text
        assert "actions/checkout@v4" not in text

    release_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    )
    for job_name, job in release_wf["jobs"].items():
        for step in job["steps"]:
            run_block = step.get("run", "")
            if not run_block:
                continue
            assert "${{" not in run_block, (
                f"Direct expression interpolation found in release.yml "
                f"job '{job_name}' step '{step.get('name')}'"
            )

    plugin_steps = release_wf["jobs"]["plugin-package"]["steps"]
    combined_plugin_run = "\n".join(s.get("run", "") for s in plugin_steps)
    assert "dotnet publish" in combined_plugin_run
    assert "gh release create" in combined_plugin_run
    assert "manifest" in combined_plugin_run

    docker_steps = release_wf["jobs"]["worker-docker-images"]["steps"]
    combined_docker_run = "\n".join(s.get("run", "") for s in docker_steps)
    assert "${IMAGE}:${VERSION}-modern" in combined_docker_run
    assert "${IMAGE}:${VERSION}-legacy" in combined_docker_run
    assert "${IMAGE}:latest" in combined_docker_run
