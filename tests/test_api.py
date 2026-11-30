import json
import shutil
import subprocess
import time
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient
import cv2
import numpy as np

from outframe import api

ENDPOINT = "/api/v1/reconstructions"


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("FFmpeg and FFprobe are required")
    path = tmp_path_factory.mktemp("api-video") / "stationary.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=96x64:r=12:d=1",
            "-c:v", "mpeg4", str(path),
        ],
        check=True,
        timeout=15,
    )
    return path.read_bytes()


def submit(client, video, fields=None, filename="stationary.mp4"):
    return client.post(ENDPOINT, data=fields, files={"video": (filename, video, "video/mp4")})


def terminal_job(client, job_url):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get(f"{job_url}/status")
        assert response.status_code == 200
        job = response.json()
        if job["state"] in {"completed", "failed", "cancelled"}:
            return job
        time.sleep(.025)
    pytest.fail(f"Job did not reach a terminal state: {job}")


def test_validate_upload_and_settings(tmp_path, video, monkeypatch):
    with TestClient(api.create_app(tmp_path)) as client:
        assert submit(client, video, filename="capture.txt").status_code == 422
        assert submit(client, video, {"keyframes": "2.25"}).status_code == 422
        assert submit(client, video, {"profile": "huge"}).status_code == 422
        assert submit(client, b"broken").status_code == 422
        monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", len(video) - 1)
        assert submit(client, video).status_code == 413
        assert client.get(ENDPOINT).json() == []


def test_high_detail_profile_uses_the_supported_full_quality_settings():
    settings = api.Settings.for_profile("high-detail")
    assert settings.keyframes == 20
    assert settings.resolution == 560
    assert settings.gaussian_budget == 120_000
    assert settings.optimization_steps == 120
    assert settings.device == "cuda"


def test_photo_set_upload_persists_original_images_and_publishes_photo_metadata(tmp_path, monkeypatch):
    images = []
    for index in range(2):
        rgb = np.random.default_rng(index).integers(0, 256, (96, 128, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        assert ok
        images.append((f"room-{index}.jpg", encoded.tobytes()))

    def reconstruct(source, output, settings, *, progress, check_cancel):
        assert source.name == "Photo set (2 images)"
        assert len(source.paths) == 2
        assert [path.read_bytes() for path in source.paths] == [item[1] for item in images]
        progress("export")
        (output / "scene.json").write_text(json.dumps({
            "version": 1, "quality": "photo-set-test", "media_type": "photos",
            "photo_set": {"image_count": 2}, "artifacts": {}, "metrics": {},
        }))

    monkeypatch.setattr(api, "reconstruct", reconstruct)
    files = [("photos", (name, data, "image/jpeg")) for name, data in images]
    with TestClient(api.create_app(tmp_path)) as client:
        assert client.post(ENDPOINT, data={"profile": "low-vram"}, files=files[:1]).status_code == 422
        response = client.post(ENDPOINT, data={"profile": "low-vram"}, files=files)
        assert response.status_code == 202, response.text
        job = response.json()
        assert job["filename"] == "Photo set (2 images)"
        job_url = f'{ENDPOINT}/{job["id"]}'
        assert terminal_job(client, job_url)["state"] == "completed"
        scene = client.get(f"{job_url}/scene").json()
        assert scene["media_type"] == "photos"
        assert scene["photo_set"]["image_count"] == 2


def test_job_publication_and_restart_preserve_outputs(tmp_path, video, monkeypatch):
    def reconstruct(source, output, settings, *, progress, check_cancel):
        assert source.read_bytes() == video
        progress("export")
        check_cancel()
        manifest = {"version": 1, "quality": "verified-for-test", "artifacts": {"points.ply": "application/octet-stream"},
                    "metrics": {"points": 3}}
        (output / "scene.json").write_text(json.dumps(manifest))
        (output / "points.ply").write_bytes(b"ply\n")
        (output / "hidden.txt").write_text("unpublished")
        return manifest

    monkeypatch.setattr(api, "reconstruct", reconstruct)
    with TestClient(api.create_app(tmp_path)) as client:
        response = submit(client, video, {"profile": "low-vram"}, filename="../stationary.mp4")
        assert response.status_code == 202, response.text
        job = response.json()
        assert job["filename"] == "stationary.mp4"
        job_url = f'{ENDPOINT}/{job["id"]}'
        assert terminal_job(client, job_url)["state"] == "completed"

    with TestClient(api.create_app(tmp_path)) as client:
        assert client.get(ENDPOINT).json()[0]["id"] == job["id"]
        assert client.get(job_url).json()["quality"] == "verified-for-test"
        assert client.get(f"{job_url}/scene").json()["quality"] == "verified-for-test"
        assert client.get(f"{job_url}/metrics").json() == {"points": 3}
        assert client.get(f"{job_url}/artifacts").json() == {"points.ply": "application/octet-stream"}
        artifact = client.get(f"{job_url}/artifacts/points.ply")
        assert artifact.content == b"ply\n"
        assert artifact.headers["content-type"] == "application/octet-stream"
        assert client.get(f"{job_url}/artifacts/hidden.txt").status_code == 404
        assert client.get(f"{job_url}/artifacts/%2E%2E%2Fsource.mp4").status_code == 404


def test_cancellation_of_queued_and_running_jobs(tmp_path, video, monkeypatch):
    entered = Event()
    release = Event()

    def reconstruct(source, output, settings, *, progress, check_cancel):
        progress("geometry")
        entered.set()
        assert release.wait(timeout=5)
        check_cancel()
        pytest.fail("cancelled work reached completion")

    monkeypatch.setattr(api, "reconstruct", reconstruct)
    with TestClient(api.create_app(tmp_path)) as client:
        first = submit(client, video).json()
        assert entered.wait(timeout=5)
        second = submit(client, video).json()
        try:
            assert client.get(f'{ENDPOINT}/{first["id"]}').json()["stage"] == "geometry"
            assert second["state"] == "queued"
            assert client.delete(f'{ENDPOINT}/{second["id"]}').json()["state"] == "cancelled"
            result = client.delete(f'{ENDPOINT}/{first["id"]}').json()
            assert result["state"] == "running"
            assert result["cancel_requested"] is True
        finally:
            release.set()
        assert terminal_job(client, f'{ENDPOINT}/{first["id"]}')["state"] == "cancelled"


def test_real_stationary_video_is_reported_underconstrained(tmp_path, video):
    with TestClient(api.create_app(tmp_path)) as client:
        response = submit(client, video, {"profile": "low-vram"})
        assert response.status_code == 202
        job_url = f'{ENDPOINT}/{response.json()["id"]}'
        job = terminal_job(client, job_url)
        assert job["state"] == "completed", job
        response = client.get(f"{job_url}/scene")
        assert response.status_code == 200
        assert response.json()["quality"] == job["quality"]
        assert "insufficient" in json.dumps(job["quality"])
        assert not any(name.endswith(".ply") for name in client.get(f"{job_url}/artifacts").json())


def test_serves_production_frontend_and_preserves_api(tmp_path):
    frontend = tmp_path / "frontend"
    frontend.mkdir()
    (frontend / "index.html").write_text("<title>Outframe</title>")
    assets = frontend / "assets"
    assets.mkdir()
    (assets / "app.js").write_text("// bundled app")
    with TestClient(api.create_app(tmp_path / "jobs", Path(frontend))) as client:
        assert client.get("/").text == "<title>Outframe</title>"
        assert client.get("/assets/app.js").text == "// bundled app"
        assert client.get(ENDPOINT).json() == []


def test_worker_recovers_published_scene_after_interruption(tmp_path, monkeypatch):
    from dataclasses import asdict

    store = api.JobStore(tmp_path)
    store.initialize()
    job_id = "interrupted"
    output = store.jobs / job_id / "scene"
    output.mkdir(parents=True)
    settings = api.Settings.for_profile("low-vram")
    store.enqueue(job_id, "phone.mp4", "source.mp4", settings)
    assert store.claim()["id"] == job_id
    manifest = {"version": 1, "quality": "reconstructed", "artifacts": {}, "settings": asdict(settings)}
    (output / "scene.json").write_text(json.dumps(manifest))

    def unexpected(*_args, **_kwargs):
        pytest.fail("A published scene should be recovered without re-running reconstruction")

    monkeypatch.setattr(api, "reconstruct", unexpected)
    with TestClient(api.create_app(tmp_path)) as client:
        job_url = f"{ENDPOINT}/{job_id}"
        assert terminal_job(client, job_url)["state"] == "completed"
        assert client.get(f"{job_url}/scene").json() == manifest
