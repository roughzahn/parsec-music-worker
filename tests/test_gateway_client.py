import base64

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from worker.gateway_client import GatewayClient


def test_gateway_client_auth_and_routes():
    client = GatewayClient("http://gateway/", "secret")
    assert client._url("/internal/v1/analysis/workers/cpu-1/jobs/claim") == (
        "http://gateway/internal/v1/analysis/workers/cpu-1/jobs/claim"
    )
    assert client.session.headers["Authorization"] == "Bearer secret"
    assert client.session.headers["User-Agent"].startswith("parsec-music-worker/")


def test_worker_status_route_url_encodes_worker_id():
    client = GatewayClient("http://gateway", "secret")
    captured = {}
    client._json = lambda method, path, **kwargs: captured.update(
        method=method, path=path, kwargs=kwargs
    )
    client.update_worker_status("gpu worker/1", "starting")
    assert captured["method"] == "POST"
    assert captured["path"] == "/internal/v1/analysis/workers/gpu%20worker%2F1/status"
    assert captured["kwargs"]["json"] == {"status": "STARTING", "pauseStartedAt": None, "cooldownUntil": None}


def test_worker_status_forwards_actual_cooldown_timestamps():
    client = GatewayClient("http://gateway", "secret")
    captured = {}
    client._json = lambda method, path, **kwargs: captured.update(method=method, path=path, kwargs=kwargs)
    client.update_worker_status(
        "cpu-1", "paused", pause_started_at="2026-11-17T18:00:00+00:00",
        cooldown_until="2026-11-17T18:05:00+00:00")
    assert captured["kwargs"]["json"] == {
        "status": "PAUSED",
        "pauseStartedAt": "2026-11-17T18:00:00+00:00",
        "cooldownUntil": "2026-11-17T18:05:00+00:00",
    }


def test_gpu_pairing_sets_only_ephemeral_authorization_after_manual_approval(monkeypatch, tmp_path):
    client = GatewayClient("https://gateway", None, identity_path=str(tmp_path / "identity.pem"))
    calls = []

    def fake_json(method, path, **kwargs):
        calls.append((method, path, kwargs))
        if path.endswith("/register"):
            return {"status": "PENDING", "registrationId": "registration-1", "bootstrapSecret": "bootstrap-only"}
        return {"status": "APPROVED", "sessionToken": "ephemeral-session", "expiresInSeconds": 30}

    monkeypatch.setattr(client, "_json", fake_json)
    assert client.register("gpu-host-1", "gpu", "clap-v1", 1)
    assert client.session.headers["Authorization"] == "Bearer ephemeral-session"
    assert client.session.headers["X-Parsec-Worker-Id"] == "gpu-host-1"
    assert calls[0][2]["json"]["workerId"] == "gpu-host-1"
    assert calls[0][2]["json"]["publicKey"]
    assert calls[1][2]["json"]["bootstrapSecret"] == "bootstrap-only"
    assert (tmp_path / "identity.pem").exists()


def test_gpu_worker_uses_persistent_ed25519_identity_for_automatic_pairing(monkeypatch, tmp_path):
    identity_path = tmp_path / "worker.pem"
    client = GatewayClient("https://gateway", None, identity_path=str(identity_path))
    calls = []

    def fake_json(method, path, **kwargs):
        calls.append((method, path, kwargs))
        if path.endswith("/register"):
            return {
                "status": "CHALLENGE",
                "registrationId": "challenge-1",
                "challenge": "nonce-value",
                "expiresInSeconds": 60,
            }
        return {"status": "APPROVED", "sessionToken": "new-session", "expiresInSeconds": 30}

    monkeypatch.setattr(client, "_json", fake_json)
    assert client.register("gpu-host-1", "gpu", "clap-v1", 1)
    assert client.session.headers["Authorization"] == "Bearer new-session"
    assert calls[1][1].endswith("/authenticate")
    request = calls[1][2]["json"]
    public_key = Ed25519PublicKey.from_public_bytes(
        client._load_or_create_identity().public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw))
    message = b"parsec-gpu-worker-v1\ngpu-host-1\nchallenge-1\nnonce-value"
    public_key.verify(base64.b64decode(request["signature"]), message)

    second_client = GatewayClient("https://gateway", None, identity_path=str(identity_path))
    assert second_client._load_or_create_identity().public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    ) == client._load_or_create_identity().public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def test_gpu_worker_retries_registration_while_previous_session_expires(monkeypatch, tmp_path):
    client = GatewayClient("https://gateway", None, identity_path=str(tmp_path / "worker.pem"))
    register_attempts = 0

    def fake_json(method, path, **kwargs):
        nonlocal register_attempts
        if path.endswith("/register"):
            register_attempts += 1
            if register_attempts == 1:
                from worker.gateway_client import GatewayError
                raise GatewayError(409, "Previous session is still active")
            return {"status": "CHALLENGE", "registrationId": "challenge-2", "challenge": "nonce"}
        return {"status": "APPROVED", "sessionToken": "fresh-session", "expiresInSeconds": 30}

    monkeypatch.setattr(client, "_json", fake_json)
    monkeypatch.setattr("worker.gateway_client.time.sleep", lambda seconds: None)

    assert client.register("gpu-host-1", "gpu", "clap-v1", 1)
    assert register_attempts == 2
    assert client.session.headers["Authorization"] == "Bearer fresh-session"


def test_gpu_identity_file_is_not_silently_replaced_when_corrupt(tmp_path):
    identity_path = tmp_path / "worker.pem"
    identity_path.write_text("not a private key", encoding="utf-8")
    client = GatewayClient("https://gateway", None, identity_path=str(identity_path))
    import pytest
    with pytest.raises(RuntimeError, match="identity file is invalid"):
        client._load_or_create_identity()
    assert identity_path.read_text(encoding="utf-8") == "not a private key"


def test_gpu_audio_download_includes_worker_identity_header(monkeypatch, tmp_path):
    client = GatewayClient("https://gateway", None)
    client.worker_id = "gpu-host-1"
    captured = {}

    class Response:
        status_code = 200
        def iter_content(self, chunk_size):
            yield b"abc"
        def close(self):
            pass

    def post(session, *args, **kwargs):
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr("requests.Session.post", post)
    destination = tmp_path / "audio.bin"
    client.download_audio("track.wav", 3, str(destination))
    assert captured["headers"]["X-Parsec-Worker-Id"] == "gpu-host-1"
    assert destination.read_bytes() == b"abc"


def test_audio_download_resumes_after_partial_stream_without_duplicate_bytes(monkeypatch, tmp_path):
    import requests

    client = GatewayClient("https://gateway", "secret")
    calls = []
    closed = []

    class Response:
        status_code = 200
        text = ""

        def __init__(self, chunks):
            self.chunks = chunks

        def iter_content(self, chunk_size):
            assert chunk_size == 1024 * 1024
            yield from self.chunks

        def close(self):
            closed.append(True)

    def interrupted_body():
        yield b"abc"
        raise requests.exceptions.ChunkedEncodingError("connection closed mid-stream")

    responses = [
        Response(interrupted_body()),
        Response([b"def"]),
    ]

    def post(session, url, **kwargs):
        calls.append(kwargs["json"].copy())
        return responses.pop(0)

    monkeypatch.setattr("requests.Session.post", post)
    monkeypatch.setattr("worker.gateway_client.time.sleep", lambda _: None)
    destination = tmp_path / "resumed-audio.bin"

    client.download_audio("album/track.flac", 6, str(destination))

    assert destination.read_bytes() == b"abcdef"
    assert calls == [
        {"path": "album/track.flac", "start": 0, "length": 6, "expectedSize": 6, "lastModifiedUtc": None, "contentHash": None},
        {"path": "album/track.flac", "start": 3, "length": 3, "expectedSize": 6, "lastModifiedUtc": None, "contentHash": None},
    ]
    assert len(closed) == 2


def test_audio_download_resumes_after_clean_but_short_response(monkeypatch, tmp_path):
    client = GatewayClient("https://gateway", "secret")
    calls = []

    class Response:
        status_code = 200
        text = ""

        def __init__(self, body):
            self.body = body

        def iter_content(self, chunk_size):
            yield self.body

        def close(self):
            pass

    responses = [Response(b"ab"), Response(b"cdef")]

    def post(session, url, **kwargs):
        calls.append(kwargs["json"].copy())
        return responses.pop(0)

    monkeypatch.setattr("requests.Session.post", post)
    monkeypatch.setattr("worker.gateway_client.time.sleep", lambda _: None)
    destination = tmp_path / "short-response.bin"

    client.download_audio("track.mp3", 6, str(destination))

    assert destination.read_bytes() == b"abcdef"
    assert calls[0] == {"path": "track.mp3", "start": 0, "length": 6, "expectedSize": 6, "lastModifiedUtc": None, "contentHash": None}
    assert calls[1] == {"path": "track.mp3", "start": 2, "length": 4, "expectedSize": 6, "lastModifiedUtc": None, "contentHash": None}
