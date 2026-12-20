import socket
import time
from urllib.parse import quote

import requests


class GatewayError(RuntimeError):
    def __init__(self, status_code: int, message: str, retry_after_seconds: int = 0):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = max(0, int(retry_after_seconds or 0))


class GatewayClient:
    """Pull-based client for the private analysis-worker API."""

    def __init__(self, base_url: str, token: str | None, timeout: float = 60):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.worker_id = None
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "parsec-music-worker/0.2",
        })
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _json(self, method: str, path: str, **kwargs):
        response = self.session.request(method, self._url(path), timeout=self.timeout, **kwargs)
        if response.status_code >= 400:
            retry_after = response.headers.get("Retry-After", "0")
            try:
                retry_after_seconds = int(retry_after)
            except ValueError:
                retry_after_seconds = 0
            raise GatewayError(response.status_code,
                               f"Gateway returned HTTP {response.status_code}: {response.text[:500]}",
                               retry_after_seconds)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def register(self, worker_id: str, worker_type: str, model_id: str, max_concurrent_jobs: int,
                 worker_status: str = "READY", stop_event=None, worker_version: str = "dev"):
        self.worker_id = worker_id
        if worker_type.upper() == "GPU":
            return self._register_gpu(worker_id, model_id, max_concurrent_jobs, stop_event, worker_version)
        result = self._json("POST", "/internal/v1/analysis/workers/register", json={
            "workerId": worker_id,
            "workerType": worker_type.upper(),
            "capabilities": ["audio-embedding", "clap-embedding-512"],
            "modelId": model_id,
            "maxConcurrentJobs": max_concurrent_jobs,
            "workerStatus": worker_status.upper(),
            "workerVersion": worker_version,
        })
        return True

    def _register_gpu(self, worker_id: str, model_id: str, max_concurrent_jobs: int, stop_event=None, worker_version: str = "dev"):
        registration = self._json("POST", "/internal/v1/analysis/gpu-pairing/register", json={
            "workerId": worker_id,
            "hostname": socket.gethostname(),
            "workerVersion": worker_version,
            "modelId": model_id,
            "capabilities": ["audio-embedding", "clap-embedding-512", "cuda"],
            "maxConcurrentJobs": max_concurrent_jobs,
        })
        registration_id = registration["registrationId"]
        bootstrap_secret = registration["bootstrapSecret"]
        print(f"GPU worker is awaiting approval in Parsec Admin (registration {registration_id})", flush=True)
        while stop_event is None or not stop_event.is_set():
            result = self._json("POST", "/internal/v1/analysis/gpu-pairing/poll", json={
                "registrationId": registration_id,
                "bootstrapSecret": bootstrap_secret,
            })
            if result["status"] == "APPROVED":
                self.session.headers["Authorization"] = f"Bearer {result['sessionToken']}"
                self.session.headers["X-Parsec-Worker-Id"] = worker_id
                print("GPU worker pairing approved; temporary session established", flush=True)
                return True
            if result["status"] == "REJECTED":
                raise GatewayError(403, "GPU worker pairing was rejected by an administrator")
            if stop_event is not None:
                stop_event.wait(5)
            else:
                time.sleep(5)
        return False

    def update_worker_status(self, worker_id: str, status: str, *, pause_started_at=None, cooldown_until=None):
        worker_path = quote(worker_id, safe="")
        return self._json("POST", f"/internal/v1/analysis/workers/{worker_path}/status",
                          json={"status": status.upper(), "pauseStartedAt": pause_started_at,
                                "cooldownUntil": cooldown_until})

    def session_heartbeat(self, worker_id: str):
        worker_path = quote(worker_id, safe="")
        return self._json("POST", f"/internal/v1/analysis/workers/{worker_path}/session/heartbeat")

    def unregister(self, worker_id: str):
        worker_path = quote(worker_id, safe="")
        return self._json("DELETE", f"/internal/v1/analysis/workers/{worker_path}")

    def claim_job(self, worker_id: str):
        worker_path = quote(worker_id, safe="")
        return self._json("POST", f"/internal/v1/analysis/workers/{worker_path}/jobs/claim")

    def heartbeat(self, worker_id: str, job_id: str, lease_token: str):
        worker_path = quote(worker_id, safe="")
        return self._json("POST", f"/internal/v1/analysis/workers/{worker_path}/jobs/{job_id}/heartbeat",
                          json={"leaseToken": lease_token})

    def download_audio(self, audio_path: str, expected_size: int, destination: str):
        headers = {"Accept": "application/octet-stream"}
        if self.worker_id:
            headers["X-Parsec-Worker-Id"] = self.worker_id

        # A READ command is a one-shot stream: replaying it could duplicate bytes
        # already forwarded by the gateway. Resume with a new, non-overlapping
        # byte range instead, starting exactly where the local file ends.
        max_attempts = 4
        chunk_size = 1024 * 1024
        received = 0
        last_error = None

        # requests.Session is not guaranteed to be thread-safe. Each parallel
        # download therefore gets its own session with the current worker headers.
        with requests.Session() as download_session:
            download_session.headers.update(dict(self.session.headers))
            with open(destination, "wb") as output:
                for attempt in range(1, max_attempts + 1):
                    if received == expected_size:
                        return

                    requested_start = received
                    requested_length = expected_size - received
                    response = None
                    range_received = 0
                    try:
                        response = download_session.post(
                            self._url("/internal/v1/audio/content"),
                            json={"path": audio_path, "start": requested_start, "length": requested_length},
                            headers=headers,
                            timeout=(15, max(self.timeout, 180)),
                            stream=True,
                        )
                        if response.status_code >= 400:
                            error = GatewayError(
                                response.status_code,
                                f"Audio download failed with HTTP {response.status_code}: {response.text[:500]}",
                            )
                            if response.status_code not in (502, 503, 504):
                                raise error
                            last_error = error
                        else:
                            for chunk in response.iter_content(chunk_size=chunk_size):
                                if not chunk:
                                    continue
                                if len(chunk) > requested_length - range_received:
                                    raise GatewayError(502, "Audio range response exceeded the requested length")
                                output.write(chunk)
                                range_received += len(chunk)
                                received += len(chunk)

                            if range_received == requested_length:
                                return
                            last_error = GatewayError(
                                502,
                                f"Truncated audio range at offset {requested_start}: "
                                f"received {range_received} of {requested_length} bytes",
                            )
                    except requests.RequestException as error:
                        last_error = error
                    finally:
                        if response is not None:
                            response.close()

                    if attempt < max_attempts:
                        time.sleep(min(0.25 * (2 ** (attempt - 1)), 2.0))

        raise GatewayError(
            502,
            f"Audio download could not be completed after {max_attempts} attempts: "
            f"received {received} of {expected_size} bytes; last error: {last_error}",
        )

    def complete_job(self, worker_id: str, job_id: str, lease_token: str, result: dict):
        worker_path = quote(worker_id, safe="")
        return self._json("POST", f"/internal/v1/analysis/workers/{worker_path}/jobs/{job_id}/complete",
                          json={"leaseToken": lease_token, "result": result})

    def fail_job(self, worker_id: str, job_id: str, lease_token: str, error: str, retryable: bool = True):
        worker_path = quote(worker_id, safe="")
        return self._json("POST", f"/internal/v1/analysis/workers/{worker_path}/jobs/{job_id}/fail",
                          json={"leaseToken": lease_token, "retryable": retryable, "error": error[:1000]})
