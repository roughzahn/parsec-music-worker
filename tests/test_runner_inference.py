from types import SimpleNamespace

from worker.runner import Worker


class FakeClient:
    def __init__(self):
        self.completed = []

    def download_audio(self, path, size, destination, last_modified_utc=None, content_hash=None):
        with open(destination, "wb") as audio_file:
            audio_file.write(path.encode())

    def complete_job(self, worker_id, job_id, lease_token, result):
        self.completed.append((job_id, result))

    def fail_job(self, *args, **kwargs):
        raise AssertionError("unexpected job failure")

    def heartbeat(self, *args, **kwargs):
        return {"leaseValid": True}


class FakeBatchEngine:
    def __init__(self):
        self.batch_sizes = []

    def analyze_batch(self, audio_paths):
        self.batch_sizes.append(len(audio_paths))
        return [
            {
                "modelId": "test-model",
                "embeddingVersion": 1,
                "dimensions": 512,
                "embedding": [0.0] * 512,
                "processingSeconds": 0.1,
                "runtime": "gpu",
            }
            for _ in audio_paths
        ]


def make_job(index):
    return {
        "jobId": f"job-{index}",
        "leaseToken": f"lease-{index}",
        "audio": {
            "path": f"track-{index}.flac",
            "sizeBytes": 123,
            "lastModifiedUtc": None,
            "contentHash": None,
        },
    }


def test_gpu_runner_sends_downloaded_tracks_in_configured_inference_batches():
    client = FakeClient()
    engine = FakeBatchEngine()
    settings = SimpleNamespace(
        worker_id="gpu-test",
        worker_type="gpu",
        heartbeat_seconds=30,
        inference_batch_size=2,
        download_concurrency=3,
    )
    worker = Worker(settings, client, engine)

    worker._process_batch([make_job(1), make_job(2), make_job(3)])

    assert engine.batch_sizes == [2, 1]
    assert [job_id for job_id, _ in client.completed] == [
        "job-1", "job-2", "job-3"
    ]
    assert all(result["dimensions"] == 512 for _, result in client.completed)
