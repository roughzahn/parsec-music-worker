from pathlib import Path

def test_local_env_example_contains_only_the_cpu_test_token():
    lines = [
        line.strip()
        for line in Path('.env.example').read_text(encoding='utf-8').splitlines()
        if line.strip() and not line.lstrip().startswith('#')
    ]
    assert lines == ['PARSEC_WORKER_TOKEN=replace-with-local-test-token']

def test_cpu_compose_requires_a_token_and_owns_non_secret_defaults():
    compose = Path('compose.cpu.yaml').read_text(encoding='utf-8')
    assert 'PARSEC_WORKER_TOKEN: ${PARSEC_WORKER_TOKEN:?Set PARSEC_WORKER_TOKEN}' in compose
    assert 'PARSEC_GATEWAY_BASE_URL: http://host.docker.internal:8766' in compose
    assert 'PARSEC_WORKER_ID: cpu-windows-dev' in compose

def test_gpu_compose_keeps_pairing_authentication_without_a_static_token():
    compose = Path('compose.gpu.yaml').read_text(encoding='utf-8')
    assert 'PARSEC_WORKER_TYPE: gpu' in compose
    assert 'PARSEC_GATEWAY_BASE_URL: https://vmd147195.contaboserver.net' in compose
    assert 'PARSEC_WORKER_ID: gpu-windows-local' in compose
    assert 'PARSEC_WORKER_TOKEN' not in compose
    assert 'C:/parsec/worker-identity:/identity' in compose

def test_production_gpu_updater_has_no_external_env_file_dependency():
    compose = Path('scripts/windows/gpu-worker/compose.yaml').read_text(encoding='utf-8')
    updater = Path('scripts/windows/gpu-worker/update-gpu-worker.ps1').read_text(encoding='utf-8')
    assert 'env_file:' not in compose
    assert 'PARSEC_WORKER_TOKEN' not in compose
    assert 'C:/parsec/worker-identity:/identity' in compose
    assert 'C:\\parsec\\worker-identity' in updater
    assert 'gpu-worker-prod.env' not in updater
    assert 'Programs\\DockerDesktop\\resources\\bin' in updater
    assert 'AddMinutes(4)' in updater
