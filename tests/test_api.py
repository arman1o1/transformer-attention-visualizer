"""FastAPI endpoint and security regression tests using DemoEngine on CPU."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from attention_visualizer.app import create_app
from attention_visualizer.engine import DemoEngine, EngineUnavailableError


def _make_client(cors_origins: list[str] | None = None) -> TestClient:
    app = create_app(engine=DemoEngine(), cors_origins=cors_origins)
    return TestClient(app)


def test_health_endpoint_returns_metadata() -> None:
    client = _make_client()
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["mode"] == "demo"
    assert data["device"] == "cpu"
    assert data["num_layers"] == 12
    assert data["num_heads"] == 8
    assert data["head_dim"] == 16
    assert data["loaded"] is True


def test_analyze_qwen_and_custom_modes() -> None:
    client = _make_client()

    res_qwen = client.post(
        "/analyze",
        json={"text": "The quick brown fox.", "model_type": "qwen", "layer_idx": 3},
    )
    assert res_qwen.status_code == 200
    qwen_data = res_qwen.json()
    assert qwen_data["model_type"] == "qwen"
    assert qwen_data["layer_idx"] == 3
    assert qwen_data["num_heads"] == 8
    seq_len = len(qwen_data["tokens"])
    assert seq_len == 5
    assert len(qwen_data["attentions"]) == 8
    assert len(qwen_data["attentions"][0]) == seq_len
    assert math.isclose(sum(qwen_data["attentions"][0][-1]), 1.0, rel_tol=1e-5)

    # Layer index above max is clamped cleanly
    res_clamped = client.post(
        "/analyze",
        json={"text": "Hello world", "model_type": "qwen", "layer_idx": 99},
    )
    assert res_clamped.status_code == 200
    assert res_clamped.json()["layer_idx"] == 11

    # Custom MHA mode
    res_custom = client.post(
        "/analyze",
        json={"text": "The quick brown fox.", "model_type": "custom", "layer_idx": 5},
    )
    assert res_custom.status_code == 200
    custom_data = res_custom.json()
    assert custom_data["model_type"] == "custom"
    assert custom_data["layer_idx"] == 0
    assert len(custom_data["attentions"]) == 8


def test_analyze_rejects_empty_text_and_invalid_model_type() -> None:
    client = _make_client()

    res_blank = client.post("/analyze", json={"text": "   ", "model_type": "qwen"})
    assert res_blank.status_code == 400

    res_bad_model = client.post("/analyze", json={"text": "Hello", "model_type": "invalid"})
    assert res_bad_model.status_code == 422


def test_branch_endpoint_and_sampling_sensitivity() -> None:
    client = _make_client()

    res_low = client.post(
        "/branch",
        json={"text": "The river bank", "temperature": 0.2, "top_k": 50, "top_p": 0.9},
    )
    res_high = client.post(
        "/branch",
        json={"text": "The river bank", "temperature": 2.0, "top_k": 50, "top_p": 0.9},
    )
    assert res_low.status_code == 200
    assert res_high.status_code == 200

    low_cands = res_low.json()["candidates"]
    high_cands = res_high.json()["candidates"]
    assert len(low_cands) == 5
    assert len(high_cands) == 5
    assert low_cands[0]["prob"] > high_cands[0]["prob"]

    res_invalid = client.post(
        "/branch",
        json={"text": "Hello", "temperature": 0.0, "top_k": -5, "top_p": 1.5},
    )
    assert res_invalid.status_code == 422


def test_static_mount_serves_frontend_but_not_python_source() -> None:
    client = _make_client()

    res_index = client.get("/")
    assert res_index.status_code == 200
    assert "Attention Visualizer" in res_index.text

    res_js = client.get("/app.js")
    assert res_js.status_code == 200
    assert "escapeHtml" in res_js.text

    # Security regression: repo root files must never be exposed via StaticFiles
    assert client.get("/server.py").status_code == 404
    assert client.get("/pyproject.toml").status_code == 404


def test_wildcard_cors_disables_credentials() -> None:
    client = _make_client(cors_origins=[" * "])
    res = client.get("/health", headers={"Origin": "https://example.com"})
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "*"
    assert res.headers.get("access-control-allow-credentials") != "true"


def test_error_status_mapping_and_no_detail_leak() -> None:
    class _FailingEngine(DemoEngine):
        def __init__(self, exc: Exception) -> None:
            super().__init__()
            self._exc = exc

        def analyze(self, text: str, model_type: str, layer_idx: int) -> dict[str, object]:  # type: ignore[override]
            raise self._exc

    c503 = TestClient(create_app(engine=_FailingEngine(EngineUnavailableError("missing torch"))))
    r503 = c503.post("/analyze", json={"text": "Hello"})
    assert r503.status_code == 503
    assert "missing torch" in r503.json()["detail"]

    c400 = TestClient(create_app(engine=_FailingEngine(ValueError("bad input"))))
    r400 = c400.post("/analyze", json={"text": "Hello"})
    assert r400.status_code == 400
    assert r400.json()["detail"] == "bad input"

    c500 = TestClient(create_app(engine=_FailingEngine(RuntimeError("secret CUDA path /tmp/x"))))
    r500 = c500.post("/analyze", json={"text": "Hello"})
    assert r500.status_code == 500
    assert r500.json()["detail"] == "Inference error"


def test_branch_rejects_subnormal_temp_and_path_traversal() -> None:
    client = _make_client()
    assert client.post("/branch", json={"text": "Hello", "temperature": 1e-309}).status_code == 422
    assert client.get("/%2e%2e/server.py").status_code in {400, 404}
