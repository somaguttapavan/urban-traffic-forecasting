"""Phase 3 model tests: shapes, CPU inference, sensor selection, checkpoints."""

from __future__ import annotations

import torch

from models.lstm_model import LSTMTrafficForecaster, build_model_from_config


def _model() -> LSTMTrafficForecaster:
    return LSTMTrafficForecaster(
        n_sensors=5, n_features=7, history_steps=12, embedding_dim=8, hidden_dim=16, num_layers=2
    )


def test_forward_output_dimensions():
    model = _model()
    x = torch.randn(4, 12, 5, 7)
    output = model(x)
    assert tuple(output.shape) == (4, 5, 2)
    assert torch.isfinite(output).all()


def test_sensor_subsampling_matches_full_output():
    model = _model().eval()
    x = torch.randn(3, 12, 5, 7)
    indices = torch.tensor([0, 2, 4])
    with torch.no_grad():
        full = model(x)
        subset = model(x, sensor_indices=indices)
    assert tuple(subset.shape) == (3, 3, 2)
    assert torch.allclose(subset, full[:, indices, :], atol=1e-6)


def test_eval_inference_is_reproducible_on_cpu():
    model = _model().eval()
    x = torch.randn(2, 12, 5, 7)
    with torch.no_grad():
        first = model(x)
        second = model(x)
    assert torch.equal(first, second)


def test_gradients_reach_all_model_blocks():
    model = _model()
    x = torch.randn(2, 12, 5, 7)
    target = torch.randn(2, 5, 2)
    loss = ((model(x) - target) ** 2).mean()
    loss.backward()
    for name in ("input_projection", "lstm", "output_head", "sensor_bias"):
        block = getattr(model, name)
        assert any(parameter.grad is not None for parameter in block.parameters())


def test_invalid_input_shape_raises():
    model = _model()
    try:
        model(torch.randn(2, 10, 5, 7))
    except ValueError:
        return
    raise AssertionError("Expected ValueError for a 10-step input")


def test_checkpoint_round_trip(tmp_path):
    original = _model()
    config = original.config
    path = tmp_path / "model.pth"
    torch.save({"model_state_dict": original.state_dict(), "config": config}, path)

    restored = build_model_from_config(config)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    restored.load_state_dict(payload["model_state_dict"])
    restored.eval()
    original.eval()
    x = torch.randn(2, 12, 5, 7)
    with torch.no_grad():
        assert torch.allclose(original(x), restored(x), atol=1e-6)


def test_model_parameter_count_is_reasonable():
    model = _model()
    count = sum(parameter.numel() for parameter in model.parameters())
    assert 1_000 < count < 100_000


def test_gpu_inference_if_available():
    if not torch.cuda.is_available():
        return  # CPU-only runtime: nothing to execute
    model = _model().cuda().eval()
    with torch.no_grad():
        output = model(torch.randn(2, 12, 5, 7, device="cuda"))
    assert output.device.type == "cuda"
