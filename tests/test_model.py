import torch

from final_warning.model import AvailabilityAwareWarningModel


def _inputs(batch: int = 2):
    return dict(
        lidar_pillars=torch.randn(batch, 6, 32, 32),
        geometry=torch.randn(batch, 10),
        camera_embedding=torch.randn(batch, 768),
        camera_health=torch.rand(batch, 8),
        lidar_health=torch.rand(batch, 8),
        camera_present=torch.ones(batch),
        lidar_present=torch.ones(batch),
    )


def test_forward_shapes_and_lidar_gradient() -> None:
    model = AvailabilityAwareWarningModel(dropout=0.0)
    output = model(**_inputs())
    assert output.class_logits.shape == (2, 3)
    assert output.semantic_embedding.shape == (2, 768)
    assert output.sensor_attention.shape == (2, 2)
    assert output.camera_canonical.shape == (2, 256)
    assert output.lidar_canonical.shape == (2, 256)
    output.lidar_only_class_logits.square().mean().backward()
    assert any(parameter.grad is not None for parameter in model.lidar_encoder.parameters())


def test_camera_dropout_keeps_finite_lidar_output() -> None:
    model = AvailabilityAwareWarningModel(dropout=0.0).eval()
    inputs = _inputs(1)
    inputs["camera_present"] = torch.zeros(1)
    with torch.no_grad():
        output = model(**inputs)
    assert torch.isfinite(output.class_logits).all()
    assert output.camera_availability.item() == 0.0


def test_camera_semantics_cannot_change_geometry_auxiliary_output() -> None:
    model = AvailabilityAwareWarningModel(dropout=0.0).eval()
    inputs = _inputs(2)
    with torch.no_grad():
        first = model(**inputs).geometry_aux
        inputs["camera_embedding"] = torch.randn_like(inputs["camera_embedding"]) * 100.0
        second = model(**inputs).geometry_aux
    assert torch.equal(first, second)


def test_camera_only_alarm_has_no_hidden_lidar_geometry_input() -> None:
    model = AvailabilityAwareWarningModel(dropout=0.0).eval()
    inputs = _inputs(2)
    inputs["lidar_present"] = torch.zeros(2)
    with torch.no_grad():
        first = model(**inputs).alarm_logit
        inputs["geometry"] = torch.randn_like(inputs["geometry"]) * 100.0
        second = model(**inputs).alarm_logit
    assert torch.equal(first, second)
