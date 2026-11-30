import torch

from final_warning.losses import (
    compute_losses,
    multi_positive_semantic_loss,
    sensor_combination_consistency,
    sensor_combination_task_loss,
)
from final_warning.model import AvailabilityAwareWarningModel


def _forward(model: AvailabilityAwareWarningModel, camera_present: torch.Tensor, lidar_present: torch.Tensor):
    batch = len(camera_present)
    return model(
        torch.randn(batch, 6, 32, 32),
        torch.randn(batch, 10),
        torch.randn(batch, 768),
        torch.rand(batch, 8),
        torch.rand(batch, 8),
        camera_present,
        lidar_present,
    )


def test_declared_losses_and_lidar_only_semantic_gradient() -> None:
    model = AvailabilityAwareWarningModel(dropout=0.0)
    batch = 3
    lidar_only = _forward(model, torch.zeros(batch), torch.ones(batch))
    losses = compute_losses(
        lidar_only,
        labels=torch.tensor([0, 1, 2]),
        alarm_targets=torch.tensor([0, 1, 0]),
        teacher_embedding=torch.randn(batch, 768),
        availability_targets=torch.tensor([[0.0, 1.0]] * batch),
        geometry_targets=torch.randn(batch, 6),
        sample_weights=torch.ones(batch),
    )
    assert "canonical_alignment" in losses
    losses["total"].backward()
    assert any(parameter.grad is not None for parameter in model.lidar_encoder.parameters())


def test_sensor_combination_loss_is_finite() -> None:
    model = AvailabilityAwareWarningModel(dropout=0.0)
    present = torch.ones(2)
    absent = torch.zeros(2)
    full = _forward(model, present, present)
    camera = _forward(model, present, absent)
    lidar = _forward(model, absent, present)
    assert torch.isfinite(sensor_combination_consistency(full, camera, lidar))
    task = sensor_combination_task_loss(full, camera, lidar, torch.tensor([0, 2]), torch.tensor([0.0, 1.0]))
    assert torch.isfinite(task)


def test_all_missing_sample_does_not_create_nan_in_masked_losses() -> None:
    model = AvailabilityAwareWarningModel(dropout=0.0)
    output = _forward(model, torch.zeros(2), torch.zeros(2))
    losses = compute_losses(
        output,
        labels=torch.tensor([0, 1]),
        alarm_targets=torch.ones(2),
        teacher_embedding=torch.randn(2, 768),
        availability_targets=torch.zeros(2, 2),
        geometry_targets=torch.zeros(2, 6),
        sample_weights=torch.ones(2),
    )
    assert all(torch.isfinite(value) for value in losses.values())


def test_confidence_weights_reach_multi_positive_and_scl_losses() -> None:
    prediction = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [1.0, 0.0]]), dim=-1)
    teacher = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=-1)
    labels = torch.tensor([0, 1])
    first_heavy = multi_positive_semantic_loss(
        prediction, teacher, labels, sample_weights=torch.tensor([0.99, 0.01])
    )
    second_heavy = multi_positive_semantic_loss(
        prediction, teacher, labels, sample_weights=torch.tensor([0.01, 0.99])
    )
    assert not torch.isclose(first_heavy, second_heavy)

    model = AvailabilityAwareWarningModel(dropout=0.0)
    present = torch.ones(2)
    absent = torch.zeros(2)
    full = _forward(model, present, present)
    camera = _forward(model, present, absent)
    lidar = _forward(model, absent, present)
    weighted = sensor_combination_task_loss(
        full, camera, lidar, labels, torch.tensor([0.0, 1.0]), torch.tensor([0.99, 0.01])
    )
    assert torch.isfinite(weighted)
