import torch

from final_warning.evidence_unet import EvidenceUNet, OBJECT_TOKEN_DIM, build_detached_object_tokens
from final_warning.evidence_unet_losses import compute_evidence_unet_losses


def _inputs(batch: int = 2, objects: int = 3) -> dict[str, torch.Tensor]:
    lidar = torch.rand(batch, 5, 64, 80)
    lidar[:, 4] = (lidar[:, 4] > 0.75).float()
    return {
        "degraded_rgb": torch.rand(batch, 3, 64, 80),
        "projected_lidar": lidar,
        "object_tokens": torch.randn(batch, objects, OBJECT_TOKEN_DIM),
        "object_mask": torch.ones(batch, objects, dtype=torch.bool),
        "camera_present": torch.ones(batch),
        "lidar_present": torch.ones(batch),
    }


def test_forward_backward_shapes_and_finite_losses() -> None:
    torch.manual_seed(7)
    model = EvidenceUNet(base_channels=8, attention_heads=4, dropout=0.0)
    inputs = _inputs()
    output = model(**inputs)
    assert output.evidence_logits.shape == (2, 1, 64, 80)
    assert output.camera_validity_logits.shape == (2, 1, 64, 80)
    assert output.aleatoric_log_variance.shape == (2, 1, 64, 80)
    assert len(output.rgb_reliability) == 4
    assert torch.isfinite(output.evidence_logits).all()
    losses = compute_evidence_unet_losses(
        output,
        evidence_target=(inputs["projected_lidar"][:, 4:5] > 0).float(),
        camera_validity_target=torch.ones(2, 1, 64, 80),
        camera_present=inputs["camera_present"],
        lidar_present=inputs["lidar_present"],
    )
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_missing_camera_has_exact_zero_weight_and_no_rgb_leakage() -> None:
    torch.manual_seed(8)
    model = EvidenceUNet(base_channels=8, attention_heads=4, dropout=0.0).eval()
    inputs = _inputs(batch=1, objects=2)
    inputs["camera_present"] = torch.zeros(1)
    with torch.no_grad():
        first = model(**inputs)
        inputs["degraded_rgb"] = torch.rand_like(inputs["degraded_rgb"]) * 100.0
        second = model(**inputs)
    assert all(torch.count_nonzero(value) == 0 for value in first.rgb_reliability)
    assert torch.equal(first.evidence_logits, second.evidence_logits)
    assert torch.equal(first.camera_validity_logits, second.camera_validity_logits)


def test_both_missing_and_zero_objects_are_finite_and_fail_closed() -> None:
    model = EvidenceUNet(base_channels=8, attention_heads=4, dropout=0.0).eval()
    inputs = _inputs(batch=1, objects=0)
    inputs["camera_present"] = torch.zeros(1)
    inputs["lidar_present"] = torch.zeros(1)
    with torch.no_grad():
        output = model(**inputs)
    assert torch.isfinite(output.evidence_logits).all()
    assert torch.all(output.evidence_logits == -20.0)
    assert all(torch.count_nonzero(value) == 0 for value in output.rgb_reliability)
    assert all(torch.count_nonzero(value) == 0 for value in output.lidar_reliability)


def test_object_token_order_is_permutation_invariant() -> None:
    torch.manual_seed(9)
    model = EvidenceUNet(base_channels=8, attention_heads=4, dropout=0.0).eval()
    inputs = _inputs(batch=1, objects=3)
    with torch.no_grad():
        first = model(**inputs).evidence_logits
        permutation = torch.tensor([2, 0, 1])
        inputs["object_tokens"] = inputs["object_tokens"][:, permutation]
        inputs["object_mask"] = inputs["object_mask"][:, permutation]
        second = model(**inputs).evidence_logits
    assert torch.allclose(first, second, atol=1e-6, rtol=1e-6)


def test_perception_tokens_are_detached() -> None:
    count = 2
    values = {
        "fused_token": torch.randn(count, 256, requires_grad=True),
        "class_logits": torch.randn(count, 3, requires_grad=True),
        "lidar_only_class_logits": torch.randn(count, 3, requires_grad=True),
        "geometry_features": torch.randn(count, 10),
        "zone_one_hot": torch.nn.functional.one_hot(torch.tensor([0, 3]), 4).float(),
        "camera_availability": torch.tensor([0.9, 0.0]),
        "lidar_availability": torch.tensor([0.8, 0.8]),
        "camera_availability_threshold": 0.15,
    }
    tokens, mask = build_detached_object_tokens(**values)
    assert tokens.shape == (1, 2, OBJECT_TOKEN_DIM)
    assert mask.all()
    assert not tokens.requires_grad


def test_forced_lidar_only_tokens_cannot_retain_fused_camera_semantics() -> None:
    values = {
        "fused_token": torch.full((2, 256), 11.0, requires_grad=True),
        "lidar_canonical": torch.full((2, 256), 3.0, requires_grad=True),
        "class_logits": torch.tensor([[9.0, 0.0, 0.0], [9.0, 0.0, 0.0]]),
        "lidar_only_class_logits": torch.tensor([[0.0, 9.0, 0.0], [0.0, 9.0, 0.0]]),
        "geometry_features": torch.zeros(2, 10),
        "zone_one_hot": torch.nn.functional.one_hot(torch.tensor([0, 3]), 4).float(),
        "camera_availability": torch.ones(2),
        "lidar_availability": torch.ones(2),
        "camera_availability_threshold": 0.15,
        "force_lidar_only": True,
    }
    tokens, _ = build_detached_object_tokens(**values)
    assert torch.equal(tokens[0, :, :256], torch.full((2, 256), 3.0))
    assert torch.equal(tokens[0, :, 256:259].argmax(dim=-1), torch.ones(2, dtype=torch.long))
    assert not tokens.requires_grad
