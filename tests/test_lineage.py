import torch

from study.lineage import distance, shared_tensors


def _net(seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {"encoder.layer.0.weight": torch.randn(16, 16, generator=g), "encoder.layer.0.bias": torch.randn(16, generator=g),
            "encoder.norm.weight": torch.randn(16, generator=g), "steps": torch.tensor(3)}


def test_fine_tuned_copy_is_close_and_stranger_is_far():
    parent = _net(0)
    child = {f"vit.{k}": v + 0.01 * torch.randn_like(v) if v.is_floating_point() else v for k, v in parent.items()}
    child["classifier.weight"] = torch.randn(2, 16)
    near, far = distance(child, parent), distance({f"vit.{k}": v for k, v in _net(1).items()}, parent)
    assert near["shared_tensors"] == 3 and near["shared_values"] == 16 * 16 + 32
    assert near["relative_distance"] < 0.05 and near["cosine"] > 0.99
    assert far["relative_distance"] > 1.0 and abs(far["cosine"]) < 0.3


def test_heads_integers_and_other_shapes_are_left_out():
    parent = _net(0)
    child = dict(parent, **{"classifier.weight": torch.randn(2, 16), "encoder.norm.weight": torch.randn(8)})
    assert len(shared_tensors(child, parent)) == 2
    assert distance({"classifier.weight": torch.randn(2, 16)}, parent)["relative_distance"] is None


def test_an_ambiguous_name_is_not_matched():
    parent = {"a.w": torch.ones(2), "b.w": torch.zeros(2)}
    assert shared_tensors({"x.w": torch.ones(2)}, parent) == []
