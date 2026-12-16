import torch

from ihl.device import pick_device


def test_env_override(monkeypatch):
    monkeypatch.setenv("IHL_DEVICE", "cpu")
    assert pick_device() == torch.device("cpu")


def test_default_is_usable(monkeypatch):
    monkeypatch.delenv("IHL_DEVICE", raising=False)
    d = pick_device()
    assert torch.ones(2, device=d).sum().item() == 2
