import dataclasses

import pytest
import torch
from torch import nn

from openpi.training import config as _config

from . import train_pytorch


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.paligemma_with_expert = nn.Module()
        self.paligemma_with_expert.paligemma = nn.Linear(2, 2, bias=False)
        self.paligemma_with_expert.gemma_expert = nn.Linear(2, 2, bias=False)
        self.action_in_proj = nn.Linear(2, 2, bias=False)
        self.action_out_proj = nn.Linear(2, 1, bias=False)
        self.time_mlp_in = nn.Linear(1, 2, bias=False)
        self.time_mlp_out = nn.Linear(2, 2, bias=False)
        for parameter in self.parameters():
            nn.init.constant_(parameter, 0.25)

    def forward(self, value):
        prefix = self.paligemma_with_expert.paligemma(value)
        suffix = self.action_in_proj(value) + self.time_mlp_out(self.time_mlp_in(value[:, :1]))
        return self.action_out_proj(self.paligemma_with_expert.gemma_expert(prefix + suffix))


def test_expert_only_updates_expert_and_projections():
    model = TinyPolicy()
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    parameters = train_pytorch.get_model_parameters(model, train_expert_only=True)
    optimizer = torch.optim.AdamW(parameters, lr=0.01)

    (model(torch.ones(2, 2)) - 1).square().mean().backward()
    frozen = list(model.paligemma_with_expert.paligemma.parameters())
    assert all(parameter.grad is None for parameter in frozen)
    assert not ({id(parameter) for parameter in frozen} & {id(parameter) for parameter in parameters})
    optimizer.step()

    for name, parameter in model.named_parameters():
        if name.startswith("paligemma_with_expert.paligemma."):
            assert torch.equal(parameter, before[name])
        else:
            assert parameter.grad is not None
            assert not torch.equal(parameter, before[name])


def test_default_keeps_full_model_trainable():
    model = TinyPolicy()
    assert {id(parameter) for parameter in train_pytorch.get_model_parameters(model)} == {
        id(parameter) for parameter in model.parameters()
    }
    assert _config.get_config("debug").pytorch_train_expert_only is False


@pytest.mark.parametrize("overwrite", [False, True])
def test_expert_only_requires_pretrained_weights(tmp_path, monkeypatch, overwrite):
    config = dataclasses.replace(
        _config.get_config("debug"),
        exp_name="expert_only",
        checkpoint_base_dir=str(tmp_path),
        pytorch_train_expert_only=True,
        overwrite=overwrite,
    )
    if overwrite:
        config.checkpoint_dir.mkdir(parents=True)
        (config.checkpoint_dir / "keep.txt").write_text("existing checkpoint")
    monkeypatch.setattr(train_pytorch, "setup_ddp", lambda: (False, 0, torch.device("cpu")))
    with pytest.raises(ValueError, match="requires --pytorch-weight-path"):
        train_pytorch.train_loop(config)
    if overwrite:
        assert (config.checkpoint_dir / "keep.txt").read_text() == "existing checkpoint"
    else:
        assert not config.checkpoint_dir.exists()
