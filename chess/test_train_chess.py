import pytest
import torch

from train_chess import GPT, GPTConfig, init_from


def tiny_config(**changes):
    return GPTConfig(**{"vocab_size": 32, "block_size": 16, "n_layer": 1, "n_head": 2, "n_embd": 8, **changes})


def save(model, config, path):
    torch.save({"model": model.state_dict(), "config": config.to_dict()}, path)


def test_init_from_copies_weights(tmp_path):
    config = tiny_config()
    source = GPT(config)
    save(source, config, tmp_path / "ckpt.pt")
    target = GPT(config)
    init_from(target, config, tmp_path / "ckpt.pt", "cpu")
    for name, value in source.state_dict().items():
        assert torch.equal(value, target.state_dict()[name])


def test_init_from_ignores_gradient_checkpointing(tmp_path):
    save(GPT(tiny_config()), tiny_config(), tmp_path / "ckpt.pt")
    config = tiny_config(gradient_checkpointing=True)
    init_from(GPT(config), config, tmp_path / "ckpt.pt", "cpu")


def test_init_from_rejects_other_architecture(tmp_path):
    save(GPT(tiny_config()), tiny_config(), tmp_path / "ckpt.pt")
    config = tiny_config(n_layer=2)
    with pytest.raises(SystemExit):
        init_from(GPT(config), config, tmp_path / "ckpt.pt", "cpu")
