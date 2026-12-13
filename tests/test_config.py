import pytest

from twin.config import Config, load_config


def test_load_config_reads_sections_and_applies_overrides(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text('heldout = true\n[weight]\nrho = [0.01, 0.02]\n[lora]\nrank = 16\n')
    cfg = load_config(str(path), ["weight.alpha=[0.2]", "activation.layers=[12]", "device=cuda", "lora.rank=4"])
    assert cfg.heldout and cfg.device == "cuda"
    assert cfg.weight.rho == [0.01, 0.02] and cfg.weight.alpha == [0.2] and cfg.weight.beta == Config().weight.beta
    assert cfg.activation.layers == [12] and cfg.lora.rank == 4 and cfg.lora.alpha == 32
    assert load_config() == Config()
    with pytest.raises(TypeError):
        load_config(overrides=["weight.rank=4"])
