from __future__ import annotations

import builtins
import sys
import types
from typing import Any, Sequence, cast

import pytest

from CBBIO.embeddings import EmbeddingDependencyError, GenerationInput
from CBBIO.embeddings.models.esmc import (
    ESMC_HF_MODEL_NAMES,
    register_hf_esmc_architecture,
)
from CBBIO import EsmcEmbeddingGenerator, EsmcPreprocessor


class _FakeTensor:
    def __init__(self, data: Any, *, device: str = "cpu") -> None:
        self.data = data
        self.device = device

    def __getitem__(self, item: Any) -> "_FakeTensor":
        if isinstance(item, tuple):
            first = item[0]
            second = item[1] if len(item) > 1 else slice(None)
            base = self.data[first]
            return _FakeTensor(base[second], device=self.device)
        return _FakeTensor(self.data[item], device=self.device)

    def __ne__(self, other: object) -> "_FakeTensor":
        if isinstance(self.data, list):
            return _FakeTensor([[value != other for value in row] for row in self.data], device=self.device)
        return _FakeTensor(self.data != other, device=self.device)

    def to(self, device: str) -> "_FakeTensor":
        return _FakeTensor(self.data, device=str(device))

    def tolist(self) -> Any:
        return self.data


class _FakeSdkOutput:
    def __init__(self, hidden_states: Any) -> None:
        self.hidden_states = hidden_states


class _FakeHfTokenizer:
    name_or_path = "fake-esmc-tokenizer"

    def __call__(
        self,
        sequences: list[str],
        *,
        add_special_tokens: bool = True,
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, _FakeTensor]:
        _ = add_special_tokens, padding, return_tensors
        max_len = max(len(sequence) for sequence in sequences) + 2
        token_rows = []
        mask_rows = []
        for sequence in sequences:
            row = [0] + list(range(5, 5 + len(sequence))) + [2]
            mask = [1] * len(row)
            row.extend([1] * (max_len - len(row)))
            mask.extend([0] * (max_len - len(mask)))
            token_rows.append(row)
            mask_rows.append(mask)
        return {"input_ids": _FakeTensor(token_rows), "attention_mask": _FakeTensor(mask_rows)}


class _FakeHfModel:
    def __init__(self) -> None:
        self.config = types.SimpleNamespace(num_hidden_layers=30)
        self.to_args: tuple[Any, ...] | None = None
        self.to_kwargs: dict[str, Any] | None = None

    def to(self, *args: Any, **kwargs: Any) -> "_FakeHfModel":
        self.to_args = args
        self.to_kwargs = kwargs
        return self

    def eval(self) -> None:
        return None

    def __call__(self, **kwargs: Any) -> _FakeSdkOutput:
        token_rows = kwargs["input_ids"].tolist()
        seq_len = len(token_rows[0])
        hidden_states = []
        for hidden_state_index in range(31):
            layer = hidden_state_index - 1
            hidden_states.append(
                _FakeTensor(
                    [
                        [[float(layer), float(row_index * 100 + pos)] for pos in range(seq_len)]
                        for row_index, _row in enumerate(token_rows)
                    ]
                )
            )
        return _FakeSdkOutput(hidden_states)


def test_esmc_preprocessor_replaces_ambiguous_amino_acids() -> None:
    pre = EsmcPreprocessor()
    assert pre.preprocess("acduzob") == "ACDXXXX"


def test_esmc_generator_raises_dependency_error_when_transformers_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def _raising_import(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        if name == "transformers" or name.startswith("transformers."):
            raise ModuleNotFoundError("No module named 'transformers'")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _raising_import)
    monkeypatch.delitem(sys.modules, "transformers", raising=False)

    with pytest.raises(EmbeddingDependencyError, match="transformers"):
        EsmcEmbeddingGenerator(model_name="biohub/ESMC-300M")


def test_esmc_generate_returns_per_residue_matrix_without_pooling() -> None:
    generator = EsmcEmbeddingGenerator(
        model=_FakeHfModel(),
        tokenizer=_FakeHfTokenizer(),
        model_name="esmc_300m",
    )

    result = generator.generate([GenerationInput(id="Q1", sequence="ACDE")], layer_index=[0, 1], fail_fast=True)
    assert result.errors == []
    assert [record.layer_index for record in result.records] == [0, 1]
    assert result.records[0].shape == (4, 2)
    second_embedding = cast(Sequence[Sequence[float]], result.records[1].embedding)
    assert second_embedding[0][0] == 1.0
    assert isinstance(result.records[0].embedding[0], list)


def test_esmc_mean_and_cls_poolers_use_expected_tokens() -> None:
    generator = EsmcEmbeddingGenerator(model=_FakeHfModel(), tokenizer=_FakeHfTokenizer(), model_name="esmc_300m")

    mean = generator.generate([GenerationInput(id="Q1", sequence="ACDE")], layer_index=[1], pooler="mean", fail_fast=True)
    cls = generator.generate([GenerationInput(id="Q1", sequence="ACDE")], layer_index=[1], pooler="cls", fail_fast=True)

    assert mean.errors == []
    assert mean.records[0].shape == (2,)
    assert mean.records[0].embedding == [1.0, 2.5]
    assert cls.records[0].shape == (2,)
    assert cls.records[0].embedding == [1.0, 0.0]


def test_esmc_available_layers_uses_model_config() -> None:
    generator = EsmcEmbeddingGenerator(model=_FakeHfModel(), tokenizer=_FakeHfTokenizer(), model_name="esmc_300m")
    assert generator.num_layers() == 30
    assert generator.available_layers()[:3] == [0, 1, 2]


def test_esmc_layer_none_requests_all_known_layers() -> None:
    generator = EsmcEmbeddingGenerator(model=_FakeHfModel(), tokenizer=_FakeHfTokenizer(), model_name="esmc_300m")

    result = generator.generate([GenerationInput(id="Q1", sequence="AC")], layer_index=None, pooler="cls", fail_fast=True)

    assert [record.layer_index for record in result.records] == list(range(30))


def test_esmc_negative_layer_index_resolves_from_available_layers() -> None:
    generator = EsmcEmbeddingGenerator(model=_FakeHfModel(), tokenizer=_FakeHfTokenizer(), model_name="esmc_300m")

    result = generator.generate([GenerationInput(id="Q1", sequence="AC")], layer_index=[-1], pooler="cls", fail_fast=True)

    assert [record.layer_index for record in result.records] == [29]


def test_esmc_generator_loads_biohub_transformers_model_for_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_models: list[str] = []

    class _FakeAutoModel:
        @staticmethod
        def register(config_class: type[object], model_class: type[object], exist_ok: bool = False) -> None:
            _ = config_class, model_class, exist_ok

        @staticmethod
        def from_pretrained(model_name: str, **kwargs: Any) -> _FakeHfModel:
            _ = kwargs
            observed_models.append(model_name)
            return _FakeHfModel()

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_name: str, **kwargs: Any) -> _FakeHfTokenizer:
            _ = model_name, kwargs
            return _FakeHfTokenizer()

    class _FakeAutoConfig:
        @staticmethod
        def register(model_type: str, config_class: type[object], exist_ok: bool = False) -> None:
            _ = model_type, config_class, exist_ok

    class _FakeEsmConfig:
        pass

    class _FakeEsmModel:
        config_class = _FakeEsmConfig

    fake_transformers = types.SimpleNamespace(
        AutoConfig=_FakeAutoConfig,
        AutoModel=_FakeAutoModel,
        AutoModelForMaskedLM=_FakeAutoModel,
        AutoTokenizer=_FakeAutoTokenizer,
        EsmConfig=_FakeEsmConfig,
        EsmModel=_FakeEsmModel,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    for alias, reference in ESMC_HF_MODEL_NAMES.items():
        generator = EsmcEmbeddingGenerator(model_name=alias, device="cpu")
        assert generator.model_metadata.model_reference == reference

    assert observed_models == [reference for reference in ESMC_HF_MODEL_NAMES.values()]


def test_register_hf_esmc_architecture_uses_matching_model_config_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registrations: list[tuple[type[object], type[object]]] = []

    class _FakeAutoModel:
        @staticmethod
        def register(config_class: type[object], model_class: type[object], exist_ok: bool = False) -> None:
            _ = exist_ok
            if getattr(model_class, "config_class", None) is not config_class:
                raise ValueError("model config_class must match registered config_class")
            registrations.append((config_class, model_class))

    class _FakeAutoConfig:
        @staticmethod
        def register(model_type: str, config_class: type[object], exist_ok: bool = False) -> None:
            _ = model_type, config_class, exist_ok

    class _FakeEsmConfig:
        pass

    class _FakeEsmModel:
        config_class = _FakeEsmConfig

    fake_transformers = types.SimpleNamespace(
        AutoConfig=_FakeAutoConfig,
        AutoModel=_FakeAutoModel,
        AutoModelForMaskedLM=_FakeAutoModel,
        EsmConfig=_FakeEsmConfig,
        EsmModel=_FakeEsmModel,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    register_hf_esmc_architecture()
    register_hf_esmc_architecture()

    assert len(registrations) == 4
    assert registrations[0] == registrations[2]
    assert registrations[1] == registrations[3]
    assert registrations[0][0] is registrations[1][0]


def test_register_hf_esmc_architecture_resolves_cached_config() -> None:
    from transformers import AutoConfig

    register_hf_esmc_architecture()
    config = AutoConfig.from_pretrained("biohub/ESMC-300M", local_files_only=True)

    assert config.model_type == "esmc"
    assert config.hidden_size == 960
    assert config.num_hidden_layers == 30
    assert config.num_attention_heads == 15


def _biohub_v2_state_dict_from_backbone(backbone: Any, prefix: str = "esmc.") -> dict[str, Any]:
    """Build a Biohub 2026-09 (Llama-style) state dict from a local backbone, for round-trip tests."""
    import torch

    out: dict[str, Any] = {prefix + "embed_tokens.weight": backbone.embed.weight.detach().clone()}
    for i, block in enumerate(backbone.transformer.blocks):
        d = block.attn.d_model
        q, k, v = block.attn.layernorm_qkv.weight.detach().split(d, dim=0)
        gate, up = block.ffn.fc1_weight.detach().chunk(2, dim=0)
        src = f"{prefix}layers.{i}."
        out.update({
            src + "input_layernorm.weight": block.attn.layernorm_qkv.layer_norm_weight.detach().clone(),
            src + "input_layernorm.bias": block.attn.layernorm_qkv.layer_norm_bias.detach().clone(),
            src + "self_attn.q_proj.weight": q.clone(),
            src + "self_attn.k_proj.weight": k.clone(),
            src + "self_attn.v_proj.weight": v.clone(),
            src + "self_attn.q_norm.weight": block.attn.q_ln.weight.detach().clone(),
            src + "self_attn.k_norm.weight": block.attn.k_ln.weight.detach().clone(),
            src + "self_attn.o_proj.weight": block.attn.out_proj.weight.detach().clone(),
            src + "post_attention_layernorm.weight": block.ffn.layer_norm_weight.detach().clone(),
            src + "post_attention_layernorm.bias": block.ffn.layer_norm_bias.detach().clone(),
            src + "mlp.gate_proj.weight": gate.clone(),
            src + "mlp.up_proj.weight": up.clone(),
            src + "mlp.down_proj.weight": block.ffn.fc2_weight.detach().clone(),
        })
    out[prefix + "norm.weight"] = backbone.transformer.norm.weight.detach().clone()
    return out


class _BackboneHolder:
    """Minimal model exposing the ``esmc`` backbone with an ``esmc.``-prefixed state dict."""

    def __init__(self, backbone: Any) -> None:
        import torch.nn as nn

        self.module = nn.Module()
        self.module.esmc = backbone

    def state_dict(self) -> dict[str, Any]:
        return self.module.state_dict()

    def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> Any:
        return self.module.load_state_dict(state, strict=strict)


def test_biohub_v2_checkpoint_layout_round_trips_to_identical_outputs() -> None:
    torch = pytest.importorskip("torch")
    from CBBIO.embeddings.models.esmc import (
        _PureEsmcBackbone,
        detect_esmc_checkpoint_layout,
        load_esmc_checkpoint_into_model,
    )

    torch.manual_seed(0)
    source = _PureEsmcBackbone(d_model=32, n_heads=4, n_layers=2)
    for param in source.parameters():
        torch.nn.init.normal_(param, std=0.2)
    state = _biohub_v2_state_dict_from_backbone(source)
    assert detect_esmc_checkpoint_layout(state) == "biohub_v2"

    target = _PureEsmcBackbone(d_model=32, n_heads=4, n_layers=2)
    for param in target.parameters():
        torch.nn.init.zeros_(param)
    layout = load_esmc_checkpoint_into_model(_BackboneHolder(target), state)
    assert layout == "biohub_v2"

    tokens = torch.randint(4, 24, (2, 11))
    with torch.no_grad():
        expected = source(input_ids=tokens).hidden_states
        observed = target(input_ids=tokens).hidden_states
    assert torch.allclose(expected, observed, atol=1e-6)


def test_esmc_checkpoint_missing_backbone_weights_raises() -> None:
    torch = pytest.importorskip("torch")
    from CBBIO.embeddings import EmbeddingBackendError
    from CBBIO.embeddings.models.esmc import _PureEsmcBackbone, load_esmc_checkpoint_into_model

    source = _PureEsmcBackbone(d_model=32, n_heads=4, n_layers=2)
    state = _biohub_v2_state_dict_from_backbone(source)
    for key in [k for k in state if ".layers.1." in k]:
        del state[key]
    with pytest.raises(EmbeddingBackendError):
        load_esmc_checkpoint_into_model(_BackboneHolder(_PureEsmcBackbone(d_model=32, n_heads=4, n_layers=2)), state)


def test_unknown_esmc_checkpoint_layout_raises() -> None:
    pytest.importorskip("torch")
    from CBBIO.embeddings import EmbeddingBackendError
    from CBBIO.embeddings.models.esmc import convert_esmc_checkpoint_state_dict

    with pytest.raises(EmbeddingBackendError):
        convert_esmc_checkpoint_state_dict({"encoder.weight": None})
