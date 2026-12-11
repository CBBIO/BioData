"""Regression tests for the CUDA precision used by the FANTASIA reference vectors."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from CBBIO import EsmcEmbeddingGenerator, GenerationInput, Generator
from CBBIO.embeddings.models import esmc


@pytest.mark.parametrize("family", ["prott5", "prostt5", "ankh3"])
def test_t5_cuda_load_preserves_checkpoint_precision(monkeypatch: pytest.MonkeyPatch, family: str) -> None:
    torch = pytest.importorskip("torch")
    model = Mock()
    model.config = SimpleNamespace(num_layers=2)
    loader = Mock(return_value=model)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoConfig=SimpleNamespace(from_pretrained=lambda _: SimpleNamespace()),
            T5EncoderModel=SimpleNamespace(from_pretrained=loader),
            T5Tokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: object()),
        ),
    )

    Generator(model_class=family, device="cuda:0")

    assert loader.call_args.kwargs["torch_dtype"] is torch.float16
    model.to.assert_called_once_with("cuda:0")
    model.half.assert_not_called()


def test_masked_pooling_keeps_reference_fp16_rounding() -> None:
    torch = pytest.importorskip("torch")
    hidden = torch.tensor([[[1.0], [1.0], [2.002], [2000.0], [3000.0]]], dtype=torch.float16)
    model = Mock(return_value=SimpleNamespace(hidden_states=(hidden,)))
    model.config = SimpleNamespace(num_layers=1)

    def tokenize(*args: object, **kwargs: object) -> dict:
        return {"input_ids": torch.tensor([[10, 11, 12, 1, 0]]), "attention_mask": torch.tensor([[1, 1, 1, 1, 0]])}

    generator = Generator(model_class="prott5", model=model, tokenizer=tokenize)
    result = generator.generate([GenerationInput(id="P1", sequence="ACD")], layer_index=-1, pooler="mean", fail_fast=True)

    residues = hidden[0, :3]
    assert result.records[0].embedding == pytest.approx((residues.sum(dim=0) / 3).tolist(), rel=0, abs=0)


def test_esmc_600m_cuda_converts_checkpoint_before_rounding(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock()
    model.config = SimpleNamespace(d_model=1152, n_layers=36, num_hidden_layers=36)
    model.bfloat16.return_value = model

    class FakeBackbone:
        pass

    model.esmc = FakeBackbone()
    checkpoint = object()
    steps = Mock()
    steps.attach_mock(model.bfloat16, "bfloat16")
    steps.attach_mock(model.float, "float")
    steps.load_checkpoint.return_value = "biohub_v2"
    monkeypatch.setattr(esmc, "_PureEsmcBackbone", FakeBackbone)
    monkeypatch.setattr(esmc, "_read_esmc_checkpoint", lambda *args: checkpoint)
    monkeypatch.setattr(esmc, "load_esmc_checkpoint_into_model", steps.load_checkpoint)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoConfig=Mock(),
            AutoModel=Mock(),
            AutoModelForMaskedLM=SimpleNamespace(from_pretrained=lambda _: model, register=Mock()),
        ),
    )

    generator = Generator(model_class="esmc", device="cuda:0")

    assert steps.mock_calls == [call.load_checkpoint(model, checkpoint), call.bfloat16(), call.float()]
    assert isinstance(generator, EsmcEmbeddingGenerator)
    parameters = generator.model_metadata.parameters
    assert parameters is not None
    assert parameters["checkpoint_layout"] == "biohub_v2"
    assert parameters["precision_policy"] == "bf16_rounded_fp32_with_bf16_autocast"
