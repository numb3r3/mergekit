import torch
import transformers
from safetensors.torch import save_file

from mergekit.architecture import arch_info_for_config
from mergekit.architecture.auto import infer_architecture_info
from mergekit.architecture.conversion import (
    can_convert_checkpoint_keys,
    convert_checkpoint_tensors,
)
from mergekit.common import ModelReference
from mergekit.options import MergeOptions


def test_qwen3_moe_expert_weights_convert_to_v5_layout():
    sources = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.full((2, 3), 1.0),
        "model.layers.0.mlp.experts.1.gate_proj.weight": torch.full((2, 3), 2.0),
        "model.layers.0.mlp.experts.0.up_proj.weight": torch.full((2, 3), 3.0),
        "model.layers.0.mlp.experts.1.up_proj.weight": torch.full((2, 3), 4.0),
    }

    converted = convert_checkpoint_tensors(
        "qwen3_moe",
        sources,
        "model.layers.0.mlp.experts.gate_up_proj",
    )

    torch.testing.assert_close(
        converted,
        torch.stack(
            [
                torch.cat(
                    [
                        sources["model.layers.0.mlp.experts.0.gate_proj.weight"],
                        sources["model.layers.0.mlp.experts.0.up_proj.weight"],
                    ],
                    dim=0,
                ),
                torch.cat(
                    [
                        sources["model.layers.0.mlp.experts.1.gate_proj.weight"],
                        sources["model.layers.0.mlp.experts.1.up_proj.weight"],
                    ],
                    dim=0,
                ),
            ],
            dim=0,
        ),
    )


def test_mixtral_old_checkpoint_names_convert_to_v5_layout():
    sources = {
        "model.layers.0.block_sparse_moe.experts.0.w1.weight": torch.full((2, 3), 1.0),
        "model.layers.0.block_sparse_moe.experts.1.w1.weight": torch.full((2, 3), 2.0),
        "model.layers.0.block_sparse_moe.experts.0.w3.weight": torch.full((2, 3), 3.0),
        "model.layers.0.block_sparse_moe.experts.1.w3.weight": torch.full((2, 3), 4.0),
    }

    converted = convert_checkpoint_tensors(
        "mixtral",
        sources,
        "model.layers.0.mlp.experts.gate_up_proj",
    )

    torch.testing.assert_close(
        converted,
        torch.stack(
            [
                torch.cat(
                    [
                        sources["model.layers.0.block_sparse_moe.experts.0.w1.weight"],
                        sources["model.layers.0.block_sparse_moe.experts.0.w3.weight"],
                    ],
                    dim=0,
                ),
                torch.cat(
                    [
                        sources["model.layers.0.block_sparse_moe.experts.1.w1.weight"],
                        sources["model.layers.0.block_sparse_moe.experts.1.w3.weight"],
                    ],
                    dim=0,
                ),
            ],
            dim=0,
        ),
    )


def test_mixtral_writer_keys_convert_to_v5_layout():
    sources = {
        "model.layers.0.mlp.experts.0.w1.weight": torch.full((2, 3), 1.0),
        "model.layers.0.mlp.experts.1.w1.weight": torch.full((2, 3), 2.0),
        "model.layers.0.mlp.experts.0.w3.weight": torch.full((2, 3), 3.0),
        "model.layers.0.mlp.experts.1.w3.weight": torch.full((2, 3), 4.0),
    }

    converted = convert_checkpoint_tensors(
        "mixtral",
        sources,
        "model.layers.0.mlp.experts.gate_up_proj",
    )

    torch.testing.assert_close(
        converted,
        torch.stack(
            [
                torch.cat(
                    [
                        sources["model.layers.0.mlp.experts.0.w1.weight"],
                        sources["model.layers.0.mlp.experts.0.w3.weight"],
                    ],
                    dim=0,
                ),
                torch.cat(
                    [
                        sources["model.layers.0.mlp.experts.1.w1.weight"],
                        sources["model.layers.0.mlp.experts.1.w3.weight"],
                    ],
                    dim=0,
                ),
            ],
            dim=0,
        ),
    )


def test_key_conversion_requires_complete_single_pattern_groups():
    assert not can_convert_checkpoint_keys(
        "mixtral",
        {"model.layers.0.block_sparse_moe.experts.0.w2.weight"},
        "model.layers.0.mlp.experts.down_proj",
    )


def test_key_conversion_requires_matching_wildcard_groups():
    assert not can_convert_checkpoint_keys(
        "mixtral",
        {
            "model.layers.0.block_sparse_moe.experts.0.w1.weight",
            "model.layers.0.block_sparse_moe.experts.1.w1.weight",
            "model.layers.0.block_sparse_moe.experts.1.w3.weight",
            "model.layers.0.block_sparse_moe.experts.2.w3.weight",
        },
        "model.layers.0.mlp.experts.gate_up_proj",
    )


def test_key_conversion_requires_complete_multi_pattern_groups():
    assert not can_convert_checkpoint_keys(
        "mixtral",
        {
            "model.layers.0.block_sparse_moe.experts.0.w1.weight",
            "model.layers.0.block_sparse_moe.experts.0.w3.weight",
        },
        "model.layers.0.mlp.experts.gate_up_proj",
    )


def test_key_conversion_supports_later_one_to_many_targets():
    assert can_convert_checkpoint_keys(
        "hrm_text",
        {"layers.0.mlp.gate_up_proj.weight"},
        "layers.0.mlp.up_proj.weight",
    )


def test_tensor_conversion_supports_later_one_to_many_targets():
    converted = convert_checkpoint_tensors(
        "hrm_text",
        {"layers.0.mlp.gate_up_proj.weight": torch.arange(12).reshape(4, 3)},
        "layers.0.mlp.up_proj.weight",
    )

    torch.testing.assert_close(converted, torch.arange(6, 12).reshape(2, 3))


def test_mixtral_architecture_uses_json_v5_layout():
    cfg = transformers.MixtralConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_local_experts=2,
        num_experts_per_tok=1,
    )
    cfg.architectures = ["MixtralForCausalLM"]

    arch = arch_info_for_config(cfg)
    names = {w.name for w in arch.all_weights(cfg)}

    assert "model.layers.0.mlp.experts.gate_up_proj" in names
    assert "model.layers.0.mlp.experts.down_proj" in names
    assert "model.layers.0.block_sparse_moe.experts.0.w1.weight" not in names


def test_qwen3_5_decision_architecture_lists_marker_table():
    text = transformers.PretrainedConfig(
        num_hidden_layers=4,
        mtp_num_hidden_layers=1,
        vocab_size=32,
    )
    vision = transformers.PretrainedConfig(depth=2)
    cfg = transformers.PretrainedConfig(text_config=text, vision_config=vision)
    cfg.model_type = "qwen3_5"
    cfg.architectures = ["Qwen3_5ForDecision"]

    arch = arch_info_for_config(cfg)
    weights = {w.name: w for w in arch.all_weights(cfg)}

    embed = weights["model.language_model.embed_tokens.weight"]
    fusion = weights["model.language_model.embed_tokens.fusion_embedding.weight"]
    marker = weights["marker_head.weight"]
    assert embed.vocabulary_axis == 0
    assert fusion.vocabulary_axis is None and not fusion.optional
    assert marker.vocabulary_axis is None and not marker.optional
    assert weights["lm_head.weight"].optional
    assert weights["model.language_model.layers.0.self_attn.q_proj.weight"].optional
    assert weights["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"].optional
    assert weights["model.language_model.layers.3.linear_attn.A_log"].optional
    assert "model.visual.blocks.1.attn.qkv.weight" in weights
    assert "model.visual.merger.linear_fc2.bias" in weights
    assert weights["mtp.fc.weight"].optional
    assert weights["mtp.layers.0.self_attn.o_proj.weight"].optional


def test_gemma4_decision_architecture_lists_marker_table():
    text = transformers.PretrainedConfig(
        num_hidden_layers=4,
        vocab_size=32,
    )
    vision = transformers.PretrainedConfig(num_hidden_layers=2)
    cfg = transformers.PretrainedConfig(text_config=text, vision_config=vision)
    cfg.model_type = "gemma4"
    cfg.architectures = ["Gemma4ForDecision"]

    arch = arch_info_for_config(cfg)
    weights = {w.name: w for w in arch.all_weights(cfg)}

    embed = weights["model.language_model.embed_tokens.weight"]
    fusion = weights["model.language_model.embed_tokens.fusion_embedding.weight"]
    marker = weights["marker_head.weight"]
    assert embed.vocabulary_axis == 0
    assert fusion.vocabulary_axis is None and not fusion.optional
    assert marker.vocabulary_axis is None and not marker.optional
    assert weights["lm_head.weight"].optional
    assert weights["model.language_model.layers.0.self_attn.v_proj.weight"].optional
    assert not weights["model.language_model.layers.0.self_attn.q_proj.weight"].optional
    assert "model.vision_tower.encoder.layers.1.self_attn.q_proj.linear.weight" in weights
    assert "model.vision_tower.encoder.layers.0.mlp.down_proj.linear.weight" in weights
    assert "model.vision_tower.patch_embedder.input_proj.weight" in weights
    assert "model.embed_vision.embedding_projection.weight" in weights
    assert weights["model.vision_tower.std_scale"].vocabulary_axis is None


def test_qwen3_moe_architecture_uses_json_v5_layout():
    cfg = transformers.Qwen3MoeConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=2,
        num_experts_per_tok=1,
    )
    cfg.architectures = ["Qwen3MoeForCausalLM"]

    arch = arch_info_for_config(cfg)
    names = {w.name for w in arch.all_weights(cfg)}

    assert "model.layers.0.mlp.experts.gate_up_proj" in names
    assert "model.layers.0.mlp.experts.down_proj" in names
    assert "model.layers.0.mlp.experts.0.gate_proj.weight" not in names


def test_auto_inference_uses_transformers_v5_layout_with_old_checkpoint_keys(
    tmp_path,
):
    cfg = transformers.MixtralConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_local_experts=2,
        num_experts_per_tok=1,
    )
    cfg.architectures = ["UnknownMixtralForCausalLM"]
    cfg.save_pretrained(tmp_path)
    save_file(
        {
            "model.layers.0.block_sparse_moe.experts.0.w1.weight": torch.zeros(2, 3),
            "model.layers.0.block_sparse_moe.experts.1.w1.weight": torch.zeros(2, 3),
            "model.layers.0.block_sparse_moe.experts.0.w3.weight": torch.zeros(2, 3),
            "model.layers.0.block_sparse_moe.experts.1.w3.weight": torch.zeros(2, 3),
            "model.layers.0.block_sparse_moe.experts.0.w2.weight": torch.zeros(2, 3),
            "model.layers.0.block_sparse_moe.experts.1.w2.weight": torch.zeros(2, 3),
        },
        tmp_path / "model.safetensors",
    )
    model_ref = ModelReference.parse(str(tmp_path))

    arch = infer_architecture_info((model_ref,), model_ref, MergeOptions())
    weights = {w.name: w for w in arch.all_weights(cfg)}

    assert "model.layers.0.mlp.experts.gate_up_proj" in weights
    assert "model.layers.0.mlp.experts.down_proj" in weights
    assert not weights["model.layers.0.mlp.experts.gate_up_proj"].optional
    assert (
        "model.layers.${layer_index}.block_sparse_moe.experts.0.w1.weight"
        not in weights
    )


def test_auto_inference_marks_template_optional_if_missing_in_any_layer(tmp_path):
    cfg = transformers.MixtralConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_local_experts=2,
        num_experts_per_tok=1,
    )
    cfg.architectures = ["UnknownMixtralForCausalLM"]
    cfg.save_pretrained(tmp_path)
    save_file(
        {
            "model.layers.0.block_sparse_moe.experts.0.w1.weight": torch.zeros(2, 3),
            "model.layers.0.block_sparse_moe.experts.1.w1.weight": torch.zeros(2, 3),
            "model.layers.0.block_sparse_moe.experts.0.w3.weight": torch.zeros(2, 3),
            "model.layers.0.block_sparse_moe.experts.1.w3.weight": torch.zeros(2, 3),
            "model.layers.1.block_sparse_moe.experts.0.w1.weight": torch.zeros(2, 3),
            "model.layers.1.block_sparse_moe.experts.1.w1.weight": torch.zeros(2, 3),
            "model.layers.1.block_sparse_moe.experts.0.w3.weight": torch.zeros(2, 3),
        },
        tmp_path / "model.safetensors",
    )
    model_ref = ModelReference.parse(str(tmp_path))

    arch = infer_architecture_info((model_ref,), model_ref, MergeOptions())
    module_arch = arch.modules["default"].architecture
    weights = {w.name: w for w in module_arch.layer_weights(0, cfg)}

    assert weights["model.layers.0.mlp.experts.gate_up_proj"].optional
