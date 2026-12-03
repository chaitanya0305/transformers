# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Testing suite for the PyTorch Ergo model."""

import json
import os
import tempfile
import unittest

from transformers import is_torch_available
from transformers.testing_utils import require_accelerate, require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch
    from safetensors.torch import load_file, save_file

    from transformers import AutoModelForCausalLM, ErgoConfig, ErgoForCausalLM, ErgoModel


class ErgoModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = ErgoModel

    small_config_overrides = {
        "hidden_size": 64,
        "num_attention_heads": 4,
        "first_dense_intermediate_size": 48,
        "shared_intermediate_size": 24,
        "moe_intermediate_size": 64,  # DeepGEMM requires a multiple of 64 for the down projection's input.
        # The first layer attends to a window and has a dense MLP, the second one attends to the whole context and has
        # experts
        "global_attention_every_n_layers": 2,
    }


@require_torch
class ErgoModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = ErgoModelTester
    model_split_percents = [0.5, 0.85, 0.9]  # it tries to offload everything with the default value

    @unittest.skip("Ergo introduced its forward API with the `cache` argument.")
    def test_bc_cache_name_forward(self):
        pass

    def test_reverse_loading_mapping(self, check_keys_were_modified=True):
        # Checkpoints have no base model prefix, so the names of the base model alone are not all mapped back
        super().test_reverse_loading_mapping(check_keys_were_modified, skip_base_model=True)

    def test_residual_stream_stays_in_float32(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            model = ErgoForCausalLM(config)
            expected_router_weight = model.model.layers[1].mlp.gate.linear.weight.detach().to(torch_device)
            model.save_pretrained(checkpoint_dir)
            model = ErgoForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.bfloat16).to(torch_device).eval()

        torch.testing.assert_close(
            model.model.layers[1].mlp.gate.linear.weight, expected_router_weight, rtol=0, atol=0
        )
        self.assertEqual(model.model.layers[1].mlp.experts.up_proj.dtype, torch.bfloat16)
        with torch.no_grad():
            outputs = model(**inputs_dict, output_hidden_states=True)
        self.assertEqual({hidden_states.dtype for hidden_states in outputs.hidden_states}, {torch.float32})
        self.assertEqual(outputs.logits.dtype, torch.float32)

    def _check_loads_quantized_checkpoint(self, quantization_config):
        # `Amazon-FMR/Ergo` (MXFP4) and `Amazon-FMR/Ergo-mxfp8` only quantize the routed experts, stored as
        # (num_experts, out_features, in_features) with an E8M0 scale per 32 inputs under `*_scale`
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        e2m1_values = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
        )
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            reference = ErgoForCausalLM(config)
            # The residual gates and expert norms are stored as `*.scale`: give them non-default values
            with torch.no_grad():
                reference.model.layers[1].feedforward_residual_gate.weight.normal_()
                reference.model.layers[1].mlp.experts.post_expert_norm.weight.normal_()
            reference.save_pretrained(checkpoint_dir)
            checkpoint_file = os.path.join(checkpoint_dir, "model.safetensors")
            state_dict = load_file(checkpoint_file)
            generator = torch.Generator().manual_seed(0)
            expected = {}
            for name in ("up_proj", "down_proj"):
                key = f"layers.1.feed_forward.{name}"
                num_experts, in_features, out_features = state_dict[key].shape
                scale = torch.randint(124, 130, (num_experts, out_features, in_features // 32), generator=generator)
                if quantization_config["quant_method"] == "mxfp4":
                    # Two E2M1 codes per byte, the even element in the low nibble
                    weight = torch.randint(0, 256, (num_experts, out_features, in_features // 2), generator=generator)
                    values = e2m1_values[torch.stack([weight & 0xF, weight >> 4], dim=-1)].flatten(-2)
                    weight = weight.to(torch.uint8)
                else:
                    weight = torch.randn(num_experts, out_features, in_features, generator=generator)
                    weight = weight.to(torch.float8_e4m3fn)
                    values = weight.float()
                values = values * torch.exp2(scale.float() - 127).repeat_interleave(32, dim=-1)
                expected[name] = values.transpose(1, 2).to(torch.bfloat16)
                state_dict[key] = weight
                state_dict[f"{key}_scale"] = scale.to(torch.uint8)
            save_file(state_dict, checkpoint_file, metadata={"format": "pt"})
            with open(os.path.join(checkpoint_dir, "config.json"), encoding="utf-8") as f:
                config_dict = json.load(f)
            config_dict["quantization_config"] = quantization_config
            with open(os.path.join(checkpoint_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump(config_dict, f)

            model, loading_info = AutoModelForCausalLM.from_pretrained(
                checkpoint_dir, dtype=torch.bfloat16, output_loading_info=True
            )

        self.assertEqual({info: keys for info, keys in loading_info.items() if keys}, {})
        experts = model.model.layers[1].mlp.experts
        torch.testing.assert_close(experts.up_proj, expected["up_proj"], rtol=0, atol=0)
        torch.testing.assert_close(experts.down_proj, expected["down_proj"], rtol=0, atol=0)
        for name in ("feedforward_residual_gate.weight", "mlp.experts.post_expert_norm.weight"):
            torch.testing.assert_close(
                model.model.layers[1].get_parameter(name),
                reference.model.layers[1].get_parameter(name),
                rtol=0,
                atol=0,
            )
        with torch.no_grad():
            model.to(torch_device)(**inputs_dict)

    def test_load_mxfp4_checkpoint(self):
        self._check_loads_quantized_checkpoint({"quant_method": "mxfp4"})

    @require_accelerate
    def test_load_mxfp8_checkpoint(self):
        self._check_loads_quantized_checkpoint(
            {"quant_method": "mxfp8", "activation_scheme": "dynamic", "weight_block_size": [1, 32]}
        )


@require_torch
class ErgoIntegrationTest(unittest.TestCase):
    def test_sdpa_logits_match_reference_model(self):
        config = ErgoConfig(
            vocab_size=32,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            first_dense_intermediate_size=24,
            shared_intermediate_size=16,
            moe_intermediate_size=8,
            num_experts=4,
            num_experts_per_tok=2,
            moe_routed_scaling_factor=2**0.5,
            sliding_window=4,
            global_attention_every_n_layers=2,
            global_attention_scale=1.5,
            initializer_range=0.25,
            pad_token_id=None,
        )
        model = ErgoForCausalLM(config)
        # Recreate the reference checkpoint independently of the model's initialization and module registration order.
        generator = torch.Generator().manual_seed(0)
        for name, tensor in sorted(model.state_dict().items()):
            tensor.normal_(mean=1.0 if "norm" in name else 0.0, std=config.initializer_range, generator=generator)

        with tempfile.TemporaryDirectory() as checkpoint_dir:
            model.save_pretrained(checkpoint_dir)
            model = ErgoForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
        model.to(torch_device)
        input_ids = torch.tensor([[27, 20, 16, 8, 9, 1, 2, 0]], device=torch_device)
        with torch.no_grad():
            logits = model(input_ids).logits[0].cpu()

        # The reference model produced these final-token logits in bf16 with the same weights and input IDs.
        expected_logits = torch.tensor(
            [
                2.37302, 0.77111, -0.70923, 1.24813, -0.11512, 1.59470, -1.37151, 2.76350,
                -0.76743, 1.19207, -2.48953, -2.19324, -0.22080, 0.88164, 1.24095, -0.58366,
                3.19297, -0.00008, -1.52792, 1.51696, 2.59393, -1.66312, -1.51730, 2.53036,
                -0.66511, 0.35579, -1.13868, -0.11314, 0.35275, -0.87769, 0.91574, 2.75441,
            ]
        )  # fmt: skip
        atol = 0.02
        torch.testing.assert_close(logits[-1], expected_logits, rtol=0, atol=atol)
        expected_across_positions = torch.tensor(
            [1.33998, 1.13097, 1.67545, 1.44971, 0.07750, 2.00424, 1.21753, 1.59470]
        )
        torch.testing.assert_close(logits[:, 5], expected_across_positions, rtol=0, atol=atol)
