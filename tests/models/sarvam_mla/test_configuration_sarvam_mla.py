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
"""Testing suite for the SarvamMLA configuration."""

import unittest

from transformers import SarvamMLAConfig, is_torch_available
from transformers.testing_utils import require_torch


if is_torch_available():
    import torch

    from transformers import AutoModelForCausalLM


# The rope settings of the released checkpoints, as stored in their `config.json`
DEEPSEEK_YARN = {
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "factor": 40.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "original_max_position_embeddings": 4096,
    "rope_theta": 10000.0,
    "type": "deepseek_yarn",
}
TINY = {
    "vocab_size": 99,
    "hidden_size": 32,
    "intermediate_size": 64,
    "moe_intermediate_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "kv_lora_rank": 16,
    "qk_rope_head_dim": 8,
    "qk_nope_head_dim": 8,
    "v_head_dim": 8,
}


class SarvamMLAConfigTest(unittest.TestCase):
    def test_deepseek_yarn_in_rope_scaling(self):
        # `sarvamai/sarvam-105b` format
        config = SarvamMLAConfig(rope_scaling=dict(DEEPSEEK_YARN))
        self.assertEqual(config.rope_parameters["rope_type"], "yarn")
        self.assertNotIn("type", config.rope_parameters)

    def test_deepseek_yarn_in_rope_parameters(self):
        # `sarvamai/sarvam-105b-1711` format
        config = SarvamMLAConfig(rope_parameters=DEEPSEEK_YARN | {"rope_type": "deepseek_yarn"})
        self.assertEqual(config.rope_parameters["rope_type"], "yarn")
        self.assertNotIn("type", config.rope_parameters)

    @require_torch
    def test_both_formats_build_the_same_model(self):
        old = SarvamMLAConfig(**TINY, rope_scaling=dict(DEEPSEEK_YARN))
        new = SarvamMLAConfig(**TINY, rope_parameters=DEEPSEEK_YARN | {"rope_type": "deepseek_yarn"})
        torch.manual_seed(0)
        old_model = AutoModelForCausalLM.from_config(old).eval()
        new_model = AutoModelForCausalLM.from_config(new).eval()
        new_model.load_state_dict(old_model.state_dict())
        input_ids = torch.arange(10)[None]
        with torch.no_grad():
            torch.testing.assert_close(new_model(input_ids).logits, old_model(input_ids).logits)
