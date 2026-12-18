# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========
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
# ========= Copyright 2023-2026 @ CAMEL-AI.org. All Rights Reserved. =========

import pytest

from camel.configs import GenMagicConfig
from camel.models import GenMagicModel, ModelFactory
from camel.types import ModelPlatformType, ModelType
from camel.utils import OpenAITokenCounter


@pytest.mark.model_backend
@pytest.mark.parametrize(
    "model_type",
    [
        ModelType.GENMAGIC_GEMMA_4_31B_FREE,
        ModelType.GENMAGIC_CLAUDE_SONNET_5_5,
        ModelType.GENMAGIC_GPT_6_3_ASTRA,
        ModelType.GENMAGIC_GEMINI_4_NEON,
    ],
)
def test_genmagic_model(model_type: ModelType, monkeypatch):
    monkeypatch.setenv("GENMAGIC_API_KEY", "gm_test_key")
    model_config_dict = GenMagicConfig().as_dict()
    model = GenMagicModel(model_type, model_config_dict)
    assert model.model_type == model_type
    assert model.model_config_dict == model_config_dict
    assert model._url == "https://genmagic.co/api/v1"
    assert isinstance(model.token_counter, OpenAITokenCounter)
    assert isinstance(model.model_type.value_for_tiktoken, str)
    assert isinstance(model.model_type.token_limit, int)


@pytest.mark.model_backend
def test_genmagic_model_factory(monkeypatch):
    monkeypatch.setenv("GENMAGIC_API_KEY", "gm_test_key")
    model = ModelFactory.create(
        model_platform=ModelPlatformType.GENMAGIC,
        model_type=ModelType.GENMAGIC_GEMMA_4_31B_FREE,
    )
    assert isinstance(model, GenMagicModel)
    assert model._url == "https://genmagic.co/api/v1"
