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
from __future__ import annotations

from collections.abc import Sequence

from camel.configs.base_config import BaseConfig


class GenMagicConfig(BaseConfig):
    r"""Defines the parameters for generating chat completions using the
    GenMagic OpenAI-compatible API.

    Reference: https://genmagic.co/developers

    Args:
        temperature (float, optional): Sampling temperature to use, between
            :obj:`0` and :obj:`2`. (default: :obj:`None`)
        top_p (float, optional): Nucleus sampling probability mass.
            (default: :obj:`None`)
        stream (bool, optional): If True, partial message deltas will be sent
            as server-sent events as they become available.
            (default: :obj:`None`)
        stop (str or list, optional): Up to :obj:`4` sequences where the API
            will stop generating further tokens. (default: :obj:`None`)
        max_tokens (int, optional): The maximum number of tokens to generate
            in the chat completion. (default: :obj:`None`)
        response_format (object, optional): Output format specification such as
            {"type": "json_object"}. (default: :obj:`None`)
        tool_choice (Union[dict[str, str], str], optional): Controls which (if
            any) tool is called by the model. (default: :obj:`None`)
    """

    temperature: float | None = None
    top_p: float | None = None
    stream: bool | None = None
    stop: str | Sequence[str] | None = None
    max_tokens: int | None = None
    response_format: dict | None = None
    tool_choice: dict[str, str | dict[str, str]] | str | None = None


GENMAGIC_API_PARAMS = {param for param in GenMagicConfig.model_fields}
