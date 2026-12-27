# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from nemoguardrails.kb.utils import split_markdown_in_topic_chunks


def test_comment_in_code_block_is_not_a_heading():
    content = """# Foo CLI

## Install

```bash
# Update the package index
apt update
# Install the package
apt install foo
```

Restart your shell.

## Uninstall

Run `apt remove foo`."""

    assert split_markdown_in_topic_chunks(content) == [
        {
            "title": "Foo CLI - Install",
            "body": (
                "```bash\n# Update the package index\napt update\n# Install the package\napt install foo\n```\n\n"
                "Restart your shell."
            ),
        },
        {"title": "Foo CLI - Uninstall", "body": "Run `apt remove foo`."},
    ]


@pytest.mark.parametrize(
    "body",
    [
        "~~~\n# comment\n~~~",
        "   ```\n# comment\n   ```",
        "````markdown\n```\n# comment\n```\n````",
        "```\n~~~\n# comment\n```",
        "```text\n    ```\n# comment\n```",
        "```inline code```",
    ],
    ids=[
        "tildes",
        "indented",
        "shorter-fence-inside",
        "other-fence-inside",
        "indented-fence-inside",
        "inline-code",
    ],
)
def test_code_block_boundaries(body):
    """The section keeps its whole code block, and the heading after it still starts a new chunk."""
    chunks = split_markdown_in_topic_chunks(f"# First\n\n{body}\n\n# Second\n\nText")

    assert chunks == [{"title": "First", "body": body.strip()}, {"title": "Second", "body": "Text"}]
