# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from nemoguardrails.colang.v1_0.lang.utils import (
    extract_main_token,
    get_numbered_lines,
    parse_package_name,
    split_args,
)
from nemoguardrails.colang.v2_x.runtime.errors import ColangParsingError


def test_1():
    assert split_args("1") == ["1"]
    assert split_args('1, "a"') == ["1", '"a"']
    assert split_args("1, [1,2,3]") == ["1", "[1,2,3]"]
    assert split_args("1, numbers = [1,2,3]") == ["1", "numbers = [1,2,3]"]
    assert split_args("1, data = {'name': 'John'}") == ["1", "data = {'name': 'John'}"]
    assert split_args("'a,b, c'") == ["'a,b, c'"]

    assert split_args("1, 'a,b, c', x=[1,2,3], data = {'name': 'John'}") == [
        "1",
        "'a,b, c'",
        "x=[1,2,3]",
        "data = {'name': 'John'}",
    ]


def test_get_numbered_lines_or_continuation_at_eof():
    # A line ending in " or" as the final line must not raise IndexError.
    # The bounds guard previously only protected the "\\" continuation, so a
    # dangling " or" at end-of-file indexed past the last line.
    lines = get_numbered_lines("define flow test\n  user express greeting or")
    assert lines[-1]["text"] == "user express greeting or"


@pytest.mark.parametrize(
    "content",
    ["define flow test\n\\\n  bot express greeting", "define flow test\n\\\n\n  bot express greeting"],
    ids=["before-text", "before-blank-line"],
)
def test_get_numbered_lines_lone_backslash_continuation(content):
    """A line holding only the continuation backslash joins the next line, and is dropped before a blank line."""
    assert [line["text"] for line in get_numbered_lines(content)] == ["define flow test", "bot express greeting"]


def test_get_numbered_lines_or_continuation_merges():
    # A valid " or" continuation still merges onto the next line.
    lines = get_numbered_lines("define flow test\n  a or\n  b")
    assert [line["text"] for line in lines] == ["define flow test", "a or b"]


@pytest.mark.parametrize("args_str", [")", "a)b", "foo]", "x=1, y)", "}"])
def test_split_args_unbalanced_closing_bracket_raises_value_error(args_str):
    # A stray closing bracket with no matching opener previously indexed an empty
    # `stack` (`closing_char[stack[-1]]`), raising an uncaught IndexError instead of
    # the ValueError the function uses to report invalid syntax.
    with pytest.raises(ValueError):
        split_args(args_str)


@pytest.mark.parametrize(
    ("text", "main_token"),
    [("go", "go"), ("go to greeting", "go to"), ("else", "else"), ("else if $x", "else if")],
)
def test_extract_main_token_with_or_without_second_keyword(text, main_token):
    """`go` and `else` take the following keyword into the main token only when there is one."""
    assert extract_main_token(text) == main_token


def test_parse_package_name_empty_raises_parsing_error():
    """An import with no package name raises ColangParsingError instead of IndexError."""
    with pytest.raises(ColangParsingError, match="Missing package name"):
        parse_package_name("")
