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

import re
import tempfile
from pathlib import Path

import pytest

from nemoguardrails import RailsConfig
from nemoguardrails.colang import parse_colang_file
from nemoguardrails.colang.v1_0.lang.colang_parser import ColangParser
from nemoguardrails.colang.v2_x.lang.parser import ColangParser as V2ColangParser
from nemoguardrails.colang.v2_x.lang.utils import format_colang_parsing_error_message
from nemoguardrails.colang.v2_x.runtime.errors import ColangParsingError

V2_YAML = 'colang_version: "2.x"\n'


def _load_from_content(colang_content, yaml_content):
    return RailsConfig.from_content(colang_content=colang_content, yaml_content=yaml_content)


def _load_from_path(colang_content, yaml_content):
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        (temp_path / "config.yml").write_text(yaml_content or "models: []\n")
        (temp_path / "main.co").write_text(colang_content)
        return RailsConfig.from_path(str(temp_path))


entry_points = pytest.mark.parametrize("load", [_load_from_content, _load_from_path], ids=["from_content", "from_path"])


class _ParserStepBudgetExceeded(BaseException):
    """Raised past the step budget; a BaseException so that the parser's `except Exception` cannot wrap it."""


@pytest.fixture
def parser_step_budget(monkeypatch):
    """Fails the test when the Colang 1.0 parser fetches more than 1000 lines."""
    fetch_current_line = ColangParser._fetch_current_line
    steps = 0

    def bounded_fetch_current_line(self):
        nonlocal steps
        steps += 1
        if steps > 1000:
            raise _ParserStepBudgetExceeded(f"the parser fetched {steps} lines")
        fetch_current_line(self)

    monkeypatch.setattr(ColangParser, "_fetch_current_line", bounded_fetch_current_line)


class _SelfFeedingParser(ColangParser):
    """Copies each import line forward, so the input left to parse never shrinks."""

    def _record_import(self):
        self.lines.insert(self.current_line_idx + 1, dict(self.current_line))
        self.current_line_idx += 1


@pytest.mark.parametrize(
    ("error_type", "location", "expected"),
    [
        (IndexError, {}, "bad value"),
        (ColangParsingError, {"line": 9}, "bad value"),
        (ColangParsingError, {"line": 2}, "bad value:\n  set $x\n^"),
        (ColangParsingError, {"line": 2, "column": 3}, "bad value:\n  set $x\n  ^"),
    ],
    ids=["no-line", "line-out-of-range", "line", "line-and-column"],
)
def test_format_colang_parsing_error_message(error_type, location, expected):
    """The formatter quotes the offending line when the error carries a valid line, else returns the message."""
    exception = error_type("bad value", **location)

    assert format_colang_parsing_error_message(exception, "define flow f\n  set $x\n") == expected


@pytest.mark.parametrize(
    ("content", "line"),
    [
        ("define flow f\n  launch rocket\n", 2),
        ('define user hi\n  "hi"\nimport\n', 3),
        ("define flow f\n  bot say(a=1\n", 2),
    ],
    ids=["flow-line", "import-line", "flow-element"],
)
def test_v1_parse_error_carries_location(content, line):
    """A Colang 1.0 parse failure raises ColangParsingError with the failing line, the filename and the cause."""
    with pytest.raises(ColangParsingError, match=f"Error parsing line {line} in main.co") as exc_info:
        parse_colang_file("main.co", content=content)

    assert exc_info.value.line == line
    assert exc_info.value.filename == "main.co"
    assert exc_info.value.__cause__ is not None


@pytest.mark.parametrize(
    ("content", "version", "line"),
    [
        ("flow main\n  $x = = 1\n", "2.x", 2),
        ("define flow f\n  goto missing\n", "1.0", None),
    ],
    ids=["v2-syntax", "v1-undefined-checkpoint"],
)
def test_parse_colang_file_raises_parsing_error(content, version, line):
    """`parse_colang_file` raises ColangParsingError for any parser failure, keeping the location and the cause."""
    with pytest.raises(ColangParsingError) as exc_info:
        parse_colang_file("main.co", content=content, version=version)

    assert exc_info.value.line == line
    assert exc_info.value.filename == "main.co"
    assert exc_info.value.__cause__ is not None


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("define flow f\n  go\n", "Unknown main token 'go'"),
        ("define go\n  x\n", 'Unknown token: "go"'),
        ("define flow f\n  bot say(a=1\n", "Missing closing parenthesis"),
        ("define flow f\n  user hi(\n", "Missing closing parenthesis"),
        ("define flow f\n  bot say(a=b=c)\n", "Invalid parameter: 'a=b=c'"),
        ("define flow f\n  set $x\n", "Invalid set statement"),
        ("define flow f\n  set = 1\n", "Invalid set statement"),
        ("define flow f\n  run = foo\n", "Missing result variable"),
        ("define flow f\n  bot say(a=b)\n", "Invalid value: 'b'"),
        ("define flow f\n  bot say(a=1 2)\n", "Invalid value: '1 2'"),
        ("define flow f\n  bot say(b)\n", "Invalid value: 'b'"),
    ],
    ids=[
        "go",
        "define-go",
        "unclosed-params",
        "empty-params",
        "double-equals-param",
        "set-without-equals",
        "set-without-name",
        "run-without-result-name",
        "identifier-value",
        "invalid-literal-value",
        "identifier-flag-param",
    ],
)
def test_malformed_v1_construct_raises_parsing_error_naming_it(content, message):
    """A malformed Colang 1.0 construct raises ColangParsingError whose message names the construct."""
    with pytest.raises(ColangParsingError, match=re.escape(message)):
        parse_colang_file("main.co", content=content)


@pytest.mark.parametrize(
    "content",
    [
        "define flow f\n",
        "define subflow f\n",
        "define flow\n",
        "define test flow f\n",
        "define bot greet\n",
        'define user hi\n  "hi"\ndefine flow f\n',
    ],
    ids=["flow", "subflow", "anonymous-flow", "flow-with-modifier", "bot", "flow-after-other-definitions"],
)
@pytest.mark.usefixtures("parser_step_budget")
def test_v1_define_without_body_at_end_raises_parsing_error(content):
    """A Colang 1.0 define statement with no indented body at the end of the input raises ColangParsingError."""
    with pytest.raises(ColangParsingError, match="Expected indented block after define statement"):
        parse_colang_file("main.co", content=content)


@pytest.mark.parametrize(
    "content",
    ["define user express greeting\n", "define user express greeting\ndefine flow f\n  user express greeting\n"],
    ids=["at-end", "before-unindented-line"],
)
def test_v1_define_user_without_body_uses_its_name_as_the_example(content):
    """A Colang 1.0 `define user` with no body takes its own intent name as the example."""
    result = parse_colang_file("main.co", content=content)

    assert result["user_messages"] == {"express greeting": ["{intent:express|greeting}"]}


@pytest.mark.usefixtures("parser_step_budget")
def test_v1_parser_stops_when_the_input_keeps_growing():
    """The Colang 1.0 parser raises ColangParsingError when it keeps adding lines without reaching the end."""
    parser = _SelfFeedingParser("main.co", "import core\n")

    with pytest.raises(ColangParsingError, match="kept adding lines"):
        parser.parse()


@pytest.mark.parametrize(
    "content",
    [
        'send StartUtteranceBotAction(script="hi")\n',
        "match UtteranceUserAction.Finished()\n",
        "$x = 1\n",
        "pass\n",
        "while True\n  pass\n",
        "if True\n  pass\n",
    ],
    ids=["send", "match", "assignment", "pass", "while", "if"],
)
def test_v2_single_statement_outside_flow_raises_parsing_error(content):
    """A Colang 2.x file whose only statement sits outside a flow raises ColangParsingError at that line."""
    with pytest.raises(ColangParsingError, match="inside a flow") as exc_info:
        parse_colang_file("main.co", content=content, version="2.x")

    assert exc_info.value.line == 1


@pytest.mark.parametrize(
    ("content", "line"),
    [
        ("flow a\n  pass\n$x = 1\n", 3),
        ("$x = 1\nflow a\n  pass\n", 1),
        ("$x = 1\n$x = 2\n", 1),
        ('flow a\n  bot say "hi"\nbot say "bye"\n', 3),
        ("flow a\n  ...\n\nflow b\n  ...\n$x = 1\n", 6),
    ],
    ids=["after-flow", "before-flow", "without-flow", "dedented-flow-line", "after-ellipsis"],
)
def test_v2_statement_next_to_other_statements_raises_parsing_error(content, line):
    """A Colang 2.x statement outside a flow raises ColangParsingError at its line when the file holds more statements."""
    with pytest.raises(ColangParsingError, match="inside a flow") as exc_info:
        parse_colang_file("main.co", content=content, version="2.x")

    assert exc_info.value.line == line


@pytest.mark.parametrize(
    "content",
    [
        "flow earlier\n  ...\n\nflow actual\n  $x = = 1\n",
        "flow earlier\n  ...\n\nflow actual\n  $x = ` 1\n",
    ],
    ids=["unexpected-token", "unexpected-character"],
)
def test_v2_syntax_error_after_ellipsis_reports_its_line_in_the_content(content):
    """A Colang 2.x syntax error after a `...` line reports the line and column it has in the content, not after expansion."""
    with pytest.raises(ColangParsingError) as exc_info:
        parse_colang_file("main.co", content=content, version="2.x")

    assert (exc_info.value.line, exc_info.value.column) == (5, 8)
    assert re.search(r"\bline 5\b", str(exc_info.value))


@pytest.mark.parametrize(
    ("expanded_line_number", "line_number"),
    [(1, 1), (2, 2), (9, 2), (10, 3), (12, 5), (13, 6), (99, 99)],
    ids=[
        "before-ellipsis",
        "ellipsis-first-line",
        "ellipsis-last-line",
        "after-ellipsis",
        "error-line",
        "last-line",
        "past-the-end",
    ],
)
def test_v2_expanded_line_number_maps_to_its_line_in_the_content(expanded_line_number, line_number):
    """A line of the `...`-expanded content maps to the content line it came from, and a line past the end stays unchanged."""
    content = "flow earlier\n  ...\n\nflow actual\n  $x = = 1\n"

    assert V2ColangParser._original_line_number(content, expanded_line_number) == line_number


def test_v2_docstring_comments_and_imports_load_next_to_flows():
    """A Colang 2.x docstring, comments, blank lines and imports load next to a flow."""
    content = '"""Rails for a test."""\n\nimport core\n\n# A comment.\nflow a\n  pass\n'

    result = parse_colang_file("main.co", content=content, version="2.x")

    assert [flow.name for flow in result["flows"]] == ["a"]
    assert result["import_paths"] == ["core"]


def test_v2_single_import_is_recorded():
    """A Colang 2.x file holding only an import records the import path."""
    result = parse_colang_file("main.co", content="import core\n", version="2.x")

    assert result == {"flows": [], "import_paths": ["core"]}


@entry_points
@pytest.mark.parametrize(
    ("colang_content", "yaml_content", "line", "line_text"),
    [
        ("define flow f\n  set $x\n", None, 2, "  set $x"),
        ('define user hi\n  "hi"\nimport\n', None, 3, "import"),
        ("define flow f\n", None, 1, "define flow f"),
        ("flow main\n  $x = = 1\n", V2_YAML, 2, "  $x = = 1"),
        ("flow earlier\n  ...\n\nflow actual\n  $x = = 1\n", V2_YAML, 5, "  $x = = 1"),
    ],
    ids=["v1-flow-element", "v1-import", "v1-define-without-body", "v2-syntax", "v2-syntax-after-ellipsis"],
)
@pytest.mark.usefixtures("parser_step_budget")
def test_malformed_colang_raises_parsing_error_quoting_the_line(load, colang_content, yaml_content, line, line_text):
    """Both config entry points raise ColangParsingError that carries and quotes the offending line."""
    with pytest.raises(ColangParsingError) as exc_info:
        load(colang_content, yaml_content)

    assert exc_info.value.line == line
    message = str(exc_info.value)
    assert f"\n{line_text}\n" in message
    assert "Unsupported colang version" not in message


@entry_points
def test_unsupported_colang_version_raises_parsing_error(load):
    """Both config entry points report an unsupported Colang version as a ColangParsingError naming the file."""
    with pytest.raises(ColangParsingError, match="Unsupported colang version 3.0") as exc_info:
        load("define flow f\n  bot say hi\n", 'colang_version: "3.0"\n')

    assert Path(exc_info.value.filename).name == "main.co"


def test_yaml_flow_with_malformed_element_raises_parsing_error():
    """A malformed element in a YAML-defined flow raises ColangParsingError naming the flow."""
    yaml_content = "flows:\n  - id: greeting\n    elements:\n      - bot: express greeting(a=b)\n"

    with pytest.raises(ColangParsingError, match="flow 'greeting'"):
        RailsConfig.from_content(yaml_content=yaml_content)
