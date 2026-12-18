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

import logging
import os
import re
import textwrap
from typing import Any, List, Optional, Tuple

import yaml
from lark.exceptions import UnexpectedInput

from nemoguardrails.colang.v2_x.lang.colang_ast import Flow, Import
from nemoguardrails.colang.v2_x.lang.grammar.load import load_lark_parser
from nemoguardrails.colang.v2_x.lang.transformer import ColangTransformer
from nemoguardrails.colang.v2_x.runtime.errors import ColangParsingError
from nemoguardrails.utils import CustomDumper

log = logging.getLogger(__name__)


class ColangParser:
    """Colang 2.x parser class"""

    def __init__(self, include_source_mapping: bool = False):
        self.include_source_mapping = include_source_mapping
        self.grammar_path = os.path.join(os.path.dirname(__file__), "grammar", "colang.lark")

        # Initialize the Lark Parser
        self._lark_parser = load_lark_parser(self.grammar_path)

    def get_parsing_tree(self, content: str) -> dict:
        """Helper to get only the parsing tree.

        Args:
            content: The Colang content.

        Returns:
            An instance of a parsing tree as returned by Lark.
        """
        # NOTE: dealing with EOF is a bit tricky in Lark; the easiest solution
        # to avoid some issues arising from that is to append a new line at the end
        return self._lark_parser.parse(content + "\n")

    def declared_flow_name(self, content: str) -> Optional[str]:
        """Returns the name of the first flow declared at the start of a line outside strings and comments, or None."""
        code = self._quoted_text_pattern().sub(lambda quoted: re.sub(r"[^\n]", " ", quoted.group()), content)
        for declaration in re.finditer(r"^[ \t]*flow (.+)$", code, re.MULTILINE):
            flow_name = content[declaration.start(1) : declaration.end(1)].strip()
            if flow_name:
                return flow_name

        return None

    def _quoted_text_pattern(self) -> "re.Pattern[str]":
        """Matches the grammar's strings and comments, and an unterminated docstring up to the end of the content."""
        terminals = [
            self._lark_parser.get_terminal(name).pattern.to_regexp() for name in ("LONG_STRING", "STRING", "COMMENT")
        ]
        return re.compile("|".join([*terminals, r'"""[\s\S]*', r"'''[\s\S]*"]))

    @staticmethod
    def _apply_pre_parsing_expansions(content: str):
        """Applies a set of expansions even before starting the parsing.

        Currently, only the "..." is expanded.
        """
        return "\n".join(ColangParser._expand_lines(content))

    @staticmethod
    def _expand_lines(content: str) -> List[str]:
        """Expands each line of the content; an expanded line can span several lines."""
        lines = content.split("\n")

        in_docstring = False
        for i in range(len(lines)):
            line = lines[i]
            if (
                not in_docstring
                and line.strip().startswith('"""')
                and line.strip().endswith('"""')
                and line.strip() != '"""'
            ):
                pass
            elif not in_docstring and line.strip().startswith('"""'):
                in_docstring = True
            elif in_docstring and line.strip().endswith('"""'):
                in_docstring = False
            elif in_docstring:
                pass
            else:
                # We make sure to capture the correct indentation level and use that.
                lines[i] = re.sub(
                    r"^( +)\.\.\.",
                    textwrap.dedent(
                        r"""
                        \1$flow_info = await GenerateFlowAction(flow_id=$self.flow_id)
                        \1await AddFlowsAction(config=$flow_info['body'])
                        \1$instance_uid = uid()
                        \1send StartFlow(flow_id=$flow_info['name'], flow_instance_uid=$instance_uid, context=$self.context)
                        \1match FlowStarted(flow_instance_uid=$instance_uid)
                        \1match FlowFinished(flow_instance_uid=$instance_uid)
                        """
                    ),
                    line,
                )

        return lines

    @staticmethod
    def _original_line_number(content: str, expanded_line_number: int) -> int:
        """Maps a line number in the expanded content back to the line of the content it came from."""
        last_line_number = 0
        for line_number, expanded_line in enumerate(ColangParser._expand_lines(content), start=1):
            last_line_number += expanded_line.count("\n") + 1
            if expanded_line_number <= last_line_number:
                return line_number
        return expanded_line_number

    def parse_content(self, content: str, print_tokens: bool = False, print_parsing_tree: bool = False) -> dict:
        """Parse the provided content and create element structure."""
        expanded_content = self._apply_pre_parsing_expansions(content)
        if print_tokens:
            tokens = list(self._lark_parser.lex(expanded_content))
            for token in tokens:
                print(token.__repr__())

        try:
            tree = self.get_parsing_tree(expanded_content)
        except UnexpectedInput as ex:
            # Lark builds the error message from `line`, so updating it fixes the message too.
            if isinstance(ex.line, int) and ex.line >= 1:
                ex.line = self._original_line_number(content, ex.line)
            raise

        if print_parsing_tree:
            print(tree.pretty())

        exclude_flows_from_llm = self._contains_exclude_from_llm_tag(content)

        transformer = ColangTransformer(
            source=expanded_content,
            include_source_mapping=self.include_source_mapping,
        )
        data = transformer.transform(tree)

        result: dict = {"flows": []}

        for statement, node in self._top_level_statements(data, tree):
            if isinstance(statement, Flow):
                statement.file_info["exclude_from_llm"] = exclude_flows_from_llm
                result["flows"].append(statement)
            elif isinstance(statement, Import):
                result.setdefault("import_paths", []).append(self._get_import_path(statement))
            elif statement["_type"] not in ("stmt", "doc_string_stmt"):
                line = getattr(node.meta, "line", None)
                raise ColangParsingError(
                    "Colang 2.x statements must be placed inside a flow.",
                    line=self._original_line_number(content, line) if line else None,
                    column=getattr(node.meta, "column", None),
                )

        return result

    @staticmethod
    def _top_level_statements(data: Any, tree: Any) -> List[Tuple[Any, Any]]:
        """Pairs each top-level statement with its parse tree node, which holds its location."""
        # A file with a single statement parses to that statement, not to a sequence.
        if isinstance(data, dict) and data["_type"] in ("start", "suite"):
            return list(zip(data["elements"], tree.children))
        return [(data, tree)]

    @staticmethod
    def _get_import_path(import_el: Import) -> str:
        """Returns the path of an import, translating a package name into a path."""
        if import_el.path:
            return import_el.path

        return os.path.join(*import_el.package.split("."))

    def _contains_exclude_from_llm_tag(self, content: str) -> bool:
        pattern = r"^# meta: exclude from llm"
        return bool(re.search(pattern, content, re.MULTILINE))


def parse_colang_file(filename: str, content: str, include_source_mapping: bool = True) -> dict:
    """Parse the content of a .co."""

    colang_parser = ColangParser(include_source_mapping=include_source_mapping)
    result = colang_parser.parse_content(content, print_tokens=False)

    for flow in result["flows"]:
        flow["file_info"]["name"] = filename

    data = {
        "flows": result["flows"],
        "import_paths": result.get("import_paths", []),
    }

    return data


def main() -> None:
    paths = [
        "../../../../tests/colang/parser/v2_x/inputs/test6.co",
    ]

    filenames = []
    for path in paths:
        if os.path.isdir(path):
            for root, dirs, files in os.walk(path):
                for filename in files:
                    if filename.endswith(".co"):
                        filenames.append(os.path.join(root, filename))
        else:
            filenames.append(path)

    colang_parser = ColangParser()

    for filename in filenames:
        log.info("========================================")
        log.info(f"{filename}")
        log.info("========================================")
        with open(filename, "r") as file:
            content = file.read()

        tree = colang_parser.get_parsing_tree(content)
        log.info(tree.pretty())

        data = colang_parser.parse_content(content)
        print(yaml.dump(data, sort_keys=False, Dumper=CustomDumper, width=1000))


if __name__ == "__main__":
    main()
