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


class AttributeDict(dict):
    """Simple utility to allow accessing dict members as attributes."""

    def __getattr__(self, attr):
        val = self.get(attr, None)
        if isinstance(val, dict):
            return AttributeDict(val)
        elif isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict):
            return [AttributeDict(x) for x in val]
        else:
            return val

    def __setattr__(self, attr, value):
        self[attr] = value


# A backslash escapes any next character, as in Python, so `"C:\\"` and `"""say \""""` end where Python ends them.
STRING_LITERAL_PATTERN = r'("""|\'\'\')((?:\\[\s\S]|(?!\1)[^\\])*?)\1|("|\')((?:\\[\s\S]|(?!\3)[^\\\n])*?)\3'

_STRING_LITERAL_ESCAPES = {
    **{code: f"\\x{code:02x}" for code in range(0x20)},
    **{code: f"\\u{code:04x}" for code in range(0xD800, 0xE000)},
    ord("\n"): "\\n",
    ord("\t"): "\\t",
    ord("\r"): "\\r",
    ord("\\"): "\\\\",
    ord('"'): '\\"',
    ord("'"): "\\'",
    # eval_expression collapses `{{` and rewrites `$name` after splicing; hex escapes keep values out of both.
    ord("{"): "\\x7b",
    ord("}"): "\\x7d",
    ord("$"): "\\x24",
}


def escape_special_string_characters(string: str) -> str:
    """Escape a value so that, spliced into any Colang string literal, it evaluates back to itself."""
    return string.translate(_STRING_LITERAL_ESCAPES)
