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
from typing import Dict, List, Optional, Tuple

from nemoguardrails.manifests.config_schema import (
    Field,
    PrivateAttr,
    RailConfigBaseModel,
    RailConfigSpec,
    model_validator,
    rail_field,
)

# Ordered from more specific prefixes to more general formats so overlapping
# matches prefer the exact provider type (e.g. anthropic_api_key before openai_api_key).
BUILTIN_SECRET_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (
        "private_key",
        r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----",
    ),
    ("aws_access_key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("github_token", r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,255}\b|\bgithub_pat_[A-Za-z0-9_]{22,255}\b"),
    ("anthropic_api_key", r"\bsk-ant-[A-Za-z0-9_-]{20,200}\b"),
    ("openai_api_key", r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,200}\b"),
    ("google_api_key", r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ("slack_token", r"\bxox[baprs]-[0-9A-Za-z-]{10,200}\b"),
    ("stripe_key", r"\b(?:sk|rk)_(?:live|test)_[0-9a-zA-Z]{24,99}\b"),
    ("jwt", r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ("bearer_token", r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}=*"),
    (
        "basic_auth_url",
        r"\b(?:https?|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s/@]+:[^@\s/]+@[^\s/]+",
    ),
)

BUILTIN_DETECTOR_NAMES: Tuple[str, ...] = tuple(name for name, _ in BUILTIN_SECRET_PATTERNS)
_BUILTIN_PATTERN_MAP: Dict[str, str] = dict(BUILTIN_SECRET_PATTERNS)


class SecretPattern(RailConfigBaseModel):
    """A custom secret-detection pattern."""

    name: str = Field(
        ...,
        min_length=1,
        description="Identifier for the secret type (used in metadata and redaction placeholders).",
    )
    pattern: str = Field(
        ...,
        min_length=1,
        description="Regular expression matching the secret.",
    )

    _compiled: Optional["re.Pattern[str]"] = PrivateAttr(default=None)

    @model_validator(mode="after")
    def compile_pattern(self) -> "SecretPattern":
        """Pre-compile the custom regex pattern at config load time."""
        try:
            compiled = re.compile(self.pattern)
        except re.error as e:
            raise ValueError(f"Invalid secret regex pattern for {self.name!r} ({self.pattern!r}): {e}") from e
        object.__setattr__(self, "_compiled", compiled)
        return self

    @property
    def compiled(self) -> "re.Pattern[str]":
        """Return the pre-compiled regex pattern."""
        assert self._compiled is not None
        return self._compiled


class SecretDetectionOptions(RailConfigBaseModel):
    """Configuration options for secret detection on a specific source."""

    detectors: List[str] = Field(
        default_factory=lambda: list(BUILTIN_DETECTOR_NAMES),
        description="Built-in secret detectors to run.",
    )
    custom_patterns: List[SecretPattern] = Field(
        default_factory=list,
        description="Additional user-defined regex patterns for secret detection.",
    )
    allowlist_patterns: List[str] = Field(
        default_factory=list,
        description="Regex patterns for known-safe placeholder or test values to ignore.",
    )
    redact_placeholder: str = Field(
        default="[REDACTED:{type}]",
        description="Replacement template used when masking secrets. Supports `{type}`.",
    )

    _compiled_detectors: List[Tuple[str, "re.Pattern[str]"]] = PrivateAttr(default_factory=list)
    _compiled_allowlist: List["re.Pattern[str]"] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def validate_and_compile(self) -> "SecretDetectionOptions":
        """Validate detector names and pre-compile built-in, custom, and allowlist patterns."""
        compiled_detectors: List[Tuple[str, "re.Pattern[str]"]] = []
        for name in self.detectors:
            raw = _BUILTIN_PATTERN_MAP.get(name)
            if raw is None:
                valid = ", ".join(BUILTIN_DETECTOR_NAMES)
                raise ValueError(f"Unknown secret detector {name!r}. Valid detectors: {valid}")
            compiled_detectors.append((name, re.compile(raw)))

        for custom in self.custom_patterns:
            compiled_detectors.append((custom.name, custom.compiled))

        compiled_allowlist: List["re.Pattern[str]"] = []
        for i, pattern in enumerate(self.allowlist_patterns):
            try:
                compiled_allowlist.append(re.compile(pattern))
            except re.error as e:
                raise ValueError(f"Invalid allowlist regex pattern at index {i} ({pattern!r}): {e}") from e

        object.__setattr__(self, "_compiled_detectors", compiled_detectors)
        object.__setattr__(self, "_compiled_allowlist", compiled_allowlist)
        return self

    @property
    def compiled_detectors(self) -> List[Tuple[str, "re.Pattern[str]"]]:
        """Return pre-compiled `(name, pattern)` pairs."""
        return self._compiled_detectors

    @property
    def compiled_allowlist(self) -> List["re.Pattern[str]"]:
        """Return pre-compiled allowlist regex patterns."""
        return self._compiled_allowlist


class SecretDetection(RailConfigBaseModel):
    """Configuration for built-in secret detection and masking."""

    input: SecretDetectionOptions = Field(
        default_factory=SecretDetectionOptions,
        description="Configuration for secret detection on user input.",
    )
    output: SecretDetectionOptions = Field(
        default_factory=SecretDetectionOptions,
        description="Configuration for secret detection on bot output.",
    )
    retrieval: SecretDetectionOptions = Field(
        default_factory=SecretDetectionOptions,
        description="Configuration for secret detection on retrieved relevant chunks.",
    )
    tool_call: Dict[str, SecretDetectionOptions] = Field(
        default_factory=dict,
        description="Per-tool secret detection options for tool call arguments, keyed by tool name.",
    )
    tool_result: Dict[str, SecretDetectionOptions] = Field(
        default_factory=dict,
        description="Per-tool secret detection options for tool result content, keyed by tool name.",
    )


def build_config_spec() -> RailConfigSpec:
    return RailConfigSpec(
        annotation=Optional[SecretDetection],
        field_info=rail_field(
            default_factory=SecretDetection,
            description="Configuration for built-in secret detection and masking.",
        ),
        exports={
            "SecretDetection": SecretDetection,
            "SecretDetectionOptions": SecretDetectionOptions,
            "SecretPattern": SecretPattern,
        },
    )
