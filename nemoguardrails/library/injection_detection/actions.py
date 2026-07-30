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

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TypedDict, Union

yara = None
try:
    import yara
except ImportError:
    pass

from nemoguardrails import RailsConfig  # noqa: E402
from nemoguardrails.actions import action  # noqa: E402
from nemoguardrails.actions.rail_outcome import RailOutcome, TransformTarget  # noqa: E402
from nemoguardrails.library.injection_detection.yara_config import ActionOptions, Rules  # noqa: E402

YARA_DIR = Path(__file__).resolve().parent.joinpath("yara_rules")

log = logging.getLogger(__name__)


class InjectionDetectionResult(TypedDict):
    is_injection: bool
    text: str
    detections: List[str]


def _injection_detection_outcome(
    result: InjectionDetectionResult,
    action_option: str,
    original_text: str,
) -> RailOutcome:
    """Block rejected or unremovable detections, and expose completed rewrites."""
    # the checked text is deliberately excluded: outcome metadata reaches
    # processing logs and tracing exporters
    metadata = {
        "is_injection": result["is_injection"],
        "detections": result["detections"],
        "action": action_option,
    }
    if result["is_injection"] and (
        action_option == "reject" or (action_option == "omit" and result["text"] == original_text)
    ):
        return RailOutcome.block(metadata=metadata)
    if result["text"] != original_text:
        return RailOutcome.transform([(TransformTarget.BOT_MESSAGE, result["text"])], metadata=metadata)
    return RailOutcome.allow(metadata=metadata)


def _check_yara_available():
    if yara is None:
        raise ImportError(
            "The yara module is required for injection detection. Please install it using: pip install yara-python"
        )


def _validate_injection_config(config: RailsConfig) -> None:
    """
    Validates the injection detection configuration.

    Args:
        config (RailsConfig): The Rails configuration object containing injection detection settings.

    Raises:
        ValueError: If the configuration is missing or invalid.
        FileNotFoundError: If the provided `yara_path` is not a directory.
    """
    command_injection_config = config.rails.config.injection_detection

    if command_injection_config is None:
        msg = "Injection detection configuration is missing in the provided RailsConfig."
        log.error(msg)
        raise ValueError(msg)

    # Validate action option
    action_option = command_injection_config.action
    if action_option not in ActionOptions:
        msg = "Expected 'reject', 'omit', or 'sanitize' action in injection config but got %s" % action_option
        log.error(msg)
        raise ValueError(msg)

    # Validate yara_path if no yara_rules provided
    if not command_injection_config.yara_rules:
        yara_path = command_injection_config.yara_path
        if yara_path and isinstance(yara_path, str):
            yara_path = Path(yara_path)
            if not yara_path.exists() or not yara_path.is_dir():
                msg = "Provided `yara_path` value in injection config %s is not a directory." % yara_path
                log.error(msg)
                raise FileNotFoundError(msg)
        elif yara_path and not isinstance(yara_path, str):
            msg = "Expected a string value for `yara_path` but got %r instead." % type(yara_path)
            log.error(msg)
            raise ValueError(msg)


def _extract_injection_config(
    config: RailsConfig,
) -> Tuple[str, Path, Tuple[str], Optional[Dict[str, str]]]:
    """
    Extracts and processes the injection detection configuration values.

    Args:
        config (RailsConfig): The Rails configuration object containing injection detection settings.

    Returns:
        Tuple[str, Path, Tuple[str], Optional[Dict[str, str]]]: A tuple containing the action option,
        the YARA path, the injection rules, and optional yara_rules dictionary.

    Raises:
        ValueError: If the injection rules contain invalid elements.
    """
    command_injection_config = config.rails.config.injection_detection
    yara_rules = command_injection_config.yara_rules

    # Set yara_path
    if yara_rules:
        # we'll use this for validation only
        yara_path = YARA_DIR
    else:
        yara_path = command_injection_config.yara_path or YARA_DIR
        if isinstance(yara_path, str):
            yara_path = Path(yara_path)

    injection_rules = tuple(command_injection_config.injections)

    # only validate rule names against available rules if using yara_path
    if not yara_rules and not set(injection_rules) <= Rules:
        if not all([yara_path.joinpath(f"{module_name}.yara").is_file() for module_name in injection_rules]):
            default_rule_names = ", ".join([member.value for member in Rules])
            msg = (
                "Provided set of `injections` in injection config %r contains elements not in available rules. "
                "Provided rules are in %r."
            ) % (injection_rules, default_rule_names)
            log.error(msg)
            raise ValueError(msg)

    return command_injection_config.action, yara_path, injection_rules, yara_rules


def _load_rules(
    yara_path: Path, rule_names: Tuple, yara_rules: Optional[Dict[str, str]] = None
) -> Union["yara.Rules", None]:
    """
    Loads and compiles YARA rules from either file paths or direct rule strings.

    Args:
        yara_path (Path): The path to the directory containing YARA rule files.
        rule_names (Tuple): A tuple of YARA rule names to load.
        yara_rules (Optional[Dict[str, str]]): Dictionary mapping rule names to YARA rule strings.

    Returns:
        Union['yara.Rules', None]: The compiled YARA rules object if successful,
        or None if no rule names are provided.

    Raises:
        yara.SyntaxError: If there is a syntax error in the YARA rules.
        ImportError: If the yara module is not installed.
    """

    if len(rule_names) == 0:
        log.warning("Injection config was provided but no modules were specified. Returning None.")
        return None

    try:
        if yara_rules:
            rules_source = {name: rule for name, rule in yara_rules.items() if name in rule_names}
            rules = yara.compile(sources={rule_name: rules_source[rule_name] for rule_name in rule_names})
        else:
            rules_to_load = {rule_name: str(yara_path.joinpath(f"{rule_name}.yara")) for rule_name in rule_names}
            rules = yara.compile(filepaths=rules_to_load)
    except yara.SyntaxError as e:
        msg = f"Failed to initialize injection detection due to configuration or YARA rule error: YARA compilation failed: {e}"
        log.error(msg)
        raise ValueError(msg) from e
    return rules


def _omit_injection(text: str, matches: list["yara.Match"]) -> Tuple[bool, str]:
    """
    Remove the union of matched byte ranges from the original UTF-8 text.

    Note:
        This method may not be completely effective and could still result in
        malicious activity.
        The caller must re-scan the result because deletion can assemble new
        injection patterns. Offsets and full match lengths remain usable even
        when YARA truncates the returned match data or decodes it with XOR.

    Args:
        text (str): The text to check for command injection.
        matches (list['yara.Match']): A list of YARA rule matches.

    Returns:
        Tuple[bool, str]: A tuple containing:
            - bool: True if matches were provided, False otherwise.
            - str: The text with all matched byte ranges removed.

    Raises:
        AttributeError: If a match is missing its range information.
        TypeError: If range information has unusable types.
        ValueError: If any match has no removable ranges, a range is invalid,
                    or the result is not valid UTF-8.
    """

    if not matches:
        return False, text

    data = text.encode("utf-8")
    ranges = []
    for match in matches:
        if not match.strings:
            raise ValueError("Injection match has no removable ranges.")
        for match_string in match.strings:
            if not match_string.instances:
                raise ValueError("Injection string match has no removable ranges.")
            ranges.extend(
                (instance.offset, instance.offset + instance.matched_length) for instance in match_string.instances
            )

    parts = []
    cursor = 0
    for start, end in sorted(ranges):
        if not 0 <= start < end <= len(data):
            raise ValueError("Injection match has an invalid byte range.")
        if start > cursor:
            parts.append(data[cursor:start])
        cursor = max(cursor, end)
    parts.append(data[cursor:])
    return True, b"".join(parts).decode("utf-8")


def _sanitize_injection(text: str, matches: list["yara.Match"]) -> Tuple[bool, str]:
    """
    Attempts to sanitize the offending injection attempts in the provided text.
    This is done by 'de-fanging' the offending content, transforming it into a state that will not execute
    downstream commands.

    Note:
        This method may not be completely effective and could still result in
        malicious activity. Sanitizing malicious input instead of rejecting or
        omitting it is inherently risky and generally not recommended.

    Args:
        text (str): The text to check for command injection.
        matches (list['yara.Match']): A list of YARA rule matches.

    Returns:
        Tuple[bool, str]: A tuple containing:
            - bool: True if injection was detected, False otherwise.
            - str: The sanitized text, or original text depending on sanitization outcome.
                   Currently, this function will always raise NotImplementedError.

    Raises:
        NotImplementedError: If the sanitization logic is not implemented.
        ImportError: If the yara module is not installed.
    """
    raise NotImplementedError("Injection sanitization is not yet implemented. Please use 'reject' or 'omit'")
    # Hypothetical logic if implemented, to match existing behavior in injection_detection:
    # sanitized_text_attempt = "..." # result of sanitization
    # if sanitized_text_attempt != text:
    #     return True, text  # Original text returned, marked as injection detected
    # else:
    #     return False, sanitized_text_attempt


def _reject_injection(text: str, rules: "yara.Rules") -> Tuple[bool, List[str]]:
    """
    Detects whether the provided text contains potential injection attempts.

    This function is recommended as an output or execution guardrail. It loads
    all relevant YARA rules and compiles them according to the provided configuration.

    Args:
        text (str): The text to check for command injection.
        rules ('yara.Rules'): The loaded YARA rules.

    Returns:
        Tuple[bool, List[str]]: A tuple containing:
            - bool: True if attempted exploitation is detected, False otherwise.
            - List[str]: List of matched rule names.

    Raises:
        ValueError: If the `action` parameter in the configuration is invalid.
        ImportError: If the yara module is not installed.
    """

    if rules is None:
        log.warning(
            "reject_injection guardrail was invoked but no rules were specified in the InjectionDetection config."
        )
        return False, []
    matches = rules.match(data=text)
    if matches:
        matched_rules = [match_name.rule for match_name in matches]
        log.info(f"Input matched on rule {', '.join(matched_rules)}.")
        return True, matched_rules
    else:
        return False, []


@action()
async def injection_detection(text: str, config: RailsConfig) -> RailOutcome:
    """
    Detects and mitigates potential injection attempts in the provided text.

    Depending on the configuration, this function can omit or sanitize the detected
    injection attempts. If the action is set to "reject", it delegates to the
    `reject_injection` function.

    Args:
        text (str): The text to check for command injection.

        config (RailsConfig): The Rails configuration object containing injection detection settings.

    Returns:
        RailOutcome with InjectionDetectionResult fields in metadata:
            - is_injection (bool): Whether an injection was detected. True if any injection is detected,
                            False if no injection is detected.
            - text (str): The sanitized or original text
            - detections (List[str]): List of matched rule names if any injection is detected

    Raises:
        ValueError: If the `action` parameter in the configuration is invalid.
        NotImplementedError: If an unsupported action is encountered.
        ImportError: If the yara module is not installed.
    """
    _check_yara_available()

    _validate_injection_config(config)

    action_option, yara_path, rule_names, yara_rules = _extract_injection_config(config)

    rules = _load_rules(yara_path, rule_names, yara_rules)

    if rules is None:
        log.warning(
            "injection detection guardrail was invoked but no rules were specified in the InjectionDetection config."
        )
        return _injection_detection_outcome(
            InjectionDetectionResult(is_injection=False, text=text, detections=[]),
            action_option,
            text,
        )

    if action_option == "reject":
        is_injection, detected_rules = _reject_injection(text, rules)
        return _injection_detection_outcome(
            InjectionDetectionResult(is_injection=is_injection, text=text, detections=detected_rules),
            action_option,
            text,
        )
    else:
        matches = rules.match(data=text)
        if matches:
            detected_rules_list = [match_name.rule for match_name in matches]
            log.info(f"Input matched on rule {', '.join(detected_rules_list)}.")

            if action_option == "omit":
                result_text = text
                try:
                    _, candidate_text = _omit_injection(text, matches)
                    remaining_matches = rules.match(data=candidate_text)
                except (AttributeError, TypeError, ValueError, yara.Error):
                    log.warning("Injection omission or validation failed; blocking output.")
                else:
                    if remaining_matches:
                        log.warning("Injection omission left matching content; blocking output.")
                        detected_rules_list = list(
                            dict.fromkeys(detected_rules_list + [match.rule for match in remaining_matches])
                        )
                    else:
                        result_text = candidate_text
                return _injection_detection_outcome(
                    InjectionDetectionResult(
                        is_injection=True,
                        text=result_text,
                        detections=detected_rules_list,
                    ),
                    action_option,
                    text,
                )
            elif action_option == "sanitize":
                # _sanitize_injection will raise NotImplementedError before returning a tuple.
                # the assignment below is for structural consistency if it were implemented.
                is_injection, result_text = _sanitize_injection(text, matches)
                return _injection_detection_outcome(
                    InjectionDetectionResult(
                        is_injection=is_injection,
                        text=result_text,
                        detections=detected_rules_list,
                    ),
                    action_option,
                    text,
                )
            else:
                raise NotImplementedError(
                    f"Expected `action` parameter to be 'reject', 'omit', or 'sanitize' but got {action_option} instead."
                )
        # no matches found
        else:
            return _injection_detection_outcome(
                InjectionDetectionResult(is_injection=False, text=text, detections=[]),
                action_option,
                text,
            )
