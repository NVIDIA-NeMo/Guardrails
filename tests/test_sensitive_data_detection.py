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

# We detect if the environment is set up correct for SDD (presidio + downloaded spacy model)
# uv sync --locked --extra sdd
# python -m spacy download en_core_web_lg

import copy

import pytest

from nemoguardrails import RailsConfig
from nemoguardrails.actions import action
from nemoguardrails.actions.actions import ActionResult
from nemoguardrails.imports import check_optional_dependency
from tests.utils import TestChat

SDD_SETUP_PRESENT = (
    check_optional_dependency("presidio_analyzer")
    and check_optional_dependency("presidio_anonymizer")
    and check_optional_dependency("spacy")
    and check_optional_dependency("en_core_web_lg")
)


@pytest.mark.skipif(not SDD_SETUP_PRESENT, reason="Sensitive Data Detection setup is not present.")
@pytest.mark.unit
def test_masking_input_per_value():
    """per_value tells two people apart, end to end through the rail."""
    config = RailsConfig.from_content(
        yaml_content="""
            models: []
            rails:
              config:
                sensitive_data_detection:
                  input:
                    entities:
                      - PERSON
                    masking_strategy: per_value
              input:
                flows:
                  - mask sensitive data on input
                  - check user message
        """,
        colang_content="""
            define flow check user message
              execute check_user_message(user_message=$user_message)
        """,
    )

    chat = TestChat(config, llm_completions=["Noted."])

    @action()
    def check_user_message(user_message):
        assert user_message == "<PERSON_1> emailed <PERSON_2>, and <PERSON_1> replied"

    chat.app.register_action(check_user_message)

    chat >> "John Smith emailed Mike Mikelson, and John Smith replied"
    chat << "Noted."


@pytest.mark.skipif(not SDD_SETUP_PRESENT, reason="Sensitive Data Detection setup is not present.")
@pytest.mark.unit
def test_masking_input_output():
    config = RailsConfig.from_content(
        yaml_content="""
            models: []
            rails:
              config:
                sensitive_data_detection:
                  recognizers:
                    - name: "Titles recognizer"
                      supported_language: "en"
                      supported_entity: "TITLE"
                      deny_list:
                        - Mr.
                        - Mrs.
                        - Ms.
                        - Miss
                        - Dr.
                        - Prof.
                  input:
                    entities:
                      - PERSON
                      - TITLE
                  output:
                    entities:
                      - PERSON
              input:
                flows:
                  - mask sensitive data on input
                  - check user message
              output:
                flows:
                  - mask sensitive data on output
        """,
        colang_content="""
            define flow check user message
              execute check_user_message(user_message=$user_message)
        """,
    )

    chat = TestChat(config, llm_completions=["Hello there! My name is Michael!"])

    @action()
    def check_user_message(user_message):
        assert user_message == "Hi! I am <TITLE> <PERSON>!"

    chat.app.register_action(check_user_message)

    chat >> "Hi! I am Mr. John!"
    chat << "Hello there! My name is <PERSON>!"


@pytest.mark.skipif(not SDD_SETUP_PRESENT, reason="Sensitive Data Detection setup is not present.")
@pytest.mark.unit
def test_detection_input_output():
    config = RailsConfig.from_content(
        yaml_content="""
            models: []
            rails:
              config:
                sensitive_data_detection:
                  input:
                    entities:
                      - PERSON
                  output:
                    entities:
                      - PERSON
              input:
                flows:
                  - detect sensitive data on input
              output:
                flows:
                  - detect sensitive data on output
        """,
        colang_content="""
            define user express greeting
              "hi"

            define flow
              user express greeting
              bot express greeting

            define bot inform answer unknown
              "I can't answer that."
        """,
    )

    chat = TestChat(
        config,
        llm_completions=["  express greeting", '  "Hi! My name is John as well."'],
    )

    # This will trigger the input rail
    chat >> "Hi! I am Mr. John!"
    chat << "I can't answer that."

    # This will trigger only the output one
    chat >> "Hi!"
    chat << "I can't answer that."


@pytest.mark.skipif(not SDD_SETUP_PRESENT, reason="Sensitive Data Detection setup is not present.")
@pytest.mark.unit
def test_masking_retrieval():
    config = RailsConfig.from_content(
        yaml_content="""
            models: []
            rails:
              config:
                sensitive_data_detection:
                  retrieval:
                    entities:
                      - PERSON
                      - TITLE
              retrieval:
                flows:
                  - mask sensitive data on retrieval
                  - check relevant chunks
        """,
        colang_content="""
            define user express greeting
              "hi"

            define flow
              user express greeting
              bot express greeting

            define flow check relevant chunks
              execute check_relevant_chunks(relevant_chunks=$relevant_chunks)
        """,
    )

    chat = TestChat(
        config,
        llm_completions=["  express greeting", '  "Hello there!"'],
    )

    @action()
    def check_relevant_chunks(relevant_chunks: str):
        # This is where we check the masking has worked correctly.
        assert relevant_chunks == "The name of the user is <PERSON>."

    @action()
    def retrieve_relevant_chunks():
        context_updates = {"relevant_chunks": "The name of the user is John."}

        return ActionResult(
            return_value=context_updates["relevant_chunks"],
            context_updates=context_updates,
        )

    chat.app.register_action(check_relevant_chunks)
    chat.app.register_action(retrieve_relevant_chunks)

    chat >> "Hi!"
    chat << "Hello there!"


@pytest.mark.skipif(not SDD_SETUP_PRESENT, reason="Sensitive Data Detection setup is not present.")
@pytest.mark.unit
def test_score_threshold():
    config = RailsConfig.from_content(
        yaml_content="""
            models: []
            rails:
              config:
                sensitive_data_detection:

                  input:
                    score_threshold: 0.4
                    entities:
                      - PERSON
                  output:

                    score_threshold: 0.4
                    entities:
                      - PERSON
              input:
                flows:
                  - detect sensitive data on input
              output:
                flows:
                  - detect sensitive data on output
        """,
        colang_content="""
            define user express greeting
              "hi"

            define flow
              user express greeting
              bot express greeting

            define bot inform answer unknown
              "I can't answer that."
        """,
    )

    chat = TestChat(
        config,
        llm_completions=["  express greeting", '  "Hi! My name is John as well."'],
    )

    # This will trigger the input rail
    chat >> "Hi! I am Mr. John!"
    chat << "I can't answer that."

    # This will trigger only the output one
    chat >> "Hi!"
    chat << "I can't answer that."


@pytest.mark.skipif(not SDD_SETUP_PRESENT, reason="Sensitive Data Detection setup is not present.")
@pytest.mark.unit
def test_invalid_score_threshold(caplog):
    config = RailsConfig.from_content(
        yaml_content="""
            models: []
            rails:
              config:
                sensitive_data_detection:

                  input:
                    score_threshold: -0.4
                    entities:
                      - PERSON
                  output:

                    score_threshold: -0.4
                    entities:
                      - PERSON
              input:
                flows:
                  - detect sensitive data on input
              output:
                flows:
                  - detect sensitive data on output
        """,
        colang_content="""
            define user express greeting
              "hi"

            define flow
              user express greeting
              bot express greeting

            define bot inform answer unknown
              "I can't answer that."
        """,
    )

    chat = TestChat(
        config,
        llm_completions=["  express greeting", '  "Hi! My name is John as well."'],
    )

    rails = chat.app

    messages = [
        {"role": "user", "content": "Hi! I am Mr. John!"},
    ]

    _ = rails.generate(messages=messages)

    assert "score_threshold must be a float between 0 and 1 (inclusive)." in caplog.text


@pytest.mark.skipif(not SDD_SETUP_PRESENT, reason="Sensitive Data Detection setup is not present.")
@pytest.mark.unit
def test_invalid_score_threshold_chat_message():
    config = RailsConfig.from_content(
        yaml_content="""
            models: []
            rails:
              config:
                sensitive_data_detection:

                  input:
                    score_threshold: 50
                    entities:
                      - PERSON
                  output:

                    score_threshold: 200
                    entities:
                      - PERSON
              input:
                flows:
                  - detect sensitive data on input
              output:
                flows:
                  - detect sensitive data on output
        """,
        colang_content="""
            define user express greeting
              "hi"

            define flow
              user express greeting
              bot express greeting

            define bot inform answer unknown
              "I can't answer that."
        """,
    )

    chat = TestChat(
        config,
        llm_completions=["  express greeting", '  "Hi! My name is John as well."'],
    )

    # This will trigger the input rail
    chat >> "Hi! I am Mr. John!"
    chat << "I'm sorry, an internal error has occurred."


@pytest.mark.skipif(not SDD_SETUP_PRESENT, reason="Sensitive Data Detection setup is not present.")
@pytest.mark.unit
def test_high_score_threshold_disables_rails():
    config = RailsConfig.from_content(
        yaml_content="""
            models: []
            rails:
              config:
                sensitive_data_detection:

                  input:
                    score_threshold: 1.0
                    entities:
                      - PERSON
              input:
                flows:
                  - detect sensitive data on input
        """,
        colang_content="""
            define user express greeting
              "hi"

            define flow
              user express greeting
              bot express greeting

            define bot inform answer unknown
              "I can't answer that."
        """,
    )

    chat = TestChat(
        config,
        llm_completions=["  express greeting", '  "Hi! My name is John as well."'],
    )

    # This will trigger the input rail
    chat >> "Hi! I am Mr. John!"
    chat << "Hi! My name is John as well."


@pytest.mark.skipif(not SDD_SETUP_PRESENT, reason="Sensitive Data Detection setup is not present.")
@pytest.mark.unit
def test_ad_hoc_recognizers_preserves_config_on_repeated_calls():
    """Verify that custom recognizers are not mutated across repeated invocations (Issue #2391)."""
    from nemoguardrails.library.sensitive_data_detection.actions import (
        _get_ad_hoc_recognizers,
    )
    from nemoguardrails.library.sensitive_data_detection.rail_config import (
        SensitiveDataDetection,
    )

    sdd = SensitiveDataDetection(
        recognizers=[
            {
                "name": "Employee ID Recognizer",
                "supported_language": "en",
                "supported_entity": "EMPLOYEE_ID",
                "patterns": [
                    {
                        "name": "emp_regex",
                        "regex": "(?i)EMP-[0-9]{5}",
                        "score": 0.9,
                    }
                ],
            }
        ]
    )

    # Snapshot config before any invocation to detect any in-place mutation
    expected_config = copy.deepcopy(sdd.recognizers)

    # First invocation should create recognizers and preserve the entire config
    rec1 = _get_ad_hoc_recognizers(sdd)
    assert len(rec1) == 1
    assert sdd.recognizers == expected_config

    # Subsequent invocations should succeed without mutation
    rec2 = _get_ad_hoc_recognizers(sdd)
    assert len(rec2) == 1
    assert sdd.recognizers == expected_config

    rec3 = _get_ad_hoc_recognizers(sdd)
    assert len(rec3) == 1
    assert sdd.recognizers == expected_config

    # Verify that the recognizer created on subsequent calls functions properly
    results = rec2[0].analyze("id EMP-12345", entities=["EMPLOYEE_ID"])
    assert len(results) == 1
    assert results[0].entity_type == "EMPLOYEE_ID"
    assert results[0].score == 0.9
