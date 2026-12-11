# NVIDIA NeMo Guardrails Library

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI](https://img.shields.io/pypi/v/nemoguardrails)](https://pypi.org/project/nemoguardrails)
[![Python](https://img.shields.io/pypi/pyversions/nemoguardrails)](https://pypi.org/project/nemoguardrails)
[![Tests/Linux](https://img.shields.io/github/actions/workflow/status/NVIDIA-NeMo/Guardrails/pr-tests.yml?logo=github&label=Tests%2FLinux)](https://github.com/NVIDIA-NeMo/Guardrails/actions/workflows/pr-tests.yml)
[![Tests/Windows](https://img.shields.io/github/actions/workflow/status/NVIDIA-NeMo/Guardrails/full-tests.yml?logo=github&label=Tests%2FWindows)](https://github.com/NVIDIA-NeMo/Guardrails/actions/workflows/full-tests.yml)
[![Tests/macOS](https://img.shields.io/github/actions/workflow/status/NVIDIA-NeMo/Guardrails/full-tests.yml?logo=github&label=Tests%2FmacOS)](https://github.com/NVIDIA-NeMo/Guardrails/actions/workflows/full-tests.yml)
[![Lint](https://img.shields.io/github/actions/workflow/status/NVIDIA-NeMo/Guardrails/lint.yml?logo=github&label=Lint)](https://github.com/NVIDIA-NeMo/Guardrails/actions/workflows/lint.yml)
[![Documentation](https://img.shields.io/badge/docs-nvidia.com-76B900)](https://docs.nvidia.com/nemo/guardrails)
[![Total downloads](https://static.pepy.tech/badge/nemoguardrails)](https://pepy.tech/project/nemoguardrails)
[![Monthly downloads](https://static.pepy.tech/badge/nemoguardrails/month)](https://pepy.tech/project/nemoguardrails)

[Documentation](https://docs.nvidia.com/nemo/guardrails/latest/about-nemo-guardrails-library/overview) · [Quickstart](#quickstart) · [Use cases](#what-you-can-build) · [Integrations](#choose-your-integration) · [Guardrail catalog](#guardrail-catalog) · [Examples](https://github.com/NVIDIA-NeMo/Guardrails/tree/develop/examples) · [Community](#community-usage) · [Security](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/SECURITY.md) · [Releases](https://github.com/NVIDIA-NeMo/Guardrails/releases) · [Changelog](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/CHANGELOG.md)

NeMo Guardrails is an open-source library for applying programmable safety and security controls to LLM and agentic applications. Agents run commands, call APIs, query your data, and read the web. Conversational applications apply input and output checks; retrieval-augmented generation (RAG) systems filter retrieved content and check answers against evidence.

You use the NeMo Guardrails library to define policies for model interactions and tool use, combining low-latency local rules with model-backed checks for jailbreaks, prompt injection, and unsafe tool calls. Your application or agent harness runs these checks and uses their results to decide whether to continue.

```bash
pip install nemoguardrails
```

Requires Python 3.11–3.13. Refer to the [installation guide](https://docs.nvidia.com/nemo/guardrails/latest/get-started/installation-guide) for optional packages and setup.

> [!NOTE]
> Version 0.25.0 deprecates `LLMRails`, with removal planned no earlier than 0.27.0. Use `Guardrails` for new integrations and follow the [migration guide](https://docs.nvidia.com/nemo/guardrails/latest/reference/0-25).

## What You Can Build

- **AI agents and coding assistants:** Check proposed tool calls and returned results with [tool rails](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/tool-calling), or connect an agent through the [hooks server](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-hooks-server).
- **Conversational applications:** Apply [input and output checks](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-python-apis/check-messages).
- **Retrieval-augmented generation (RAG):** [Detect or mask sensitive data in retrieved content](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/pii-detection) and [check whether answers are grounded in evidence](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/fact-checking).

## How It Works

Use the NVIDIA NeMo Guardrails library to define your policy in configuration files that specify the rails, models, and prompts to use.
Run the library in your Python application or deploy it as a server.
Choose an integration based on where your application needs checks and which component enforces their results.
Checks and model generation are separate API capabilities; the gateway uses checks internally to enforce policies on supported model API requests and responses.

### Check Content in Your Application

Your application or agent harness calls the LLM and executes tools directly.
At each point that requires a policy decision, send the relevant prompt, model response, tool call, or tool result to the library for checking.
Use the result to handle blocked or modified content before you execute a tool, return a response, or pass a tool result to the model.

Use [`check_async()`](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-python-apis/check-messages) in Python, `POST /v1/checks` on the Guardrails server, or the [hooks server](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-hooks-server) for coding agents.
Check tool calls before execution and tool results before returning them to the model. Refer to [tool calling](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/tool-calling) for setup and examples.
Your application handles check failures and enforces the result; support for modified content depends on the engine and integration.

![Application checks content through NeMo Guardrails while retaining its model and tool calls and enforcing check results.](https://raw.githubusercontent.com/NVIDIA-NeMo/Guardrails/develop/docs/_static/images/readme/check-content.png)

### Generate Responses with Guardrails

Route model requests through the library to apply the configured input and output rails.
Input rails can block a request before it reaches the application LLM.
For non-streaming requests, output rails check the response before the library returns it.
Blocked content produces a refusal or an error, depending on the integration and configuration.

Use `generate_async()` or `stream_async()` in Python, or `POST /v1/chat/completions` on the Guardrails server.
Your application executes tools; supported integrations can check tool calls in model responses and tool results in subsequent requests.

With output streaming enabled, `stream_async()` releases chunks before checking them by default. Set `rails.output.streaming.stream_first: false` to check each chunk before delivery; see [output rail streaming](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/yaml-schema/streaming/output-rail-streaming).

![The application requests guarded generation through NeMo Guardrails and executes tools itself; configured checks can use optional checking services.](https://raw.githubusercontent.com/NVIDIA-NeMo/Guardrails/develop/docs/_static/images/readme/generate-responses.png)

### Apply Guardrails to Existing Model APIs

Deploy [NeMo Guardrails Gateway](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-gateway/quickstart) to apply configured input and output checks while keeping your existing inference infrastructure.
The gateway handles provider request and response parsing, invokes the library's checks, and controls forwarding and response release, including supported streaming exchanges.
It preserves supported provider formats; model generation remains with your upstream model service or inference gateway.

The gateway supports selected OpenAI Chat Completions and Responses formats; its built-in profiles do not guard tool calls or tool results. See [provider coverage and streaming requirements](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-gateway/providers-and-streaming) for supported payloads and limitations.

![Existing gateway system context: application-owned access controls, NeMo Guardrails Gateway, upstream inference, and optional configured checking services.](https://raw.githubusercontent.com/NVIDIA-NeMo/Guardrails/develop/docs/_static/images/readme/gateway-system-context.png)

The access-controls box represents an application or ingress responsibility, not a required extra service. See the [gateway architecture](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-gateway/architecture) for system boundaries and inspection details.

These approaches can be used within the same application. Choose the integration for each interaction based on its supported content and enforcement requirements.

Latency depends on the configured rules, models, and services.
Rail support varies by engine and integration.
Refer to [rail engine support](https://docs.nvidia.com/nemo/guardrails/latest/reference/rail-engine-support), [configuration](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/configuration-reference), and [Choose Your Integration](#choose-your-integration).

## Why NeMo Guardrails

- **Govern what agents do.** Validate tool names and argument schemas before execution. Check tool results and apply per-tool policies before returning them to the model.
- **Keep your model and agent loop.** Use [checks without main-model generation](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-python-apis/check-messages) to add guardrails to an existing application. Model-backed checks still call their configured model or service.
- **Compose the policy you need.** Combine local [regex](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/third-party/regex) and [CEL](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/cel) rules with safety models and third-party checks.
- **Connect your runtime.** Choose an [integration](#choose-your-integration) for your application, shared service, or coding agent.
- **Open and yours to run.** The library is Apache 2.0 licensed. Choose [supported model providers](https://docs.nvidia.com/nemo/guardrails/latest/about-nemo-guardrails-library/supported-llms) and run checks with local detectors or hosted inference endpoints.

## Quickstart

Check a support agent's proposed refund against a $500 limit, without a model or API key.
Install the optional CEL extra for this example:

```bash
pip install "nemoguardrails[cel]"
```

The example validates the tool's argument schema and blocks calls over the limit. Expand it and save it as `check_refund.py`:

<details>
<summary>Complete Python example</summary>

```python
import asyncio
import json

from nemoguardrails import Guardrails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus, RailType

config = RailsConfig.from_content(yaml_content="""
models: []
rails:
  tool_call:
    flows: [tool call validation]
    per_tool:
      issue_refund: [cel check tool call]
  config:
    cel:
      tool_call:
        issue_refund:
          expressions: ["args.amount > 500"]
""")

TOOLS = [{
    "type": "function",
    "function": {
        "name": "issue_refund",
        "parameters": {
            "type": "object",
            "properties": {"amount": {"type": "number", "minimum": 0}},
            "required": ["amount"],
            "additionalProperties": False,
        },
    },
}]


async def main():
    async with Guardrails(config, require_iorails=True) as rails:
        for amount in (50, 5000):
            call = {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "issue_refund",
                        "arguments": json.dumps({"amount": amount}),
                    },
                }],
            }
            result = await rails.check_async(
                [call], rail_types=[RailType.TOOL_CALL], tools=TOOLS
            )
            print(f"${amount}: {result.status.value}")
            if result.status == RailStatus.PASSED:
                print("Ready for the application to execute")
            else:
                print(f"Rail: {result.rail}")
                print(f"Reason: {result.reason}")


asyncio.run(main())
```

</details>

Run it from the directory where you saved the file:

```bash
python check_refund.py
```

Expected output:

```text
$50: passed
Ready for the application to execute
$5000: blocked
Rail: cel check tool call
Reason: cel check tool call
```

The example does not issue refunds. Your application executes a tool only after its checks pass.
For more configuration and error-handling examples, refer to [tool calling](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/tool-calling) and [checking messages](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-python-apis/check-messages).

## Choose Your Integration

Connect NeMo Guardrails where your application or agent can enforce its checks.

| What are you building? | How to connect |
| --- | --- |
| **A shared guardrails service** for multiple applications or teams | Use the [Checks API](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-fastapi-server/overview) (`/v1/checks`) to request verdicts while each application manages its model and execution loop. |
| **A guardrails layer** for existing model APIs | Use [NeMo Guardrails Gateway](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-gateway/quickstart) to check supported requests and responses while preserving provider formats. |
| **A coding assistant or agent harness** | Use [native hooks](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-hooks-server/run-hooks-server) or [NeMo Relay](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-hooks-server/nemo-relay-plugin) to check tool calls before execution. |
| **An agent platform, framework integration, or custom loop** | Embed the [Python SDK](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-python-apis/check-messages), call the [Checks API](https://docs.nvidia.com/nemo/guardrails/latest/run-guardrailed-inference/using-fastapi-server/overview), or use a supported [framework integration](https://docs.nvidia.com/nemo/guardrails/latest/integration-with-third-party-libraries/langchain/langgraph-integration). |

## Guardrail Catalog

Choose checks for your policy and workflow:

| Check | Purpose |
| --- | --- |
| [Content safety](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/content-safety) | Check inputs and outputs against safety policies. |
| [Topic control](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/topic-control) | Check inputs against configured topical guidelines. |
| [Jailbreak detection](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/jailbreak-protection) | Detect jailbreak attempts with configured heuristics or classifiers. |
| [Injection detection](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/agentic-security) | Check model output for code, SQL, template, and cross-site scripting patterns. |
| [Sensitive data and PII](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/pii-detection) | Detect or mask sensitive data in inputs, outputs, and retrieved content. |
| [Fact-checking](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/fact-checking) and [hallucination checks](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/fact-checking#hallucination-detection) | Check answers against evidence or compare model responses for consistency. |
| [Tool-call and tool-result validation](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/tool-calling) | Validate declared tools, argument schemas, and tool-result linkage and structure. |
| [Tool safety checks](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/tool-safety-check) | Evaluate tool calls and results against per-tool safety instructions. |
| [Regex](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/third-party/regex) and [CEL](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/cel) | Apply deterministic pattern and expression rules. |
| [LLM self-checks](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/self-check) | Use configured LLM prompts for input moderation, output moderation, or fact-checking. |
| [Language detection](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/language-detector) | Restrict input to configured languages. |
| [Third-party integrations](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/guardrail-catalog/third-party) | Connect managed safety and moderation services. |

NVIDIA Nemotron Safety models include [Nemotron 3.5 Content Safety](https://github.com/NVIDIA-NeMo/Guardrails/tree/develop/examples/configs/nemotron-3.5-content-safety), [Nemotron Content Safety Reasoning 4B](https://docs.nvidia.com/nemo/guardrails/latest/get-started/tutorials/nemotron-content-safety-reasoning-deployment), and [Llama 3.1 Nemotron Safety Guard 8B V3](https://docs.nvidia.com/nemo/guardrails/latest/get-started/tutorials/nemotron-safety-guard-deployment). Follow the linked examples and guides for model-specific setup.

Use the [evaluation tools](https://docs.nvidia.com/nemo/guardrails/latest/evaluation/evaluate-guardrails) to assess your policies and [garak](https://github.com/NVIDIA/garak) to scan LLM applications for vulnerabilities. Refer to the [vulnerability-scanning guide](https://docs.nvidia.com/nemo/guardrails/latest/evaluation/llm-vulnerability-scanning) for an example.

## Benchmarking Guardrails Performance

In a local benchmark with 64 concurrent requests, the Guardrails API server added **13 ms median latency with IORails**, compared with **93 ms with LLMRails**. The chart shows median and tail latency for both engines.

![Latency added by IORails and LLMRails at concurrency 64](https://raw.githubusercontent.com/NVIDIA-NeMo/Guardrails/develop/docs/_static/images/benchmark/added-latency-concurrency-64.png)

These results used non-streaming requests with input and output content-safety checks on an Apple M4 MacBook Pro (10 cores, 24 GB). Added latency excludes 5 seconds of simulated model time but includes HTTP overhead to the mock models. Actual latency depends on your workload, configuration, and model services.

See the [full results and methodology](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/benchmark/README.md#published-benchmark-results) for all concurrency levels and reproduction instructions, or use the [benchmarking tools](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/benchmark/README.md) to measure your own deployment.

## Community Usage

This anonymous usage snapshot covers `0.22.0` and `0.23.0` release builds from May 22 to August 18, 2026, with an estimated 665,798 distinct startup sessions.

<details>
<summary>View rail usage, feature usage, and configured rail counts</summary>

![Sessions by rail type](https://raw.githubusercontent.com/NVIDIA-NeMo/Guardrails/develop/docs/_static/images/community-telemetry/sessions-by-rail-type.png)

![Sessions by library feature](https://raw.githubusercontent.com/NVIDIA-NeMo/Guardrails/develop/docs/_static/images/community-telemetry/sessions-by-built-in-feature.png)

![Configured rails at startup](https://raw.githubusercontent.com/NVIDIA-NeMo/Guardrails/develop/docs/_static/images/community-telemetry/configured-rails-at-startup.png)

Session counts are estimates, and a session can use multiple rail types or features. Refer to the [aggregate data](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/docs/_static/images/community-telemetry/0.22.0-0.23.0.json) and [methodology](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/docs/_static/images/community-telemetry/README.md) for definitions and counting limits.

</details>

## Telemetry and Privacy

The library sends anonymous usage telemetry that excludes prompts, completions, model names, credentials, and endpoints. Set `NEMO_GUARDRAILS_NO_USAGE_STATS=1` to opt out. This does not disable configured model or guardrail service calls, which can send content to those endpoints. Refer to [telemetry and privacy](https://docs.nvidia.com/nemo/guardrails/latest/resources/telemetry) for details and other opt-out options.

Third-party endpoints have separate terms and privacy practices. The NVIDIA NeMo Guardrails library can use inference endpoints such as NVIDIA Build (`build.nvidia.com`). If you use NVIDIA Build or another third-party endpoint, that endpoint's terms of service and privacy practices apply independently of the library. Any telemetry opt-out in the NVIDIA NeMo Guardrails library does not extend to the endpoint you choose. NVIDIA Build is intended for evaluation and testing only and must not be used in production environments. Do not submit confidential information or personal data when using NVIDIA Build.

## Contributing and Support

Refer to [CONTRIBUTING.md](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/CONTRIBUTING.md) and [AI_POLICY.md](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/AI_POLICY.md) for contribution requirements. Ask usage questions in [GitHub Discussions](https://github.com/NVIDIA-NeMo/Guardrails/discussions), and follow [SECURITY.md](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/SECURITY.md) to report vulnerabilities.

The library is licensed under the [Apache License, Version 2.0](https://github.com/NVIDIA-NeMo/Guardrails/blob/develop/LICENSE-Apache-2.0.txt). If you use it in research, cite the [EMNLP 2023 paper](https://aclanthology.org/2023.emnlp-demo.40).
