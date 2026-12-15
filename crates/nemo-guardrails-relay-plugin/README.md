# NVIDIA NeMo Guardrails Plugin for NeMo Relay

A native [NeMo Relay](https://github.com/NVIDIA/NeMo-Relay) plugin, `nvidia.nemo_guardrails`, that checks the tool calls Relay manages against the NeMo Guardrails service.

The plugin is a client and holds no rails of its own.
The NeMo Guardrails service is a hooks server, started with `nemoguardrails hooks-server --config <path>`; its one configuration holds the rails and decides every call.
Before each tool call that Relay manages, the plugin posts the tool's name and arguments to the service's `/v1/hooks/nemo-relay` endpoint.
A deny from the service becomes a guardrail rejection, and a check that fails (an error status, a timeout, a service that can't be reached) becomes an error.
Relay blocks the call on either, with one exception: on an error, pi's extension lets the call run unless `NEMO_RELAY_PI_FAIL=closed` is set.

To install and configure the plugin, refer to [Check NeMo Relay Tool Calls with the NVIDIA NeMo Guardrails Plugin](./../../docs/run-rails/using-hooks-server/nemo-relay-plugin.mdx).

## Checks

The plugin registers one tool conditional-execution guardrail, `nemo_guardrails_tool_call_check`, at the configured `priority`.
It runs on the tool calls Relay manages: calls through the Relay SDK and its LangChain and LangGraph integrations, and the PreToolUse hooks of the agents the Relay CLI runs.

- An allow lets the call run.
- A deny rejects the call with `NeMo Guardrails blocked tool call '<tool>': <reason>`, or with the text ending at the tool name when the service gives no reason.
- A failed check returns the error `NeMo Guardrails check failed for tool call '<tool>': <detail>`.
  The detail gives the HTTP status, the service's `error.code` and message, and a hint for the service's known errors, or says that the request timed out or couldn't be sent.
- The plugin doesn't retry a failed check, not even when the service answers 503 with `Retry-After`.

A managed call gets a rejection from Relay as is.
For a failed check, Relay prefixes the plugin's error with `Reported by plugin 'nvidia.nemo_guardrails': `.
In the CLI's hook modes, an agent can see Relay's own text for a failed check instead, such as `daemon hook forward failed with HTTP 500`.
So the plugin also logs each failed check as a warning, under the log target `nemo_relay.plugin.native.nvidia.nemo_guardrails`.
Its message is the error text, and its fields are `event` (`nemo_guardrails_check_failed`), `tool_name`, `status` and `error_code`.
The plugin puts no header value and none of the tool's arguments into the error text or the warning.

The plugin checks every call; it keeps no earlier decisions.
Relay runs the guardrail once per tool call, so the plugin sends one request per call.

## Compatibility

- NeMo Relay `>=1.0.0-rc.1,<2.0.0`, using the `v1.0` checked native contract.
- Built and tested against the 1.0.0-rc.5 SDK and host.
- Rebuild and replace the entire plugin bundle when upgrading from the 0.11 integration.

## Configuration

Relay passes the plugin's entry in `plugins.toml` as the component config.
`config.schema.json` describes it, and Relay checks each config against that schema before the plugin loads.
Most of its fields say how to reach the NeMo Guardrails service; the rails are configured in the service.

| Field | Default | Description |
|---|---|---|
| `endpoint` | — | Required. Base URL of the NeMo Guardrails service (its hooks server), using http or https, such as `http://127.0.0.1:8100`. The plugin calls the service's `/v1/hooks/nemo-relay` endpoint, keeping any path prefix. It must not contain a username or password; send credentials in `headers`. |
| `headers` | `{}` | Headers sent with every call to the service, as header names and string values. The service has no authentication of its own, so these serve a proxy or gateway in front of it, such as an `authorization` header. Values are treated as sensitive, and no error quotes one. Headers the plugin's HTTP client controls, such as `content-type`, `content-length` and `host`, are rejected. |
| `timeout_millis` | `25000` | Time limit for one call to the service, in milliseconds. Keep it under the host's hook limit: 30 seconds for Claude Code and Codex hooks, 5 seconds by default for pi. |
| `priority` | `0` | Priority of the plugin's tool conditional-execution guardrail among Relay's guardrails. Lower values run earlier. |
| `executor` | `worker_threads = 2` | Optional Relay SDK executor settings. The plugin enables a shared Tokio runtime with two worker threads by default; `worker_threads` must be positive. |

An invalid config is reported with the diagnostic code `nemo_guardrails.invalid_config`.

## Building and testing

Install the Rust toolchain with rustup to build the plugin library or run library-only Clippy checks.

The Rust host tests (`cargo test`, in either profile) and `cargo clippy --all-targets` also build Relay's host dependencies.
These commands need the Protocol Buffers compiler, `protoc`, its standard imports, and the Buf CLI on `PATH`.
On Debian or Ubuntu, run `sudo apt-get update` and `sudo apt-get install protobuf-compiler libprotobuf-dev`.
On macOS, run `brew install protobuf`.
Verify the installation with `protoc --version`.

Install the [Buf CLI](https://buf.build/docs/installation/), which Relay's worker protocol build uses to export its locked Protovalidate dependency from `buf.build`.
On macOS, run `brew install bufbuild/buf/buf`.
Verify it with `buf --version`; CI uses 1.75.0.
The first build of the Rust host dependencies needs network access to `buf.build`.

From the repository root:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test -p nemo-guardrails-relay-plugin
# As the NeMo-Relay-Plugins release pipeline runs it, loading the release-profile library
cargo test --locked --release -p nemo-guardrails-relay-plugin
cargo build --release -p nemo-guardrails-relay-plugin
# The packaging script's tests
make test TEST=crates/nemo-guardrails-relay-plugin/scripts/test_package_bundle.py
```

CI runs the Cargo checks in [`relay-plugin.yml`](../../.github/workflows/relay-plugin.yml), with the tests in the debug profile only: the end-to-end tests below load the release library.
It runs the packaging script's tests with the end-to-end tests, in [`integration-tests.yml`](../../.github/workflows/integration-tests.yml).
`tests/client.rs` runs the hooks client against a stand-in NeMo Guardrails service, from `wiremock`.
`tests/lifecycle.rs` and `tests/tool_call_check.rs` build the plugin library in the test's profile, then load it into a real Relay host through the `nemo-relay` crate; `tests/tool_call_check.rs` points it at a stand-in service.
None of these tests needs a running NeMo Guardrails service.
`.cargo/config.toml` sets `NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG=1`, so that the host tests ignore a machine-wide `/etc/nemo-relay/plugins.toml`.

The end-to-end tests in the repository's `integration_tests/relay_plugin/` load the release library into Relay's Python plugin host and check calls against a real NeMo Guardrails service: managed tool calls, and a LangChain agent through Relay's middleware.
They start the service from the repository's `.venv`, as a hooks server for each of their configurations, and run in their own Python 3.11 environment without Guardrails, `.venv-relay-plugin`, installed from the hash-pinned `integration_tests/relay_plugin/requirements.txt`.
They run on Linux and macOS, need the Rust toolchain, and aren't part of `make test`.
They build only the plugin library, so they do not need `protoc` or Buf.
[`integration_tests/README.md`](../../integration_tests/README.md) covers all of the repository's end-to-end suites, this one included.
From the repository root:

```sh
make test-relay-plugin
# One file or test, with pytest's options
make test-relay-plugin TEST=integration_tests/relay_plugin/test_langchain.py ARGS=-v
```

## Packaging

`scripts/package_bundle.py` writes a bundle that Relay can load into an empty directory.
The bundle holds the library, the manifest with its digest filled in, the config schema, and the license files:

```sh
python crates/nemo-guardrails-relay-plugin/scripts/package_bundle.py \
  --library target/release/libnemo_guardrails_relay_plugin.so \
  --output /tmp/nemo-guardrails-relay-plugin
```

The library is `libnemo_guardrails_relay_plugin.dylib` on macOS and `nemo_guardrails_relay_plugin.dll` on Windows.
Pass `--archive <path>.tar.gz` or `--archive <path>.zip` to also archive the bundle.

Bundles aren't signed.
To load one, allow integrity-only attestation for the plugin in `plugins.toml`:

```toml
[plugins.policy.overrides."nvidia.nemo_guardrails"]
attestation = "integrity_only"
```
