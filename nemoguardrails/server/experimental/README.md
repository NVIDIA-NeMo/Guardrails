# Content inspection in the experimental Gateway

The Gateway checks provider content while preserving the original request and
response bytes. The OpenAI and LiteLLM Chat Completions and Responses bindings
support `single_text.v1` and streamed `single_text_delta.v1`. Inspection types
are private to the server. They do not define the provider's wire format.

## Bind an operation

1. Validate the provider's request in `GuardedHttpOperation.prepare_request`.
   Validation runs even when the checker disables input inspection.
2. Declare the check kinds the operation can supply in
   [BufferedGuardedOperation](./_guarded_operation.py). Use `TEXT_CHECKS` for
   both directions. An output-only operation declares only
   `CheckKind.OUTPUT_TEXT`. The server rejects incompatible policies before
   dispatch.
3. Return a [RequestInspection](./provider/inspection.py) with an input view
   and optional output context. A view contains ordered messages and explicit
   subjects. Each subject selects one message by index. Input targets must be
   user text and output targets must be assistant text.
4. Project a successful buffered response into an output view. When validation
   establishes that a response contains no applicable content, return
   `ContentInspectionNotApplicable()`. For example, the JSON binding uses this
   for upstream error responses. An empty view for a required check fails
   projection. Raise `UnsupportedGuardedPayload` for unsupported shapes.

For JSON endpoints, implement `project_request` and `project_response` on
the [payload models](./provider/payload.py). The default bindings derive
their capabilities from the guarded text locations. A custom projection
must declare `inspection_capabilities` as a frozenset of the check kinds it
supplies in its direction. Use an empty frozenset if it supplies none.

`InspectionContext` carries request information for output checks. The server
never selects input targets from its messages. Use `RequestInspection.user_text(text)`
when the same user text serves both purposes. For separate context, pass the
input view and an `InspectionContext` to `RequestInspection`. An output-only operation
can supply context without running input checks or inventing a user prompt.

The [output-only tests](../../../tests/server/experimental/test_output_only_operation.py)
show how to validate a bodyless request and enforce output checks on its response.

## Connect a checker

Implement [InspectionChecker](./_content_checker.py). Its `inspection_policy()`
declares enabled checks, stream buffering, and the required output context.
The server validates context before checking input or dispatching upstream.

| Requirement | Context passed to output checks |
| --- | --- |
| `NONE` | Optional. The server still passes available context. |
| `USER_TEXT` | Must include user text. Other messages are allowed. |

The server intersects the configured checks with `INPUT_CHECKS` or `OUTPUT_CHECKS`
for the current stage. Each required kind must have a target before checking
begins. The server calls `inspect(check)` in subject order for enabled kinds.
Read output context from `check.context.messages`. Use `check.text` for the
selected text. A checker that needs history can read the view through
`check.subject.message_index`. The [library adapter](./rails/_adapter.py)
ends the conversation at that index so the library checks the intended message.
It requires `USER_TEXT` for output rails.

Return `ContentAllowed` when the check passes and `ContentBlocked` when a
policy rejects the content. If the checker cannot reach a decision, return
`ContentCheckFailed`. The server sends a generic error for failed checks.
Keep backend exceptions and sensitive content out of client-facing messages.

## Enforce decisions

[Buffered execution](./_buffered_kernel.py) and [stream windows](./_guarded_stream.py)
share [`inspect_view`](./_inspection.py). A block, check failure, invalid decision, or unsupported
replacement stops release. The server owns dispatch, byte limits, cancellation,
and upstream cleanup. The application owns the checking engine's lifetime.

The HTTP layer resolves the checker policy once at registration or request
resolution. Both execution modes use that policy. Before dispatch,
`StreamInspection` rejects output inspection without buffering and any
policy that would release text before checking it.

A stream releases original events only after their window passes. Overlap gives
the next check context without replaying released bytes. Later decisions cannot
retract earlier windows. When output inspection is disabled, the server relays
the stream without checking windows.

See the [provider contracts](./contracts/README.md) and
[offline replay tests](../../../tests/recorded/server/experimental/README.md)
when changing a provider binding or stream behavior.
