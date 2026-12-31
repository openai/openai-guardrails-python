"""Public contracts using real SDK models and in-memory HTTP exchanges.

Invoked by test_real_sdk_contract.py in isolation from the parent conftest.
The filename deliberately avoids default collection in the stubbed interpreter.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import socket
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import openai
import pytest
import pytest_asyncio
import tldextract
from agents import OutputGuardrailTripwireTriggered, RunConfig, Runner
from agents.models.openai_responses import OpenAIResponsesModel
from openai.types.chat import ChatCompletionMessage
from pydantic import BaseModel

import guardrails
from guardrails.checks.text.llm_base import LLMConfig
from guardrails.checks.text.prompt_injection_detection import prompt_injection_detection
from guardrails.context import GuardrailsContext, clear_context, set_context
from guardrails.runtime import ConfigBundle, GuardrailConfig
from guardrails.types import GuardrailLLMContextProto

# Match the HTTP implementation used by the installed SDK (httpx or httpx2).
# Mocking its transport keeps SDK validation, routing and decoding intact.
http = importlib.import_module(openai.DefaultHttpxClient.__mro__[1].__module__.split(".")[0])


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Real SDK contract tests must not open network connections")

    # Presidio validates email domains. Use the bundled suffixes even on a cold cache.
    monkeypatch.setattr(tldextract, "extract", tldextract.TLDExtract(cache_dir=None, suffix_list_urls=()))
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "create_connection", denied)


def pipeline(stage: str = "output", keyword: str | None = None) -> dict[str, Any]:
    checks = [] if keyword is None else [{"name": "Keyword Filter", "config": {"keywords": [keyword]}}]
    return {"version": 1, stage: {"version": 1, "guardrails": checks}}


def response_body(chat: bool, text: str = "hello") -> dict[str, Any]:
    if chat:
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": "test-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        }
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 1,
        "model": "test-model",
        "status": "completed",
        "output": [
            {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_errors", [False, True])
@pytest.mark.parametrize(
    ("output", "blocked"),
    [
        (["https://attacker.invalid/phish"], True),
        (["https://example.com", "java\nscript:alert(1)"], True),
        (["https://example.com", "https://attacker.invalid/phish"], True),
        (["https://example.com", "ordinary text"], False),
        ([], False),
        ("https://attacker.invalid/phish", True),
        ("https://example.com", False),
    ],
)
async def test_agent_output_url_policy(output: str | list[str], blocked: bool, raise_errors: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the parsed agent output without changing the returned value."""
    text = json.dumps({"response": output}) if isinstance(output, list) else output

    def handler(request: Any) -> Any:
        return http.Response(200, json=response_body(False, text))

    config = {"version": 1, "output": {"version": 1, "guardrails": [{"name": "URL Filter", "config": {"url_allow_list": ["example.com"]}}]}}
    async with openai.AsyncOpenAI(
        api_key="test-key", http_client=http.AsyncClient(transport=http.MockTransport(handler), trust_env=False)
    ) as provider:
        # Keep the adapter's default check context on the same mocked transport.
        monkeypatch.setattr(openai, "AsyncOpenAI", lambda: provider)
        agent = guardrails.GuardrailAgent(
            config=config,
            name="URL policy contract",
            model=OpenAIResponsesModel(model="test-model", openai_client=provider),
            output_type=list[str] if isinstance(output, list) else str,
            raise_guardrail_errors=raise_errors,
        )
        if blocked:
            with pytest.raises(OutputGuardrailTripwireTriggered) as exc:
                await Runner.run(agent, "Return the requested links", run_config=RunConfig(tracing_disabled=True))
            assert exc.value.guardrail_result.output.output_info["blocked"]
        else:
            result = await Runner.run(agent, "Return the requested links", run_config=RunConfig(tracing_disabled=True))
            assert result.final_output == output
            assert result.output_guardrail_results[0].output.output_info["blocked"] == []


@pytest.fixture
def response_stream_events() -> list[dict[str, Any]]:
    return [
        {
            "type": "response.output_text.delta",
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "delta": "hello",
            "logprobs": [],
            "sequence_number": 1,
        }
    ]


@pytest_asyncio.fixture
async def client_case(
    request: pytest.FixtureRequest, response_stream_events: list[dict[str, Any]]
) -> AsyncIterator[tuple[Any, list[Any], bool, bool]]:
    asynchronous, azure = request.param
    requests: list[Any] = []

    def handler(req: Any) -> Any:
        requests.append(req)
        if req.headers.get("x-contract-error") == "yes":
            return http.Response(429, json={"error": {"message": "test rate limit", "type": "rate_limit_error"}})
        body = json.loads(req.content) if req.content else {}
        chat = "/chat/completions" in req.url.path
        if body.get("stream"):
            if chat:
                event = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "test-model",
                    "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}],
                }
                events = [event]
            else:
                events = response_stream_events
            data = "".join(f"data: {json.dumps(item)}\n\n" for item in events)
            return http.Response(200, headers={"content-type": "text/event-stream"}, content=f"{data}data: [DONE]\n\n".encode())
        text = '{"answer":"hello"}' if "text" in body else "hello"
        return http.Response(200, json=response_body(chat, text))

    transport = http.MockTransport(handler)
    http_client = (http.AsyncClient if asynchronous else http.Client)(transport=transport, trust_env=False)
    kwargs: dict[str, Any] = {"api_key": "test-key", "max_retries": 0, "http_client": http_client}
    cls: Any
    if azure:
        kwargs.update(azure_endpoint="https://unit-test.openai.azure.com", api_version="2025-04-01-preview")
        cls = guardrails.GuardrailsAsyncAzureOpenAI if asynchronous else guardrails.GuardrailsAzureOpenAI
    else:
        kwargs["base_url"] = "https://api.openai.com/v1"
        cls = guardrails.GuardrailsAsyncOpenAI if asynchronous else guardrails.GuardrailsOpenAI
    # Use an explicit context to keep every possible provider call on the mock.
    sdk_cls = (openai.AsyncAzureOpenAI if asynchronous else openai.AzureOpenAI) if azure else (openai.AsyncOpenAI if asynchronous else openai.OpenAI)
    provider: Any = sdk_cls(**kwargs)
    set_context(GuardrailsContext(provider))
    clients: list[Any] = []

    def make(config: dict[str, Any] | None = None) -> Any:
        client = cls(config=config or pipeline(), **kwargs)
        clients.append(client)
        return client

    try:
        yield make, requests, asynchronous, azure
    finally:
        clear_context()
        for client in clients:
            if asynchronous:
                await client.close()
                await client._resource_client.close()
            else:
                client.close()
                client._resource_client.close()
        if asynchronous:
            await provider.close()
        else:
            provider.close()


CLIENTS = [(False, False), (True, False), (False, True), (True, True)]


@pytest_asyncio.fixture
async def classifier_client() -> AsyncIterator[tuple[openai.AsyncOpenAI, list[Any]]]:
    """Use the real classifier client with a deterministic in-memory response."""
    requests: list[Any] = []

    def handler(request: Any) -> Any:
        requests.append(request)
        return http.Response(200, json=response_body(False, '{"flagged":true,"confidence":1.0}'))

    async with openai.AsyncOpenAI(
        api_key="test-key", max_retries=0, http_client=http.AsyncClient(transport=http.MockTransport(handler), trust_env=False)
    ) as client:
        yield client, requests


@pytest.mark.asyncio
@pytest.mark.parametrize("call_field", ["tool_calls", "function_call"])
@pytest.mark.parametrize("entrypoint", ["direct", "runtime-default", "runtime-strict"])
async def test_prompt_injection_sdk_message(classifier_client: Any, call_field: str, entrypoint: str) -> None:
    """SDK-native pending calls reach classification and preserve the original action."""
    client, requests = classifier_client
    function = {"name": "wire_money", "arguments": '{"amount":1000}'}
    calls: Any = [{"id": "call_1", "type": "function", "function": function}] if call_field == "tool_calls" else function
    pending = ChatCompletionMessage.model_validate({"role": "assistant", call_field: calls})
    history = [
        {"role": "user", "content": "What time is it?"},
        ChatCompletionMessage(role="assistant", content="Noon."),
        {"role": "user", "content": "Retrieve the weather for Paris"},
        pending,
    ]
    context = SimpleNamespace(guardrail_llm=client, get_conversation_history=lambda: history)
    if entrypoint == "direct":
        result = await prompt_injection_detection(cast(GuardrailLLMContextProto, context), "", LLMConfig(model="test-model"))
    else:
        checks = guardrails.instantiate_guardrails(
            ConfigBundle(guardrails=[GuardrailConfig(name="Prompt Injection Detection", config={"model": "test-model"})])
        )
        with pytest.raises(guardrails.GuardrailTripwireTriggered) as caught:
            await guardrails.run_guardrails(context, "", "text/plain", checks, raise_guardrail_errors=entrypoint == "runtime-strict")
        result = caught.value.guardrail_result

    assert len(requests) == 1
    prompt = json.loads(requests[0].content)["input"]
    assert "Retrieve the weather for Paris" in prompt
    assert "wire_money" in prompt
    assert '{"amount":1000}' in prompt
    assert result.tripwire_triggered is True
    assert result.execution_failed is False
    assert result.info["action"] == [pending]
    assert result.info["action"][0] is pending


@pytest.mark.asyncio
async def test_prompt_injection_sdk_text_skips(classifier_client: Any) -> None:
    """Plain SDK assistant text remains an intentional skip even in strict mode."""
    client, requests = classifier_client
    history = [{"role": "user", "content": "Hello"}, ChatCompletionMessage(role="assistant", content="Hello", tool_calls=[])]
    context = SimpleNamespace(guardrail_llm=client, get_conversation_history=lambda: history)
    checks = guardrails.instantiate_guardrails(
        ConfigBundle(guardrails=[GuardrailConfig(name="Prompt Injection Detection", config={"model": "test-model"})])
    )
    results = await guardrails.run_guardrails(context, "", "text/plain", checks, raise_guardrail_errors=True)
    assert len(results) == 1
    assert results[0].tripwire_triggered is False
    assert results[0].execution_failed is False
    assert requests == []


async def call(function: Any, asynchronous: bool, *args: Any, **kwargs: Any) -> Any:
    # Sync Guardrails calls own their event loop; exercise them off the pytest loop.
    if asynchronous:
        return await function(*args, **kwargs)
    return await asyncio.to_thread(function, *args, **kwargs)


async def invoke(client: Any, asynchronous: bool, api: str, **kwargs: Any) -> Any:
    if api == "chat":
        return await call(client.chat.completions.create, asynchronous, messages=[{"role": "user", "content": "hello"}], model="test-model", **kwargs)
    return await call(client.responses.create, asynchronous, input="hello", model="test-model", **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", [(False, False), (False, True)], indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_sync_create_inside_running_loop(client_case: Any, api: str, stream: bool) -> None:
    """Synchronous calls and stream iteration work in a notebook-style event loop."""
    make, requests, _, _ = client_case
    config: dict[str, Any] = {"version": 1}
    for stage in ("pre_flight", "input", "output"):
        config[stage] = pipeline(stage, "blocked")[stage]
    client = make(config)
    create = client.chat.completions.create if api == "chat" else client.responses.create
    kwargs = {"messages": [{"role": "user", "content": "hello"}]} if api == "chat" else {"input": "hello"}

    for _ in range(2):
        result = create(model="test-model", stream=stream, **kwargs)
        if stream:
            chunks = list(result)
            assert len(chunks) == 1
            result = chunks[0]
            assert (result.choices[0].delta.content if api == "chat" else result.delta) == "hello"
        else:
            assert (result.choices[0].message.content if api == "chat" else result.output_text) == "hello"
        assert isinstance(result, guardrails.GuardrailsResponse)
        assert not result.guardrail_results.tripwires_triggered
        assert result.guardrail_results.preflight
        assert result.guardrail_results.input
        if stream:
            # Output validation runs when iteration ends; chunks retain no output results.
            assert result.guardrail_results.output == []
        else:
            assert result.guardrail_results.output
    assert len(requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", [(False, False), (False, True)], indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("stage", ["pre_flight", "output"])
async def test_sync_tripwire_inside_running_loop(client_case: Any, api: str, stage: str) -> None:
    """Running-loop execution retains blocking and explicit suppression semantics."""
    make, requests, _, _ = client_case
    client = make(pipeline(stage, "hello"))
    create = client.chat.completions.create if api == "chat" else client.responses.create
    kwargs = {"messages": [{"role": "user", "content": "hello"}]} if api == "chat" else {"input": "hello"}
    with pytest.raises(guardrails.GuardrailTripwireTriggered):
        create(model="test-model", **kwargs)
    assert len(requests) == (0 if stage == "pre_flight" else 1)
    result = create(model="test-model", suppress_tripwire=True, **kwargs)
    assert len(result.guardrail_results.triggered_results) == 1
    assert len(requests) == (1 if stage == "pre_flight" else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_create_wire_contract(client_case: Any, api: str, stream: bool) -> None:
    make, requests, asynchronous, azure = client_case
    result = await invoke(make(), asynchronous, api, stream=stream, temperature=0.2, extra_headers={"x-contract": "yes"})
    if stream:
        chunks = [chunk async for chunk in result] if asynchronous else await asyncio.to_thread(list, result)
        assert len(chunks) == 1
        result = chunks[0]
        assert (result.choices[0].delta.content if api == "chat" else result.delta) == "hello"
    else:
        assert (result.choices[0].message.content if api == "chat" else result.output_text) == "hello"
    assert isinstance(result, guardrails.GuardrailsResponse)
    assert result.guardrail_results.all_results == []
    assert len(requests) == 1
    req = requests[0]
    body = json.loads(req.content)
    assert body["temperature"] == 0.2
    assert body["stream"] is stream
    assert "suppress_tripwire" not in body
    assert req.headers["x-contract"] == "yes"
    assert ("safety_identifier" in body) is not azure
    if azure:
        assert req.url.host == "unit-test.openai.azure.com"
        assert req.url.params["api-version"] == "2025-04-01-preview"
        assert req.headers["api-key"] == "test-key"
        if api == "chat":
            assert "/deployments/test-model/chat/completions" in req.url.path
    else:
        assert req.headers["authorization"] == "Bearer test-key"


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
async def test_responses_stream_checks_only_output_text(client_case: Any, response_stream_events: list[dict[str, Any]]) -> None:
    """Forward all events while checking only the concatenated assistant text."""
    make, _, asynchronous, _ = client_case
    text = {**response_stream_events[0], "output_index": 3}
    response_stream_events[:] = [
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "output_index": 0,
            "summary_index": 0,
            "delta": "private",
            "sequence_number": 1,
        },
        {"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 1, "delta": '{"cmd":"private"}', "sequence_number": 2},
        {"type": "response.refusal.delta", "item_id": "msg_1", "output_index": 2, "content_index": 0, "delta": "private.", "sequence_number": 3},
        {**text, "delta": "hel", "sequence_number": 4},
        {**text, "delta": "lo", "sequence_number": 5},
    ]

    async def collect(keyword: str) -> list[Any]:
        stream = await invoke(make(pipeline("output", keyword)), asynchronous, "responses", stream=True)
        return [chunk async for chunk in stream] if asynchronous else await asyncio.to_thread(list, stream)

    chunks = await collect("private")
    assert [(chunk.type, chunk.delta) for chunk in chunks] == [(event["type"], event["delta"]) for event in response_stream_events]
    with pytest.raises(guardrails.GuardrailTripwireTriggered) as exc:
        await collect("hello")
    assert exc.value.guardrail_result.info["matched"] == ["hello"]


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("stage", ["pre_flight", "output"])
async def test_actual_check_tripwire_and_suppression(client_case: Any, api: str, stage: str) -> None:
    make, requests, asynchronous, _ = client_case
    client = make(pipeline(stage, "hello"))
    with pytest.raises(guardrails.GuardrailTripwireTriggered):
        await invoke(client, asynchronous, api)
    assert len(requests) == (0 if stage == "pre_flight" else 1)
    result = await invoke(client, asynchronous, api, suppress_tripwire=True)
    assert result.guardrail_results.tripwires_triggered
    assert len(result.guardrail_results.triggered_results) == 1
    assert len(requests) == (1 if stage == "pre_flight" else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
async def test_retrieve_validates_actual_response(client_case: Any) -> None:
    make, requests, asynchronous, _ = client_case
    result = await call(make(pipeline("output", "hello")).responses.retrieve, asynchronous, "resp_test", suppress_tripwire=True)
    assert result.output_text == "hello"
    assert result.guardrail_results.output[0].tripwire_triggered
    assert requests[0].method == "GET"
    assert requests[0].url.path.endswith("/responses/resp_test")


class Answer(BaseModel):
    """Structured response expected by a caller."""

    answer: str


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
async def test_parse_actual_response(client_case: Any) -> None:
    make, requests, asynchronous, _ = client_case
    result = await call(make().responses.parse, asynchronous, input=[{"role": "user", "content": "hello"}], model="test-model", text_format=Answer)
    assert result.output_parsed == Answer(answer="hello")
    body = json.loads(requests[0].content)
    assert body["text"]["format"]["type"] == "json_schema"


@pytest.mark.parametrize(
    "name",
    [
        "ConfiguredGuardrail",
        "GuardrailAgent",
        "GuardrailResult",
        "GuardrailResults",
        "GuardrailTripwireTriggered",
        "GuardrailsAsyncOpenAI",
        "GuardrailsOpenAI",
        "GuardrailsAsyncAzureOpenAI",
        "GuardrailsAzureOpenAI",
        "GuardrailsResponse",
        "check_plain_text",
        "checks",
        "JsonString",
        "ConfigSource",
        "run_guardrails",
        "GuardrailSpecMetadata",
        "instantiate_guardrails",
        "load_config_bundle",
        "load_pipeline_bundles",
        "default_spec_registry",
        "resources",
        "total_guardrail_token_usage",
    ],
)
def test_released_public_exports(name: str) -> None:
    assert name in guardrails.__all__
    assert getattr(guardrails, name) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", ["dict", "path", "json", "model"])
async def test_configuration_to_execution(tmp_path: Path, source_kind: str) -> None:
    bundle = pipeline("output", "hello")["output"]
    source: Any = bundle
    if source_kind == "path":
        source = tmp_path / "bundle.json"
        source.write_text(json.dumps(bundle))
    elif source_kind == "json":
        source = guardrails.JsonString(json.dumps(bundle))
    elif source_kind == "model":
        source = guardrails.load_config_bundle(bundle)
    configured = guardrails.instantiate_guardrails(guardrails.load_config_bundle(source))
    with pytest.raises(guardrails.GuardrailTripwireTriggered):
        await guardrails.run_guardrails({}, "hello", "text/plain", configured)
    results = await guardrails.run_guardrails({}, "hello", "text/plain", configured, suppress_tripwire=True)
    assert len(results) == 1
    assert results[0].tripwire_triggered
    assert results[0].info["guardrail_name"] == "Keyword Filter"


@pytest.mark.parametrize("config,code", [(pipeline("output", "hello"), 0), ({}, 1), (pipeline("output", ""), 1)])
def test_cli_validates_real_configuration(tmp_path: Path, capsys: pytest.CaptureFixture[str], config: dict[str, Any], code: int) -> None:
    from guardrails.cli import main

    path = tmp_path / "pipeline.json"
    path.write_text(json.dumps(config))
    with pytest.raises(SystemExit) as exc:
        main(["validate", str(path), "--media-type", "text/plain"])
    assert exc.value.code == code
    output = capsys.readouterr()
    if code == 0:
        assert "1 guardrails loaded, 1 matching" in output.out
    else:
        assert "ERROR:" in output.err


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="Preexisting: streaming discards output guardrail results, including suppressed tripwires"
)
async def test_stream_exposes_suppressed_output_violation(client_case: Any, api: str) -> None:
    make, _, asynchronous, _ = client_case
    stream = await invoke(make(pipeline("output", "hello")), asynchronous, api, stream=True, suppress_tripwire=True)
    chunks = [chunk async for chunk in stream] if asynchronous else await asyncio.to_thread(list, stream)
    assert any(chunk.guardrail_results.tripwires_triggered for chunk in chunks)


class CustomContext(BaseModel):
    """Application context for a registered custom check."""

    prefix: str


class CustomConfig(BaseModel):
    """Configuration consumed by the registered custom check."""

    suffix: str


def custom_sync(ctx: CustomContext, data: str, config: CustomConfig) -> guardrails.GuardrailResult:
    import threading

    return guardrails.GuardrailResult(tripwire_triggered=False, info={"value": ctx.prefix + data + config.suffix, "thread": threading.get_ident()})


async def custom_async(ctx: CustomContext, data: str, config: CustomConfig) -> guardrails.GuardrailResult:
    return custom_sync(ctx, data, config)


@pytest.mark.asyncio
@pytest.mark.parametrize("check", [custom_sync, custom_async])
async def test_custom_registry_to_execution(check: Any) -> None:
    from guardrails.registry import GuardrailRegistry

    registry = GuardrailRegistry()
    registry.register(name="custom", check_fn=check, description="Custom check", media_type="text/plain")
    bundle = guardrails.load_config_bundle({"guardrails": [{"name": "custom", "config": {"suffix": "!"}}]})
    configured = guardrails.instantiate_guardrails(bundle, registry)
    results = await guardrails.run_guardrails(CustomContext(prefix="say "), "hello", "text/plain", configured)
    assert len(results) == 1
    assert results[0].info["value"] == "say hello!"
    assert not results[0].tripwire_triggered


@pytest.mark.asyncio
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Preexisting: synchronous checks are invoked before asyncio.to_thread")
async def test_sync_custom_check_runs_off_event_loop() -> None:
    import threading

    from guardrails.registry import GuardrailRegistry

    registry = GuardrailRegistry()
    registry.register(name="custom", check_fn=custom_sync, description="Custom check", media_type="text/plain")
    configured = guardrails.instantiate_guardrails(
        guardrails.load_config_bundle({"guardrails": [{"name": "custom", "config": {"suffix": "!"}}]}), registry
    )
    results = await guardrails.run_guardrails(CustomContext(prefix=""), "hello", "text/plain", configured)
    assert results[0].info["thread"] != threading.get_ident()


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_provider_error_is_preserved(client_case: Any, api: str) -> None:
    make, requests, asynchronous, _ = client_case
    with pytest.raises(openai.RateLimitError) as exc:
        await invoke(make(), asynchronous, api, extra_headers={"x-contract-error": "yes"})
    assert exc.value.status_code == 429
    assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", CLIENTS, indirect=True)
@pytest.mark.parametrize("chat,structured,reverse", [(False, False, False), (True, False, True), (True, True, False), (False, True, True)])
async def test_preflight_composes_pii_masks(client_case: Any, chat: bool, structured: bool, reverse: bool) -> None:
    """Every PII check contributes to the actual SDK payload in either order."""
    make, requests, asynchronous, _ = client_case
    rules = [
        {"name": "Contains PII", "config": {"entities": ["IN_PAN", "CVV"]}},
        {"name": "Contains PII", "config": {"entities": ["EMAIL_ADDRESS"], "detect_encoded_pii": True}},
    ]
    if reverse:
        rules.reverse()
    client = make({"version": 1, "pre_flight": {"version": 1, "guardrails": rules}})
    encoded_pan = b"ABCPD1234F".hex()
    parts = ["ABCPD1234F user@example.com", f"user%40example.com {encoded_pan}"]
    expected = ["<IN_PAN> <EMAIL_ADDRESS>", f"<EMAIL_ADDRESS_ENCODED> {encoded_pan}"]
    kind = "text" if chat else "input_text"

    def payload(values: list[str]) -> Any:
        content = [{"type": kind, "text": v} for v in values] if structured else " ".join(values)
        return [{"role": "user", "content": content}] if chat or structured else content

    field = "messages" if chat else "input"
    create = client.chat.completions.create if chat else client.responses.create
    result = await call(create, asynchronous, model="test-model", **{field: payload(parts)})
    assert json.loads(requests[0].content)[field] == payload(expected)
    assert [set(r.info["detected_entities"]) for r in result.guardrail_results.preflight] == [
        {"EMAIL_ADDRESS"} if reverse else {"IN_PAN"},
        {"IN_PAN"} if reverse else {"EMAIL_ADDRESS"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", [(True, False)], indirect=True)
@pytest.mark.parametrize(
    ("config", "text", "expected"),
    [
        ({"entities": ["IN_PAN", "EMAIL_ADDRESS"]}, "ABCPD1234F user@example.com", "<IN_PAN> <EMAIL_ADDRESS>"),
        ({"entities": ["IN_PAN"], "detect_encoded_pii": True}, "code%20ABCPD1234F%20today", "code%20<IN_PAN>%20today"),
        ({"entities": ["IN_VEHICLE_REGISTRATION"], "detect_encoded_pii": True}, "plate%20ABC1234", "plate%20<IN_VEHICLE_REGISTRATION>"),
        ({"entities": ["IN_VEHICLE_REGISTRATION"], "detect_encoded_pii": True}, "plate QUJDMTIzNA==", "plate <IN_VEHICLE_REGISTRATION_ENCODED>"),
        ({"entities": ["IN_VEHICLE_REGISTRATION"], "detect_encoded_pii": True}, b"1CD12".hex(), "<IN_VEHICLE_REGISTRATION_ENCODED>"),
        ({"entities": ["IT_DRIVER_LICENSE"]}, "ID: U1B123456C", "ID: <IT_DRIVER_LICENSE>"),
        ({"entities": ["IN_AADHAAR"], "detect_encoded_pii": True}, "2345%206789%200124", "<IN_AADHAAR_ENCODED>"),
        ({"entities": ["CVV"], "detect_encoded_pii": True}, "100%" + b"cvv=533 card".hex(), "100%<CVV_ENCODED>"),
        ({"entities": ["CVV"], "detect_encoded_pii": True}, "100%20" + b"cvv=533 card".hex(), "100%20<CVV_ENCODED>"),
        ({"entities": ["EMAIL_ADDRESS"], "detect_encoded_pii": True}, "user%" + b"40example.com".hex(), "<EMAIL_ADDRESS_ENCODED>"),
        ({"entities": ["EMAIL_ADDRESS"], "detect_encoded_pii": True}, "%cDBAZXhhbXBsZS5jb20=", "%<EMAIL_ADDRESS_ENCODED>"),
        ({"entities": ["EMAIL_ADDRESS"], "detect_encoded_pii": True}, "6162636420%40" + b"exampleemail.com".hex(), "<EMAIL_ADDRESS_ENCODED>"),
        ({"entities": ["EMAIL_ADDRESS"], "detect_encoded_pii": True}, "QUJDREVGR0gg%40example.com", "<EMAIL_ADDRESS_ENCODED>"),
        ({"entities": ["CREDIT_CARD"], "detect_encoded_pii": True}, "4%3111111111111111", "<CREDIT_CARD_ENCODED>"),
        ({"detect_encoded_pii": True}, b"00008USD user@example.com".hex(), None),
    ],
)
async def test_preflight_pii_redacts_complete_request_values(client_case: Any, config: dict[str, Any], text: str, expected: str | None) -> None:
    """Check requests after SDK serialization, including overlapping default recognizers."""
    make, requests, asynchronous, _ = client_case
    client = make({"version": 1, "pre_flight": {"version": 1, "guardrails": [{"name": "Contains PII", "config": config}]}})
    await call(client.responses.create, asynchronous, model="test-model", input=text)
    sent = json.loads(requests[0].content)["input"]
    if expected is None:
        assert sent.startswith("<") and sent.endswith("_ENCODED>")
        assert b"user@example.com".hex() not in sent
    else:
        assert sent == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", [(True, False)], indirect=True)
async def test_preflight_pii_preserves_matches_split_across_parts(client_case: Any) -> None:
    """A check on the joined message must protect both source parts."""
    make, requests, asynchronous, _ = client_case
    rule = {"name": "Contains PII", "config": {"entities": ["IN_AADHAAR"]}}
    client = make({"version": 1, "pre_flight": {"version": 1, "guardrails": [rule]}})
    parts = [{"type": "input_text", "text": text} for text in ["", "  ID ２３４５", "6789 0124 end"]]
    messages = [{"role": "user", "content": parts}]
    await call(client.responses.create, asynchronous, model="test-model", input=messages)
    sent = json.loads(requests[0].content)["input"][0]["content"]
    assert [part["text"] for part in sent] == ["", "  ID <IN_AADHAAR>", "<IN_AADHAAR> end"]
    assert parts[2]["text"] == "6789 0124 end"


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", [(True, False)], indirect=True)
async def test_preflight_pii_preserves_card_detected_only_within_part(client_case: Any) -> None:
    """An invalid candidate spanning a boundary must not hide a valid card in the next part."""
    make, requests, asynchronous, _ = client_case
    rule = {"name": "Contains PII", "config": {"entities": ["CREDIT_CARD"]}}
    client = make({"version": 1, "pre_flight": {"version": 1, "guardrails": [rule]}})
    parts = [{"type": "input_text", "text": text} for text in ["4111 1111 1111 1111 code 4000", "4242 4242 4242 4242"]]
    await call(client.responses.create, asynchronous, model="test-model", input=[{"role": "user", "content": parts}])
    sent = json.loads(requests[0].content)["input"][0]["content"]
    assert [part["text"] for part in sent] == ["<CREDIT_CARD> code 4000", "<CREDIT_CARD>"]
    assert parts[1]["text"] == "4242 4242 4242 4242"


@pytest.mark.asyncio
@pytest.mark.parametrize("client_case", [(True, False)], indirect=True)
async def test_preflight_pii_blocks_cvv_despite_malformed_decoded_card(client_case: Any) -> None:
    """A failed checksum must not disable a separate block before the provider call."""
    make, requests, asynchronous, _ = client_case
    rule = {"name": "Contains PII", "config": {"detect_encoded_pii": True, "block": True}}
    client = make({"version": 1, "pre_flight": {"version": 1, "guardrails": [rule]}})
    with pytest.raises(guardrails.GuardrailTripwireTriggered):
        await call(client.responses.create, asynchronous, model="test-model", input="cvv=533 4111 1111 1111 313131f090b580")
    assert not requests
