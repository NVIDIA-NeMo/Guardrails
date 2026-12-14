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

"""Pluggable inference backends for HuggingFace classifier rails."""

from __future__ import annotations

import abc
import asyncio
import json
import logging
import os
import queue
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, TypedDict

from nemoguardrails.http import (
    HTTPClient,
    HTTPResponse,
    HTTPTLSConfig,
    RetryPolicy,
    create_http_client,
    http_call,
)
from nemoguardrails.http.composition import ensure_retrying_http_client
from nemoguardrails.local_execution import LocalExecutor

if TYPE_CHECKING:
    from nemoguardrails.rails.llm.config import (
        HFClassifierConfig,
        LocalHFClassifierConfig,
        RemoteHFClassifierConfig,
    )

log = logging.getLogger(__name__)
_HF_RETRY_POLICY = RetryPolicy(
    max_attempts=2,
    retryable_methods=frozenset({"POST"}),
    retryable_status_codes=frozenset(),
    initial_delay=0,
    max_delay=0,
)


class ClassificationResult(TypedDict):
    label: str
    score: float


class ClassifierBackend(abc.ABC):
    """Abstract interface for HuggingFace classifier inference."""

    @abc.abstractmethod
    async def classify(self, text: str) -> List[ClassificationResult]:
        """Classify a single text. Returns list of label/score detections."""
        ...

    async def close(self) -> None:
        """Release resources (e.g. HTTP sessions). Override in subclasses."""


_DEFAULT_TIMEOUT = 30.0
_warned_env_vars: set = set()


def _build_headers(config: RemoteHFClassifierConfig) -> Dict[str, str]:
    """Build HTTP request headers from classifier config."""
    headers: Dict[str, str] = {"Content-Type": "application/json"}

    if config.api_key_env_var:
        api_key = os.environ.get(config.api_key_env_var)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        elif config.api_key_env_var not in _warned_env_vars:
            _warned_env_vars.add(config.api_key_env_var)
            log.warning(
                "api_key_env_var '%s' is configured but not set in the environment.",
                config.api_key_env_var,
            )

    return headers


def _get_timeout(config: RemoteHFClassifierConfig) -> float:
    return float(config.parameters.get("timeout", _DEFAULT_TIMEOUT))


_ssl_cache: Dict[tuple, HTTPTLSConfig] = {}


def _build_ssl_config(config: RemoteHFClassifierConfig) -> HTTPTLSConfig:
    """Build HTTP transport SSL params from config parameters (cached).

    Reads from ``config.parameters``:
      - ``verify_ssl`` (bool, default True): set to False to skip TLS verification.
      - ``ca_cert`` (str): path to a CA bundle file for custom/internal CAs.
      - ``client_cert`` (str) + ``client_key`` (str): paths for mTLS client auth.
    """
    params = config.parameters
    verify = params.get("verify_ssl", True)
    ca_cert: Optional[str] = params.get("ca_cert")
    client_cert: Optional[str] = params.get("client_cert")
    client_key: Optional[str] = params.get("client_key")

    cache_key = (verify, ca_cert, client_cert, client_key)
    if cache_key in _ssl_cache:
        return _ssl_cache[cache_key]

    if bool(client_cert) != bool(client_key):
        provided, missing = ("client_cert", "client_key") if client_cert else ("client_key", "client_cert")
        raise ValueError(f"mTLS requires both 'client_cert' and 'client_key'; got '{provided}' without '{missing}'.")

    if verify is False:
        result = HTTPTLSConfig(
            verify=False,
            client_certificate=client_cert,
            client_key=client_key,
        )
    else:
        result = HTTPTLSConfig(
            ca_bundle=ca_cert,
            client_certificate=client_cert,
            client_key=client_key,
        )

    _ssl_cache[cache_key] = result
    return result


_pipelines: Dict[str, Any] = {}
_pipelines_lock = threading.Lock()
_pipeline_creation_lock = threading.Lock()
_HTTP_ONLY_PARAMS = frozenset(
    {
        "timeout",
        "verify_ssl",
        "ca_cert",
        "client_cert",
        "client_key",
    }
)


class _PipelineLoadError:
    """Sentinel stored in _pipelines when a pipeline fails to load at startup.
    Prevents silent retry — classify() raises immediately with the original error."""

    def __init__(self, error: str) -> None:
        self.error = error


class _PipelineLoading:
    """Sentinel stored while a pipeline is being loaded.
    Prevents duplicate concurrent loads — a second caller waits on the event."""

    def __init__(self) -> None:
        self.ready = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None

    _WAIT_TIMEOUT = 600.0

    def wait(self) -> Any:
        if not self.ready.wait(timeout=self._WAIT_TIMEOUT):
            raise RuntimeError(
                f"Timed out after {self._WAIT_TIMEOUT}s waiting for another thread to finish loading an HF pipeline."
            )
        if self.error is not None:
            raise self.error
        return self.result


_FAILED_LOAD_MSG = (
    "HF pipeline '{model}' failed to load at startup: {error}. "
    "Check server logs for details. To use a local model, set "
    "model to a filesystem path. For air-gapped environments, "
    "set HF_HUB_OFFLINE=1 and ensure the model is cached."
)


def _pipeline_cache_key(model_name: str, task: str, parameters: Dict[str, Any]) -> str:
    filtered = {k: v for k, v in sorted(parameters.items()) if k not in _HTTP_ONLY_PARAMS}
    return f"{task}:{model_name}:{json.dumps(filtered, sort_keys=True, default=str)}"


def _check_cached(cache_key: str, model_name: str) -> Any:
    """Return cached pipeline, wait on loading, or raise on error. Returns None on miss."""
    cached = _pipelines.get(cache_key)
    if isinstance(cached, _PipelineLoadError):
        raise RuntimeError(_FAILED_LOAD_MSG.format(model=model_name, error=cached.error))
    if isinstance(cached, _PipelineLoading):
        return cached.wait()
    return cached


def _get_or_create_pipeline(
    model_name: str,
    task: Literal["text-classification", "token-classification"],
    parameters: Dict[str, Any],
    num_instances: int = 1,
    instance: int = 0,
) -> Any:
    cache_key = _pipeline_cache_key(model_name, task, parameters)
    if num_instances > 1:
        cache_key = f"replica:{num_instances}:{instance}:{cache_key}"

    hit = _check_cached(cache_key, model_name)
    if hit is not None:
        return hit

    with _pipelines_lock:
        cached = _pipelines.get(cache_key)
        if isinstance(cached, _PipelineLoadError):
            raise RuntimeError(_FAILED_LOAD_MSG.format(model=model_name, error=cached.error))
        if isinstance(cached, _PipelineLoading):
            pending = cached
        elif cached is not None:
            return cached
        else:
            pending = None
            loading = _PipelineLoading()
            _pipelines[cache_key] = loading

    if pending is not None:
        return pending.wait()

    try:
        try:
            from transformers import pipeline
        except ImportError:
            raise ImportError(
                "The 'transformers' package is required for the local HF classifier "
                "backend. Install it with: pip install transformers torch"
            )
        kwargs = {k: v for k, v in parameters.items() if k not in _HTTP_ONLY_PARAMS}
        if task == "token-classification" and kwargs.get("stride") is not None:
            from nemoguardrails.library.hf_classifier.compatibility import ensure_overflow_support

            ensure_overflow_support()
        if task == "text-classification":
            from nemoguardrails.library.hf_classifier.chunking import ChunkedTextClassificationPipeline

            kwargs.setdefault("pipeline_class", ChunkedTextClassificationPipeline)
        # HF loaders can temporarily modify process-wide initialization state.
        # Serialize construction only; independent pipelines still infer in parallel.
        with _pipeline_creation_lock:
            pipe = pipeline(task=task, model=model_name, **kwargs)
    except BaseException as exc:
        loading.error = exc
        loading.ready.set()
        with _pipelines_lock:
            if _pipelines.get(cache_key) is loading:
                _pipelines[cache_key] = _PipelineLoadError(str(exc))
        raise

    with _pipelines_lock:
        current = _pipelines.get(cache_key)
        if isinstance(current, _PipelineLoadError):
            log.warning(
                "HF pipeline '%s' loaded after prewarm timeout; discarding to preserve sentinel.",
                model_name,
            )
            loading.result = pipe
            loading.ready.set()
            return pipe
        _pipelines[cache_key] = pipe
        loading.result = pipe
        loading.ready.set()

    log.info("Loaded HF pipeline: task=%s model=%s", task, model_name)
    return pipe


class _PipelinePool:
    """Process-local leases, independent of caller event loops and runtime lifetimes."""

    def __init__(self, size: int) -> None:
        self._available: queue.LifoQueue[int] = queue.LifoQueue(maxsize=size)
        for instance in reversed(range(size)):
            self._available.put_nowait(instance)

    @contextmanager
    def acquire(self) -> Iterator[int]:
        instance = self._available.get()
        try:
            yield instance
        finally:
            self._available.put_nowait(instance)


def _pipeline_pool_key(config: LocalHFClassifierConfig) -> str:
    return f"pool:{config.num_instances}:{_pipeline_cache_key(config.model, config.task, config.parameters)}"


def _get_pipeline_pool(config: LocalHFClassifierConfig) -> _PipelinePool:
    key = _pipeline_pool_key(config)
    with _pipelines_lock:
        pool = _pipelines.get(key)
        if pool is None:
            pool = _PipelinePool(config.num_instances)
            _pipelines[key] = pool
        return pool


class LocalBackend(ClassifierBackend):
    """Local HF Transformers pipeline backend.

    Tested against: ``transformers >= 4.35`` pipeline API for
    ``text-classification`` and ``token-classification`` tasks.
    """

    def __init__(self, config: LocalHFClassifierConfig, local_executor: LocalExecutor | None = None) -> None:
        self._config = config
        self._local_executor = local_executor

    async def classify(self, text: str) -> List[ClassificationResult]:
        def _run_batch(texts: list[str]) -> list[Any]:
            # A batch uses one exclusive model/tokenizer copy for all its inputs.
            with _get_pipeline_pool(self._config).acquire() as instance:
                pipe = _get_or_create_pipeline(
                    self._config.model,
                    self._config.task,
                    self._config.parameters,
                    self._config.num_instances,
                    instance,
                )
                if len(texts) == 1:
                    return [pipe(texts[0])]

                def classify_individually() -> list[Any]:
                    outputs = []
                    for text in texts:
                        try:
                            outputs.append(pipe(text))
                        except Exception as exc:
                            outputs.append(exc)
                    return outputs

                tokenizer = getattr(pipe, "tokenizer", None)
                if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is None:
                    return classify_individually()
                try:
                    outputs = pipe(texts, batch_size=len(texts))
                    if not isinstance(outputs, list) or len(outputs) != len(texts):
                        raise RuntimeError("HF pipeline returned a result count that did not match the request batch.")
                except Exception:
                    # Keep a malformed input from failing other requests in the same batch.
                    outputs = classify_individually()
                return outputs

        pool_key = _pipeline_pool_key(self._config)
        if self._local_executor is not None:
            batch_runner = getattr(self._local_executor, "run_batched", None)
            if (
                batch_runner is not None
                and self._config.request_batch_size > 1
                and len(text.encode("utf-8")) <= self._config.request_batch_max_bytes
            ):
                raw = await batch_runner(
                    f"{pool_key}:batch:{self._config.request_batch_size}:"
                    f"{self._config.request_batch_max_bytes}:{self._config.request_batch_wait_ms}",
                    text,
                    _run_batch,
                    item_size=len(text.encode("utf-8")),
                    max_batch_size=self._config.request_batch_size,
                    max_batch_bytes=self._config.request_batch_max_bytes,
                    wait_seconds=self._config.request_batch_wait_ms / 1000,
                )
            else:
                raw = (await self._local_executor.run(lambda: _run_batch([text])))[0]
        else:
            raw = (await asyncio.get_running_loop().run_in_executor(None, lambda: _run_batch([text])))[0]

        # Transformers returns per-text dicts for some batched pipeline versions,
        # while scalar calls and other versions wrap each result in a list.
        if isinstance(raw, dict):
            raw = [raw]
        elif raw and isinstance(raw[0], list):
            raw = raw[0]

        results: List[ClassificationResult] = []
        for item in raw:
            if self._config.task == "text-classification":
                results.append(ClassificationResult(label=item["label"], score=item["score"]))
            else:
                label = item.get("entity_group") or item.get("entity", "")
                results.append(ClassificationResult(label=label, score=item["score"]))
        return results


class _RemoteBackend(ClassifierBackend):
    """Base class for remote HTTP classifier backends."""

    def __init__(self, config: RemoteHFClassifierConfig, http_client: HTTPClient | None = None) -> None:
        self._config = config
        self._http_client = http_client
        self._timeout = _get_timeout(config)
        self._ssl = _build_ssl_config(config)

    @staticmethod
    def _retrying_http_client(client: HTTPClient) -> HTTPClient:
        return ensure_retrying_http_client(client, _HF_RETRY_POLICY)

    def _create_http_client(self) -> HTTPClient:
        return self._retrying_http_client(
            create_http_client(
                timeout=self._timeout,
                tls=self._ssl,
            )
        )

    async def _post(self, url: str, json: Dict[str, Any]) -> HTTPResponse:
        client = self._retrying_http_client(self._http_client) if self._http_client is not None else None
        return await http_call(
            client,
            "POST",
            url,
            json=json,
            headers=_build_headers(self._config),
            timeout=self._timeout,
            raise_for_status=False,
            factory=self._create_http_client,
        )


class VLLMBackend(_RemoteBackend):
    """vLLM ``/classify`` endpoint backend.

    Tested against: vLLM v0.6.x ``/classify`` API. Expects response shape::

        {"data": [{"label": "...", "probs": [float, ...]}]}

    Raises ``ValueError`` if the response is missing required keys (``data``,
    ``label``), indicating an API change.
    """

    def __init__(self, config: RemoteHFClassifierConfig, http_client: HTTPClient | None = None) -> None:
        super().__init__(config, http_client)
        self._url = config.base_url + "/classify"
        self._model_name = config.model

    async def classify(self, text: str) -> List[ClassificationResult]:
        payload = {"model": self._model_name, "input": text}

        resp = await self._post(self._url, json=payload)
        if resp.status_code != 200:
            raise ValueError(f"vLLM /classify returned {resp.status_code}: {resp.text[:500]}")
        data = resp.json()

        try:
            items = data["data"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unexpected vLLM /classify response structure: {exc}. Raw: {str(data)[:500]}") from exc

        results: List[ClassificationResult] = []
        for item in items:
            try:
                label = item["label"]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"vLLM /classify item missing 'label': {exc}. Raw item: {str(item)[:200]}") from exc
            probs = item.get("probs", [])
            if not probs:
                log.warning("vLLM /classify item for label '%s' has no probs; treating as score=0.0", label)
            results.append(
                ClassificationResult(
                    label=label,
                    score=max(probs) if probs else 0.0,
                )
            )
        return results


class KServeBackend(_RemoteBackend):
    """KServe v1 inference predict backend.

    Tested against: KServe v1 predict API (``/v1/models/{name}:predict``).
    Handles three ``predictions`` shapes:

    - ``dict``: class-index → probability (``--return_probabilities``)
    - ``int/float``: argmax class index, score assumed 1.0
    - nested ``list``: token-level class indices, flattened and deduplicated

    Raises ``ValueError`` if ``predictions`` key is missing or the prediction
    has an unrecognised type.
    """

    def __init__(self, config: RemoteHFClassifierConfig, http_client: HTTPClient | None = None) -> None:
        super().__init__(config, http_client)
        self._url = f"{config.base_url}/v1/models/{config.model}:predict"

    async def classify(self, text: str) -> List[ClassificationResult]:
        payload: Dict[str, Any] = {"instances": [text]}

        resp = await self._post(self._url, json=payload)
        if resp.status_code != 200:
            raise ValueError(f"KServe predict returned {resp.status_code}: {resp.text[:500]}")
        data = resp.json()

        try:
            predictions = data["predictions"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unexpected KServe predict response structure: {exc}. Raw: {str(data)[:500]}") from exc

        if not predictions:
            return []

        pred = predictions[0]
        if isinstance(pred, dict):
            return [ClassificationResult(label=cls_idx, score=float(score)) for cls_idx, score in pred.items()]
        if isinstance(pred, (int, float)):
            return [ClassificationResult(label=str(int(pred)), score=1.0)]
        if isinstance(pred, list):
            flat = _flatten_ints(pred)
            return [ClassificationResult(label=str(cls), score=1.0) for cls in sorted(set(flat)) if cls != 0]
        raise ValueError(f"Unexpected KServe prediction type: {type(pred).__name__}. Raw: {str(data)[:500]}")


def _flatten_ints(nested: Any) -> List[int]:
    out: List[int] = []
    stack = [nested]
    while stack:
        item = stack.pop()
        if isinstance(item, (int, float)):
            out.append(int(item))
        elif isinstance(item, list):
            stack.extend(item)
        else:
            raise ValueError(f"Unexpected type in KServe prediction list: {type(item).__name__}")
    return out


class FMSBackend(_RemoteBackend):
    """FMS guardrails-detectors ``/api/v1/text/contents`` backend.

    Tested against: FMS guardrails-detectors API v1. Expects response shape::

        [[{"detection_type": "...", "score": float}, ...]]

    Raises ``ValueError`` if the response is not a list-of-lists or detection
    entries lack required keys.
    """

    def __init__(self, config: RemoteHFClassifierConfig, http_client: HTTPClient | None = None) -> None:
        super().__init__(config, http_client)
        self._url = config.base_url + "/api/v1/text/contents"
        self._threshold = config.threshold

    async def classify(self, text: str) -> List[ClassificationResult]:
        payload: Dict[str, Any] = {
            "contents": [text],
            "detector_params": {"threshold": self._threshold},
        }

        resp = await self._post(self._url, json=payload)
        if resp.status_code != 200:
            raise ValueError(f"FMS detectors returned {resp.status_code}: {resp.text[:500]}")
        data = resp.json()

        try:
            (detections,) = data
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Unexpected FMS response structure (expected [[...]] for single content). Raw: {str(data)[:500]}"
            ) from exc

        if not isinstance(detections, list):
            raise ValueError(f"Unexpected FMS response structure (inner element is not a list). Raw: {str(data)[:500]}")
        if not detections:
            return []

        try:
            return [ClassificationResult(label=d["detection_type"], score=d["score"]) for d in detections]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unexpected FMS detection entry structure: {exc}. Raw: {str(data)[:500]}") from exc


_BACKENDS = {
    "local": LocalBackend,
    "vllm": VLLMBackend,
    "kserve": KServeBackend,
    "fms": FMSBackend,
}

_backend_instances: Dict[str, ClassifierBackend] = {}


def get_backend(
    config: HFClassifierConfig,
    name: str = "",
    http_client: HTTPClient | None = None,
    local_executor: LocalExecutor | None = None,
) -> ClassifierBackend:
    """Cache standalone backends; injected runtime resources stay caller-owned."""
    cls = _BACKENDS.get(config.engine)
    if cls is None:
        raise ValueError(f"Unknown hf_classifier engine: '{config.engine}'. Supported: {', '.join(_BACKENDS)}")
    if config.engine == "local" and local_executor is not None:
        return LocalBackend(config, local_executor=local_executor)
    if http_client is not None and config.engine != "local":
        return cls(config, http_client=http_client)
    if http_client is not None:
        log.debug("Ignoring injected HTTP client for local HF classifier backend.")
    cache_key = json.dumps({"name": name, "config": config.model_dump(mode="json")}, sort_keys=True)
    cached = _backend_instances.get(cache_key)
    if cached is not None:
        return cached
    _backend_instances[cache_key] = cls(config)
    return _backend_instances[cache_key]
