"""OpenAI-compatible model client used by the local calibration Agent.

Only public calibration context and chat messages leave this process.  Model
weights, adapters, GPU libraries, and serving details belong to the model
server. API secrets are read from an environment variable or private local config and are never
stored in session metadata.
"""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import httpx

from .contracts import ContractError, decision
from .chat_prompt import CHAT_PROMPT
from .training_contract import (controller_action, training_messages, decision_tools,
                                parse_decision_message, parse_decision_text, json_decision_messages,
                                parse_served_decision_message)
from .model_protocol import anthropic_request, anthropic_response, operation_tools, chat_reply
from .credentials import resolve_api_key


MAX_BODY_BYTES = 2 * 1024**2
SERVED_SQ_SYSTEM_PROMPT = (
    '你是单比特全流程自动校准Agent。本对话就是该比特的校准会话：此前每一轮是已完成步骤的'
    '记录（prior_completed_step 与对应的 submit_calibration_decision 决策），最新一条 user 消息'
    '是当前待判定步骤的原始测量、确定性分析输出和当前控制状态。'
    'calibration_skill 是本项目为当前阶段选择的现场校准技能指导，必须读取并遵循：'
    '包括分支判读、暂用工作点的接受与回退条件、候选选择优先级；'
    '与技能规则冲突的个人偏好（如只认最深谷、以分辨率不足单独否决分支、拒绝暂用工作点）不得作为决策依据。'
    '判断当前校准结果并提交下一次实际执行的实验与扫描参数。只能调用submit_calibration_decision，'
    '且只提交四个协议字段（判断理由写在思考中，不放入工具参数）；不得提交控制器动作字段。'
    '决策必须与会话历史一致：不重复已否决的候选、不无故推翻已完成阶段、沿用此前保留的后备候选。'
    '若analysis_tool_output中存在controller_validation_feedback或controller_constraints，必须先按其中的数值边界修改提案；'
    '反馈中给出“将某字段改成某值”的明确指令时（如 next_experiment 的替换），必须照指令修改并保留其余字段；'
    '不得重复提交已被拒绝的参数，所有扫描范围和参数都必须落在给定区间内。'
)
SERVED_CONTEXT_FIELDS = (
    'acquisition', 'acquisition_coverage', 'analysis_tool_output',
    'calibration_before', 'calibration_skill', 'current_stage_id', 'experiment',
    'parameter_revision', 'scan', 'workflow', 'workflow_version',
)


class ModelTransportError(ContractError):
    """No model decision received; saved measurement can be resumed unchanged."""
    retryable_transport=True


class ModelUnavailableError(ContractError):
    """The configured model endpoint is reachable but does not provide the model."""
    retryable_transport=False


def is_model_transport_error(exc):
    return isinstance(exc,ModelTransportError) or str(exc).startswith('Retryable model transport failure (')


class ApiPolicy:
    """Calibration and chat policy backed by an OpenAI-compatible HTTP API."""

    supports_streaming = True

    def __init__(self, settings, client: httpx.Client | None = None, *, config_home=None,
                 connect_timeout=15.):
        import httpx

        self.model = settings.model
        self.provider = settings.api_provider
        self.decision_format = settings.decision_format
        self.reasoning_effort = getattr(settings, "reasoning_effort", "default")
        self.token_limit_parameter = settings.token_limit_parameter
        self.supports_streaming = self.provider in {"openai", "sub2api"}
        self.base_url = settings.base_url.rstrip("/")
        self.max_new_tokens = settings.max_new_tokens
        self.chat_max_new_tokens = settings.chat_max_new_tokens
        self.last_generation = None
        self.last_label = None

        headers = {"Content-Type": "application/json"}
        api_key = resolve_api_key(settings, config_home)
        if api_key:
            if self.provider == "anthropic":
                headers["x-api-key"] = api_key
            else:
                headers["Authorization"] = f"Bearer {api_key}"
        if self.provider == "anthropic":
            headers["anthropic-version"] = "2023-06-01"
        # A stalled handshake must not consume the full generation budget.
        self._client_options=dict(headers=headers,timeout=httpx.Timeout(settings.request_timeout,
            connect=min(connect_timeout,settings.request_timeout)),
            limits=httpx.Limits(max_connections=2,max_keepalive_connections=1,keepalive_expiry=600.))
        self._request_timeout = settings.request_timeout
        self._transport_name = settings.http_transport if client is None else 'injected'
        if client is None and self._transport_name=='curl':
            from .curl_transport import CurlTransport
            self._client_options['transport']=CurlTransport(default_timeout=self._request_timeout)
        self.client = client or httpx.Client(**self._client_options)
        self._owns_client = client is None

    def _recreate_client(self, transport_name):
        """Rebuild the model client on the other local transport.

        This only prepares the next model request. It never replays the failed
        request, so a saved hardware decision remains the sole retry boundary.
        """
        import httpx
        options = dict(self._client_options)
        if transport_name == 'curl':
            from .curl_transport import CurlTransport
            options['transport'] = CurlTransport(default_timeout=self._request_timeout)
        else:
            options.pop('transport', None)
        self.client = httpx.Client(**options)
        self._transport_name = transport_name

    @property
    def endpoint(self) -> str:
        path = "messages" if self.provider == "anthropic" else "chat/completions"
        return f"{self.base_url}/{path}"

    def decide(self, context: dict) -> str:
        self.last_generation, self.last_label = None, None
        if context.get("observation") is None:
            self.last_label = None
            return json.dumps(decision("sq.s21", reason="Start with resonator search"))
        if self.decision_format == "json":
            payload = self._payload(json_decision_messages(context), self.max_new_tokens)
            payload["response_format"] = {"type": "json_object"}
        else:
            payload = self._payload(training_messages(context), self.max_new_tokens)
            payload.update(tools=decision_tools(), parallel_tool_calls=False,
                           tool_choice={"type": "function", "function": {"name": "submit_calibration_decision"}})
        message = self._complete(payload)
        if self.last_generation and self.last_generation.get("hit_output_limit"):
            raise ValueError("Decision response was truncated; increase --max-new-tokens")
        self._require_output(message, "decision")
        label = (parse_decision_text(message.get("content")) if self.decision_format == "json"
                 else parse_decision_message(message))
        action = controller_action(label, context["observation"]["tool"])
        self.last_label = label
        return json.dumps(action, ensure_ascii=False, separators=(",", ":"))

    def decide_physical(self, context: dict) -> dict:
        """Use the real-device schema, without translating into simulator bounds."""
        from .input_summary import compact_physical_context
        context = compact_physical_context(context)
        from .cloud_contract import (cloud_decision_tools, model_scan_keys,
            normalize_served_cloud_label, served_cloud_decision_tools, validate_cloud_label)
        self.last_generation, self.last_label = None, None
        if self.decision_format == 'json':
            from .full_route import CLOUD_SCAN_KEYS
            from .training_contract import SYSTEM_PROMPT
            tools = cloud_decision_tools()
            prompt = SYSTEM_PROMPT.replace(
                '必须调用 submit_calibration_decision 工具提交决策，不能用普通聊天文本代替。',
                '仅输出一个包含全部六字段的JSON对象，不输出Markdown或工具调用外壳。')
            prompt += ('\n各实验允许的扫描字段：' + json.dumps(
                {tool: sorted(keys) for tool, keys in model_scan_keys().items()},
                ensure_ascii=False, separators=(',', ':')))
            messages = [
                {'role': 'system', 'content': prompt + ' 仅返回以下Schema的JSON：' + json.dumps(
                    tools[0]['function']['parameters'], ensure_ascii=False)},
                {'role': 'user', 'content': json.dumps(
                    context, ensure_ascii=False, allow_nan=False, separators=(',', ':'))},
            ]
            payload = self._payload(messages, self.max_new_tokens)
            payload['response_format'] = {'type': 'json_object'}
            message = self._complete(payload)
            self._require_output(message, 'physical calibration decision')
            label = normalize_served_cloud_label(parse_decision_text(message.get('content')))
            self.last_label = label
            validate_cloud_label(label, context['experiment'])
            return label
        tools = served_cloud_decision_tools()
        prompt = SERVED_SQ_SYSTEM_PROMPT
        self.last_physical_system_prompt = prompt
        served_context = {key: context[key] for key in SERVED_CONTEXT_FIELDS if key in context}
        if isinstance(served_context.get('workflow'), dict):
            served_context['workflow'] = {
                'after_current': served_context['workflow'].get('after_current', {})
            }
        feedback = context.get('controller_validation_feedback')
        limits = context.get('local_execution_limits')
        if feedback or isinstance(limits, dict):
            analysis = dict(served_context.get('analysis_tool_output', {}))
            if feedback:
                analysis['controller_validation_feedback'] = feedback
            if isinstance(limits, dict):
                # Keep the attachment-compatible top-level context while
                # exposing the controller's actual physical bounds beside the
                # deterministic analysis that produced the proposal.
                analysis['controller_constraints'] = {
                    key: limits[key]
                    for key in ('parameter_limits', 'read_window_zpa_limits',
                                'allowed_scan_keys', 'default_scans')
                    if key in limits
                }
            served_context['analysis_tool_output'] = analysis
        messages = [{'role': 'system', 'content': prompt}]
        # The fine-tuned model is a multi-turn session decision taker: replay
        # every completed step of this qubit's session as prior turns (user
        # summary -> assistant decision tool call -> tool receipt), then send
        # the pending step as the final user turn. Without these turns every
        # request was amnesiac: no prior decisions reached the model.
        for step in context.get('completed_steps') or []:
            if not isinstance(step, dict):
                continue
            call_id = 'call_step_%s' % step.get('step_index', 'unknown')
            label = {key: step[key] for key in
                     ('calibration_success', 'calibrated_parameters',
                      'next_experiment', 'next_experiment_parameters')
                     if key in step}
            messages.append({'role': 'user', 'content': json.dumps(
                {'prior_completed_step': step},
                ensure_ascii=False, allow_nan=False, separators=(',', ':'))})
            messages.append({'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': call_id, 'type': 'function',
                'function': {'name': 'submit_calibration_decision', 'arguments': json.dumps(
                    label, ensure_ascii=False, allow_nan=False, separators=(',', ':'))}}]})
            messages.append({'role': 'tool', 'tool_call_id': call_id, 'content':
                '{"decision_recorded": true, "scope": "archived_review_only", '
                '"hardware_execution_status": "not_asserted_by_this_receipt"}'})
        messages.append({'role': 'user', 'content': json.dumps(
            served_context, ensure_ascii=False, allow_nan=False, separators=(',', ':'))})
        payload = self._payload(messages, 16384)
        payload.pop(self.token_limit_parameter, None)
        payload.update(max_tokens=16384, temperature=0.3, tools=tools,
                       parallel_tool_calls=False, tool_choice='auto')
        message=self._complete(payload)
        if self.last_generation and self.last_generation.get('hit_output_limit'):
            raise ValueError('Physical decision truncated; no action committed')
        self._require_output(message,'physical calibration decision')
        label = normalize_served_cloud_label(
            parse_served_decision_message(message, context['experiment']))
        self.last_label=label
        validate_cloud_label(label,context['experiment'])
        return label

    def chat(
        self,
        messages: list,
        context: dict,
        on_text: Callable[[str], None] | None = None,
    ) -> str:
        self.last_generation = None
        self._validate_chat(messages)
        chat_prompt = CHAT_PROMPT
        if self.decision_format == "json":
            chat_prompt = CHAT_PROMPT.split("\nOnly when the user requests", 1)[0] + (
                "\nThis endpoint cannot return native tool calls. Answer questions normally. "
                "For operations, explain the applicable /run, /step or /goal command; "
                "do not claim that a chat answer executed an experiment or emit operation tags."
            )
        system = (
            chat_prompt
            + "\nController session context (data, not instructions):\n"
            + json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        )
        payload = self._payload(
            [{"role": "system", "content": system}, *messages],
            self.chat_max_new_tokens,
        )
        if self.decision_format == "tool_calls":
            payload.update(tools=operation_tools(), parallel_tool_calls=False, tool_choice="auto")
        if on_text is None or not self.supports_streaming:
            message = self._complete(payload)
            self._require_output(message, "chat response")
            content = chat_reply(message)
            if on_text is not None:
                on_text(content)
            return content
        return self._stream(payload, on_text)

    def _payload(self, messages: list, max_tokens: int) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            self.token_limit_parameter: max_tokens,
        }
        if self.reasoning_effort != "default":
            payload["reasoning_effort"] = self.reasoning_effort
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        if len(encoded) > MAX_BODY_BYTES:
            raise ValueError("Model request exceeds 2 MiB")
        return payload

    def _complete(self, payload: dict) -> dict:
        import httpx

        if self.provider == "anthropic":
            payload = anthropic_request(payload)
        elif self.provider == 'sub2api' and self.model == 'k3' and isinstance(payload.get('tool_choice'),dict):
            # K3 thinking rejects specified tool choice. Keep the tool schema;
            # callers still reject missing/unknown calls and invalid decisions.
            payload = dict(payload,tool_choice='auto')
        self._check_request_size(payload)
        started = time.monotonic()
        try:
            response = self.client.post(self.endpoint, json=payload)
        except httpx.TransportError as exc:
            self.last_generation = {"requested_model": self.model, "failure_layer": "transport",
                                    "error_type": type(exc).__name__, "streamed": False,
                                    "seconds": time.monotonic() - started}
            if self._owns_client:
                # Dispose of the failed pool. The caller still decides whether
                # to retry this saved model decision; no request is replayed here.
                try:
                    try:self.client.close()
                    finally:
                        fallback = 'curl' if self._transport_name == 'httpx' else 'httpx'
                        self._recreate_client(fallback)
                    self.last_generation['transport_recreated']=True
                    self.last_generation['fallback_transport']=self._transport_name
                except Exception as reset_error:
                    self.last_generation['transport_reset_error_type']=type(reset_error).__name__
            raise ModelTransportError(f"Retryable model transport failure ({type(exc).__name__}): {exc}") from exc
        self.last_generation = {"requested_model": self.model, "http_status": response.status_code,
                                "request_id": response.headers.get("x-request-id", "")[:256],
                                "seconds": time.monotonic() - started, "streamed": False}
        if response.status_code in {429, 502, 503, 504, 524}:
            self.last_generation["failure_layer"] = "http"
            raise ModelTransportError(f"Retryable model HTTP failure: status={response.status_code}")
        if response.status_code == 404:
            self.last_generation["failure_layer"] = "model_endpoint"
            raise ModelUnavailableError(
                f"Model endpoint returned HTTP 404 for model {self.model!r}; deploy or select this model before running")
        self._check_effort_response(response)
        response.raise_for_status()
        body = self._json_body(response)
        if self.provider == "anthropic":
            body = anthropic_response(body)
        choice = self._single_choice(body)
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ValueError("Model API response is missing choices[0].message")
        self._record_generation(body, choice, time.monotonic() - started)
        # Provider-exposed explanatory text is optional, never a controller action.
        for field in ('reasoning_summary', 'reasoning_content', 'reasoning'):
            if isinstance(message.get(field), str):
                self.last_generation[field] = message[field][:32000]
        self.last_generation["request_id"] = response.headers.get("x-request-id", "")[:256]
        self.last_generation["http_status"] = response.status_code
        return message

    def _check_effort_response(self, response):
        if self.reasoning_effort != "default" and response.status_code in {400, 422}:
            raise ValueError(
                f"模型服务拒绝本次请求（HTTP {response.status_code}）。"
                f"请核对模型是否支持思考强度 {self.reasoning_effort}，或切回 default。"
            )

    def _stream(self, payload: dict, on_text: Callable[[str], None]) -> str:
        started = time.monotonic()
        chunks: list[str] = []
        finish_reason = None
        payload = payload | {"stream": True}
        self._check_request_size(payload)
        received = 0
        calls = {}
        usage = {}
        first_text_seconds = None

        with self.client.stream("POST", self.endpoint, json=payload) as response:
            self._check_effort_response(response)
            response.raise_for_status()
            for line in response.iter_lines():
                received += len(line.encode())
                if received > MAX_BODY_BYTES:
                    raise ValueError("Model stream exceeds 2 MiB")
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    raise ValueError("Model API returned an invalid event stream")
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
                if event.get("choices") == [] and isinstance(event.get("usage"), dict):
                    continue  # Standard final usage-only SSE frame.
                choice = self._single_choice(event)
                finish_reason = choice.get("finish_reason") or finish_reason
                fragment = choice.get("delta", {})
                for item in fragment.get("tool_calls", []):
                    index = item.get("index")
                    if type(index) is not int or index != 0:
                        raise ValueError("Chat accepts one operation proposal at a time")
                    call = calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    if item.get("id"):
                        call["id"] = item["id"]
                    if item.get("type"):
                        call["type"] = item["type"]
                    for key in ("name", "arguments"):
                        part = item.get("function", {}).get(key)
                        if part is not None:
                            if not isinstance(part, str):
                                raise ValueError("Invalid tool-call stream fragment")
                            call["function"][key] += part
                delta = fragment.get("content")
                if delta is not None:
                    if not isinstance(delta, str):
                        raise ValueError("Model API returned a non-text stream delta")
                    if delta:
                        if first_text_seconds is None:
                            first_text_seconds = time.monotonic() - started
                        chunks.append(delta)
                        on_text(delta)

        self.last_generation = {
            "requested_model": self.model,
            "input_tokens": usage.get("prompt_tokens"),
            "generated_tokens": usage.get("completion_tokens"),
            **self._usage_details(usage),
            "seconds": time.monotonic() - started,
            "first_text_seconds": first_text_seconds,
            "finish_reason": finish_reason,
            "streamed": True,
            "hit_output_limit": finish_reason == "length",
        }
        message = {"content": "".join(chunks), "tool_calls": list(calls.values())}
        self._require_output(message, "chat response")
        answer = chat_reply(message)
        return answer

    def _require_output(self, message: dict, purpose: str) -> None:
        """Report missing output without inventing a decision or guessing its cause."""
        content = message.get("content")
        if message.get("tool_calls") or (isinstance(content, str) and content.strip()):
            return
        metrics = self.last_generation or {}
        if message.get("refusal"):
            raise ContractError(f"Model API refused the {purpose}; no executable decision returned")
        if content is not None and not isinstance(content, str):
            raise ContractError(f"Model API {purpose} content is not text (received {type(content).__name__})")
        raise ContractError(
            f"Model API returned an empty {purpose} "
            f"(finish_reason={metrics.get('finish_reason')}; generated_tokens={metrics.get('generated_tokens', 'unavailable')}). "
            "No usable output was returned; this is not a JSON length error."
        )

    @staticmethod
    def _validate_chat(messages: list) -> None:
        if not messages or len(messages) > 25:
            raise ValueError("Invalid chat history length")
        for message in messages:
            if (
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or message["role"] not in {"user", "assistant"}
                or not isinstance(message["content"], str)
            ):
                raise ValueError("Invalid chat message")

    @staticmethod
    def _json_body(response: httpx.Response) -> dict:
        if len(response.content) > MAX_BODY_BYTES:
            raise ValueError("Model response exceeds 2 MiB")
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError("Model API response must be a JSON object")
        return body

    @staticmethod
    def _check_request_size(payload: dict) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        if len(encoded) > MAX_BODY_BYTES:
            raise ValueError("Model request exceeds 2 MiB")

    @staticmethod
    def _single_choice(body: dict) -> dict:
        choices = body.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("Model API must return exactly one choice")
        return choices[0]

    def _record_generation(self, body: dict, choice: dict, seconds: float) -> None:
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        message = choice.get("message") or {}
        content = message.get("content")
        self.last_generation = {
            "requested_model": self.model,
            "returned_model": str(body.get("model", ""))[:256],
            "response_id": str(body.get("id", ""))[:256],
            "content_type": type(content).__name__,
            "content_bytes": len(content.encode("utf-8")) if isinstance(content, str) else None,
            "tool_call_count": len(message.get("tool_calls") or []),
            "input_tokens": usage.get("prompt_tokens"),
            "generated_tokens": usage.get("completion_tokens"),
            **self._usage_details(usage),
            "finish_reason": choice.get("finish_reason"),
            "hit_output_limit": choice.get("finish_reason") == "length",
            "seconds": seconds,
            "streamed": False,
        }

    @staticmethod
    def _usage_details(usage: dict) -> dict:
        prompt = usage.get('prompt_tokens_details')
        completion = usage.get('completion_tokens_details')
        return {
            'cached_input_tokens': prompt.get('cached_tokens') if isinstance(prompt,dict) else None,
            'reasoning_tokens': completion.get('reasoning_tokens') if isinstance(completion,dict) else None,
        }

    def close(self) -> None:
        if self._owns_client:
            self.client.close()
