"""VertiCue-Bench adapters for SpatialClaw's executor graph (486b1b9925ae)."""
import asyncio
import base64
import functools
import hashlib
import importlib
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from types import FunctionType
from unittest.mock import patch
from urllib.parse import urlsplit

SPATIALCLAW = Path(os.environ.get("SPATIALCLAW_ROOT",
                                 Path(__file__).resolve().parent / "vendor/SpatialClaw")).resolve()
sys.path.insert(0, str(SPATIALCLAW))

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from openai import AsyncOpenAI, BadRequestError
from PIL import Image
from spatial_agent import workflow
from spatial_agent.config import LLMRoleParams, SpatialAgentConfig, set_config
from spatial_agent.llm.system_prompt import MAIN_PROMPT_SECTIONS, build_system_prompt
from spatial_agent.logging_utils.logger import SessionLogger
from spatial_agent.nodes.init_node import _build_show_injection_code
from spatial_agent.state import AgentState

from kernel_isolation import CellTimeout, IsolatedKernel, read_show_markers
from reply_parser import _final_text, parse_program_reply


TRUNCATED = "Output limit reached with no final assistant content."


class TraceLogger(SessionLogger):
    def __init__(self, directory):
        super().__init__(str(directory))
        self.events = []

    def log_step(self, session_id, data):
        super().log_step(session_id, data)
        self.events.append(data)


class LocalModel:
    """SpatialClaw generate() contract, limited to the requested local server and turns."""
    def __init__(self, cfg, trace):
        self.cfg = cfg
        self.trace = trace
        # This endpoint returns the entire completion in one response. Keep the
        # connection bounded while allowing a long generation to finish.
        timeout = httpx.Timeout(60.0, connect=30.0, read=7200.0)
        self.client = AsyncOpenAI(base_url=cfg.llm_base_url, api_key="YOUR_API_KEY", max_retries=0,
                                  timeout=timeout, http_client=httpx.AsyncClient(trust_env=False, timeout=timeout))
        self.calls = 0
        self.usages = []
        self.context_exceeded = False
        self.finish_reason = None

    async def generate(self, messages, role_params, session_id, usage_session_id):
        if self.calls >= self.cfg.max_steps:
            raise RuntimeError("Additional model generation beyond the protocol budget")
        last_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        parts = last_user if isinstance(last_user, list) else [{"type": "text", "text": last_user}]
        text = "\n".join(p["text"] for p in parts if p["type"] == "text")
        images = []
        for part in parts:
            if part["type"] == "image_url":
                header, encoded = part["image_url"]["url"].split(",", 1)
                images.append({"mime_type": header[5:].split(";")[0],
                               "sha256": hashlib.sha256(base64.b64decode(encoded)).hexdigest()})
        params = role_params.to_dict()
        self.finish_reason = None
        self.trace.log_step(session_id, {"event_type": "model_request", "step_index": self.calls,
                                         "generation_params": params,
                                         "last_user_text": text, "last_user_images": images})
        self.calls += 1
        try:
            response = await self.client.chat.completions.create(
                model=self.cfg.llm_model, messages=messages, **params)
        except BadRequestError as exc:
            text = str(exc).lower()
            self.context_exceeded = (getattr(exc, "code", "") == "context_length_exceeded"
                                     or "maximum context length" in text
                                     or "exceeds the model's maximum context" in text)
            raise
        if response.model != self.cfg.llm_model or not response.choices:
            raise RuntimeError(f"Unexpected response from local server (model={response.model!r})")
        choice = response.choices[0]
        self.finish_reason = choice.finish_reason
        usage = response.usage
        self.usages.append(usage)
        self.trace.log_step(session_id, {"event_type": "generation_usage", "step_index": self.calls - 1,
                            "model": response.model, "finish_reason": choice.finish_reason,
                            "prompt_tokens": getattr(usage, "prompt_tokens", None),
                            "completion_tokens": getattr(usage, "completion_tokens", None)})
        # Only the assistant content is the submitted program. Private reasoning
        # never substitutes for empty content.
        return choice.message.content or "", None

    def total_tokens(self, field):
        values = [getattr(u, field, None) for u in self.usages]
        return sum(values) if len(values) == self.calls and all(v is not None for v in values) else None


class GraphInfrastructureError(RuntimeError):
    pass


class ContextLimit(RuntimeError):
    pass


async def _initialize(state: AgentState, config: RunnableConfig):
    cfg = config["configurable"]
    kernel = cfg["kernel_manager"]
    kernel_id = await kernel.start()
    init_code = "\n".join([
        "import math, collections, itertools, functools",
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        "from PIL import Image",
        "from spatial_agent.kernel_types.input_images import InputImages as _InputImages",
        "from spatial_agent.kernel_types.return_answer import ReturnAnswer",
        "from spatial_agent.kernel_types.feedback_module import FeedbackModule as _FeedbackModule",
        f"InputImages = _InputImages({kernel.preview_names!r}, max_edge=None)",
        "feedback = _FeedbackModule('/feedback', enable_sighted_feedback=True)",
        _build_show_injection_code(), cfg["chm_broker"].bootstrap,
    ])
    kernel.set_injection_code(init_code)
    result = await kernel.execute(init_code, timeout=120)
    if result.error:
        raise GraphInfrastructureError(f"Kernel environment failed to initialize: {result.error}")
    return {"kernel_id": kernel_id, "variable_registry": await kernel.get_variables(),
            "messages": [SystemMessage(content=cfg["system_prompt"]),
                         HumanMessage(content=cfg["initial_content"])]}


class _ReplyStep:
    """Per-request validator and logger for the official generation node."""
    def __init__(self, logger, model):
        self.logger = logger
        self.model = model
        self.audit = {}
        self.recovered_body = None

    def validate(self, raw_text):
        self.audit = {"raw_response": raw_text, "parse_path": "format_failure"}
        if self.model.finish_reason == "length" and not _final_text(raw_text).strip():
            self.audit["parse_path"] = "length_truncated"
            raise ValueError(TRUNCATED)
        parsed, path = parse_program_reply(raw_text)
        self.audit["parse_path"] = path
        if path == "single_python_block":
            self.recovered_body = parsed.raw_content
        return parsed

    def log_step(self, session_id, event):
        # Upstream clips raw_response on both success and failure.
        self.logger.log_step(session_id, {**event, **self.audit})


async def _generate(state: AgentState, config: RunnableConfig):
    cfg = config["configurable"]
    step = _ReplyStep(cfg["logger"], cfg["llm_client"])
    upstream = _UPSTREAM_LLM_STEP
    node = FunctionType(upstream.__code__, dict(upstream.__globals__, LLMResponseValidator=step))
    result = await node(state, {**config, "configurable": {**cfg, "logger": step}})
    if step.audit.get("parse_path") == "length_truncated":
        result["last_error_type"] = "length_truncated"
        result["messages"] = [AIMessage(content="[Length limit] " + TRUNCATED),
                              HumanMessage(content="This turn provided no code to execute.")]
    if step.recovered_body is not None:
        result["messages"] = [AIMessage(content=step.recovered_body)]
    if result.get("last_error_type") in ("llm_connection_error", "llm_call_failed"):
        detail = config["configurable"]["logger"].events[-1].get("error", "Model request failed")
        if config["configurable"]["llm_client"].context_exceeded:
            raise ContextLimit(detail)
        raise GraphInfrastructureError(detail)
    return result


async def _execute(state: AgentState, config: RunnableConfig):
    cfg = config["configurable"]
    kernel = cfg["kernel_manager"]
    broker = cfg["chm_broker"]
    step = state["step_count"]
    trace_start = len(broker.trace)
    # Keep the upstream execution node, AST safety checks and visual feedback.
    # Its default image-marker reader resolves paths in the host filesystem.
    # Resolve only shows from this question's private directory instead.
    module = importlib.import_module("spatial_agent.nodes.execute_node")
    safe_reader = functools.partial(read_show_markers, directory=kernel.show_dir,
                                    archive=cfg["show_archive"], step_index=step)
    # Bind a private globals map per invocation. Concurrent runs cannot read
    # one another's image paths or change the official source module.
    upstream = module.execute_node
    node = FunctionType(upstream.__code__, dict(upstream.__globals__, _parse_show_markers=safe_reader))
    kernel.program = (state.get("current_llm_response") or {}).get("code")
    generated_code = kernel.program
    previous_count = kernel.code_executions
    try:
        result = await node(state, config)
    except CellTimeout as exc:
        cfg["logger"].log_step(state["session_id"], {"event_type": "execution",
                               "step_index": step, "code": kernel.program, "error": str(exc)})
        raise
    finally:
        kernel.program = None
        for entry in broker.trace[trace_start:]:
            entry["step_index"] = step
        if kernel.code_executions > previous_count:
            cfg["logger"].log_step(state["session_id"], {"event_type": "code_execution",
                                   "step_index": step, "code": generated_code})
            transport = await kernel.check_sentinel("_ae4_chm_transport_failure")
            if transport is not None:
                cfg["logger"].log_step(state["session_id"], {"event_type": "chm_transport_error",
                                       "step_index": step, "code": generated_code,
                                       "request": transport["request"], "error": transport["error"]})
                raise GraphInfrastructureError(transport["error"])
    if broker.infrastructure_errors:
        raise GraphInfrastructureError("; ".join(broker.infrastructure_errors))
    step_result = result["current_step_result"]
    if state.get("last_error_type") == "length_truncated":
        step_result["error"] = TRUNCATED
    if step_result.get("error"):
        # ReturnAnswer must belong to a successfully completed cell.
        await kernel.clear_sentinel()
    return result


async def _end_budget(state: AgentState, config: RunnableConfig):
    config["configurable"]["logger"].log_step(state["session_id"], {
        "event_type": "termination", "reason": "budget_exhausted", "fallback_method": "none"})
    return {"termination_reason": "budget_exhausted"}


_BUILD_LOCK = threading.Lock()
_UPSTREAM_LLM_STEP = workflow.llm_step_node


@functools.lru_cache(maxsize=1)
def _graph():
    # Compile the pinned graph with narrow entry, terminal and I/O adapters.
    # LangGraph captures these callables at add_node time.
    with _BUILD_LOCK, patch.multiple(workflow, init_node=_initialize, llm_step_node=_generate,
                                     execute_node=_execute, force_terminate=_end_budget):
        return workflow.SpatialAgentWorkflow._build_graph(None)


def _config(settings):
    executor, turns = settings["executor_type"], settings["max_steps"]
    if (executor, turns) not in {("single_pass", 1), ("code", 5)}:
        raise ValueError("Expected single-pass/1 or code/5")
    if (settings["model"], settings["temperature"], settings["presence_penalty"],
        settings["max_tokens"], settings["enable_planning"], settings["enable_reflection"]) != (
            "Qwen/Qwen3.5-9B", 0, 1.5, 32768, False, False):
        raise ValueError("The common model and generation settings differ from the frozen protocol")
    url = urlsplit(settings["base_url"])
    if url.scheme != "http" or url.hostname != "127.0.0.1" or url.path.rstrip("/") != "/v1":
        raise ValueError("Expected the local VertiCue-Bench vLLM endpoint")
    # The upstream robotics/video sections advertise disabled tools; keep its
    # response contract and answer format, and replace only experiment content.
    sections = {"response_format", "return_answer", "workflow"}
    return SpatialAgentConfig(
        llm_model=settings["model"], llm_base_url=settings["base_url"], llm_api_key="EMPTY",
        main_params=LLMRoleParams(max_tokens=settings["max_tokens"], temperature=settings["temperature"],
                                  presence_penalty=settings["presence_penalty"]),
        executor_type=executor, max_steps=turns, max_failures=turns, max_tool_calls=-1,
        enable_planning=False, enable_reflection=False, tools_to_use=[], show_image_labels=False,
        image_max_long_edge=None, timeout_sec=settings["timeout_sec"], generate_report=False,
        prompt_section_ablations={"exclude": sorted(MAIN_PROMPT_SECTIONS - sections),
                                  "override": {"workflow": settings["prompt_file"]}})


def verify_backend_budget(settings):
    """Ask the live vLLM chat renderer for its effective engine parameters without generating."""
    cfg = _config(settings)
    sent = cfg.main_params.to_dict()
    payload = {"model": cfg.llm_model, "messages": [{"role": "user", "content": "Hello."}], **sent}
    with httpx.Client(trust_env=False, timeout=30) as client:
        response = client.post(cfg.llm_base_url + "/chat/completions/render", json=payload)
        response.raise_for_status()
        rendered = response.json()
    effective = {key: rendered["sampling_params"][key] for key in sent}
    if rendered["model"] != cfg.llm_model or effective != sent:
        raise RuntimeError(f"Backend sampling parameters differ: sent={sent}, effective={effective}")
    return {"model": cfg.llm_model, "sent": sent, "effective": effective,
            "endpoint": "/v1/chat/completions/render", "model_generations": 0}


def _initial_state(session, question, cfg, num_images):
    return {"session_id": session, "sample_id": session, "instruction": question,
            "input_metadata": {"num_images": num_images}, "messages": [], "step_count": 0,
            "failure_count": 0, "total_tool_calls": 0, "total_show_images": 0,
            "max_steps": cfg.max_steps, "max_failures": cfg.max_failures, "max_tool_calls": -1,
            "kernel_id": None, "variable_registry": {}, "current_llm_response": None,
            "current_step_result": None, "last_error_type": None, "final_answer": None,
            "termination_reason": None, "plan": None, "checklist": [],
            "answer_block_count": 0, "total_answer_attempts": 0}


def _inputs(question, image_paths):
    content = [{"type": "text", "text": question}]
    digests = []
    for path in image_paths:
        raw = Path(path).read_bytes()
        with Image.open(path) as im:
            media = Image.MIME[im.format]
            digests.append({"sha256": hashlib.sha256(raw).hexdigest(), "width": im.width,
                            "height": im.height, "mime_type": media})
        content.append({"type": "image_url", "image_url": {
            "url": "data:" + media + ";base64," + base64.b64encode(raw).decode("ascii")}})
    return content, digests


async def _run_one(question, image_paths, config, work_dir, broker, session_id):
    start = time.monotonic()
    cfg = _config(config)
    if broker.budget != config["tool_budget"] or not image_paths:
        raise ValueError("Expected the configured question budget and original preview")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id):
        raise ValueError("Unexpected session identifier")
    logger = TraceLogger(work_dir)
    session_dir = Path(logger.get_session_dir(session_id))
    model = LocalModel(cfg, logger)
    content, digests = _inputs(question, image_paths)
    with _BUILD_LOCK:
        set_config(cfg)
        prompt = build_system_prompt({"num_images": len(image_paths)},
                                     key_frame_indices=list(range(len(image_paths))))
    prompt += ("\n\nInputImages is the ordered list of original previews. InputImages[0].image "
               "is the first PIL image. NumPy (np), PIL.Image and matplotlib.pyplot (plt) are available. "
               "show(image) and plt.show() display an image in the next step's feedback.\n\n" +
               broker.instructions)
    logger.log_step(session_id, {"event_type": "input", "system_prompt": prompt,
                                 "question": question, "previews": digests})
    status, answer, error = "infrastructure_error", None, None
    kernel = None
    try:
        # A short IPC socket path is required by AF_UNIX on Linux.
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="ae4-k-") as tmp:
            kernel = IsolatedKernel(SPATIALCLAW, Path(tmp), image_paths,
                                    broker.socket_path, cfg.timeout_sec)
            opts = {"kernel_manager": kernel, "llm_client": model, "logger": logger,
                    "chm_broker": broker, "show_archive": session_dir / "show_images",
                    "system_prompt": prompt, "initial_content": content, "agent_config": cfg}
            try:
                end = await _graph().ainvoke(
                    _initial_state(session_id, question, cfg, len(image_paths)),
                    config={"recursion_limit": 6*cfg.max_steps + 30, "configurable": opts})
            finally:
                await kernel.shutdown()
        final = end.get("final_answer")
        if final:
            answer = final["text"]
            status = "submitted"
        elif end.get("last_error_type") == "length_truncated":
            status, error = "length_truncated", TRUNCATED
        elif end.get("current_step_result", {}).get("error"):
            status, error = "program_failure", end["current_step_result"]["error"]
        else:
            status, error = "submission_failure", "step budget exhausted without ReturnAnswer"
    except (CellTimeout, ContextLimit) as exc:
        status, error = "program_failure", str(exc)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        await model.client.close()
    return {"status": status, "final_answer": answer, "error": error,
            "trajectory": logger.events, "tool_trace": broker.trace, "tool_calls": len(broker.trace),
            "successful_tool_calls": sum(e.get("result", {}).get("success") is True for e in broker.trace),
            "model_requests": model.calls, "code_executions": kernel.code_executions if kernel else 0,
            "length_truncated_responses": sum(e.get("parse_path") == "length_truncated" for e in logger.events),
            "chm_queries": len(broker.trace),
            "denied_over_budget": broker.denied_over_budget, "steps": model.calls,
            "output_tokens": model.total_tokens("completion_tokens"), "input_tokens": model.total_tokens("prompt_tokens"),
            "elapsed_seconds": time.monotonic() - start}


def run_one(*, question, image_paths, config, work_dir, broker, session_id):
    return asyncio.run(_run_one(question, image_paths, config, work_dir, broker, session_id))
