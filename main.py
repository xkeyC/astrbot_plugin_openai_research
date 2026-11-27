"""AstrBotX plugin: web research by an OpenAI model with its hosted web search
(Responses API), the default research tool; deepseek_research covers
Chinese-language sources."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from astrbot.api import FunctionTool, logger
from astrbot.api.star import Context, Star, register

from .research import (
    OpenAIResearch,
    build_request,
    format_report,
    long_report,
    parse_response,
    parse_time_range,
    save_code,
)

# Reports over result_max_chars are saved whole here, in the chat's sandbox.
SANDBOX_ROOT = "/tmp/openai_research"

# Seconds the call leaves before a tool_call_timeout that cancels it.
TIMEOUT_MARGIN_S = 10
MIN_TIMEOUT_S = 30


@dataclass
class OpenAIResearchTool(FunctionTool):
    """``openai_research``. A FunctionTool rather than an ``llm_tool`` handler:
    only ``call`` gets the run context, which says whether this run cancels a
    tool at its timeout."""

    name: str = "openai_research"
    description: str = (
        "Research a topic on the web and return a cited report: an OpenAI model "
        "searches and reads pages itself (OpenAI web search) and answers, usually "
        "in 20-60 seconds. The default research tool: use it first, for any topic "
        "and language, Chinese included. Only when it cannot find information "
        "published in Chinese (Chinese sites and news, Tieba, Bilibili, Weibo, "
        "Zhihu), try deepseek_research."
    )
    parameters: dict = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "What to research: the question or topic.",
                },
                "instruction": {
                    "type": "string",
                    "description": "What the report should answer or contain, its "
                    "focus and format.",
                },
                "time_range": {
                    "type": "string",
                    "description": "Optional. Publication time of sources: 7d / 2w "
                    "/ 3m / 1y or day / week / month / year (until today), a date such as 2025 or 2025-06-01 "
                    "(from then on), or A..B such as 2025-01-01..2025-06-30.",
                },
                "domains": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional. Search only these sites, such as "
                    "github.com.",
                },
            },
            "required": ["question"],
        }
    )
    plugin: Any = None

    async def call(self, context: Any, **kwargs: Any) -> str:
        # Runs that offer astrbot_tool_task keep a tool past its timeout and
        # let the model decide; every other run cancels it there.
        cancel_after = None
        if getattr(context, "tool_tasks", False) is not True:
            cancel_after = int(getattr(context, "tool_call_timeout", 0) or 120)
        return await self.plugin.research(
            context.context.event,
            cancel_after_s=cancel_after,
            question=str(kwargs.get("question") or ""),
            instruction=str(kwargs.get("instruction") or ""),
            time_range=str(kwargs.get("time_range") or ""),
            domains=kwargs.get("domains"),
        )


@register(
    "openai_research",
    "xkeyC",
    "Web research by an OpenAI model with its hosted web search",
    "0.1.4",
)
class OpenAIResearchPlugin(Star):
    def __init__(self, context: Context, config: dict) -> None:
        super().__init__(context)
        self.config = config
        self.client = OpenAIResearch(
            str(config.get("api_key") or "").strip(),
            str(config.get("base_url") or "https://api.openai.com/v1"),
            str(config.get("proxy") or "").strip(),
        )
        self.context.add_llm_tools(OpenAIResearchTool(plugin=self))

    async def terminate(self) -> None:
        await self.client.close()

    async def research(
        self,
        event: Any,
        *,
        cancel_after_s: int | None,
        question: str,
        instruction: str = "",
        time_range: str = "",
        domains: list[str] | None = None,
    ) -> str:
        """Run one research request for ``openai_research``.

        Args:
            event: The message event the tool call belongs to.
            cancel_after_s: The tool_call_timeout that cancels this call, or
                None when the run keeps it going past that (tool tasks).
            question: What to research.
            instruction: What the report should answer.
            time_range: The publication time range, see ``parse_time_range``.
            domains: Sites to search only.

        Returns:
            The report, or why there is none.
        """
        if not self.client.api_key:
            return "openai_research 未配置 API Key，请在插件配置里填写。"
        if not question.strip():
            return "openai_research 需要 question：要调研的问题或主题。"
        try:
            after, before = parse_time_range(time_range, date.today())
        except ValueError as e:
            return (
                f"time_range 无法识别（{e}）：请用 7d / 2w / 3m / 1y、2025-06-01 "
                "或 2025-01-01..2025-06-30。"
            )
        idle = float(self.config.get("idle_timeout_s") or 90)
        deadline = None
        if cancel_after_s is not None:
            # Cancelled there, the answer would be lost: give up before.
            deadline = max(
                float(MIN_TIMEOUT_S), float(cancel_after_s - TIMEOUT_MARGIN_S)
            )
        report_chars = int(self.config.get("result_max_chars") or 8000)
        model = str(self.config.get("model") or "gpt-6.1-terra")
        body = build_request(
            model=model,
            question=question,
            instruction=instruction,
            after=after,
            before=before,
            domains=[str(d).strip() for d in domains or [] if str(d).strip()],
            today=date.today(),
            reasoning_effort=str(self.config.get("reasoning_effort") or "low"),
            search_context_size=str(self.config.get("search_context_size") or ""),
            search_mode=str(self.config.get("search_mode") or "live"),
            report_chars=int(report_chars * 0.8),
        )
        started = time.monotonic()
        try:
            data = await self.client.create(body, idle, deadline)
        except Exception as e:  # noqa: BLE001 - the calling agent gets the reason
            logger.warning(
                "openai_research failed after %.0fs: %s", time.monotonic() - started, e
            )
            return f"openai_research 失败：{e!s}"
        text, sources, queries = parse_response(data)
        elapsed = time.monotonic() - started
        usage = data.get("usage") or {}
        logger.info(
            "openai_research: %.0fs, model=%s, %d searches, %d sources, tokens in=%s out=%s",
            elapsed,
            model,
            len(queries),
            len(sources),
            usage.get("input_tokens"),
            usage.get("output_tokens"),
        )
        report = format_report(text, sources, queries, elapsed)
        if len(report) <= report_chars:
            return report
        # Not cut: the whole report goes to the sandbox, the agent reads on.
        path = f"{SANDBOX_ROOT}/{uuid.uuid4().hex[:12]}/report.md"
        saved = await self._save(event, path, report)
        return long_report(report, report_chars, path if saved else None)

    async def _save(self, event: Any, path: str, text: str) -> bool:
        """Writes a file in the chat's sandbox, when it has one."""
        umo = getattr(event, "unified_msg_origin", "")
        cfg = self.context.get_config(umo=umo) if umo else {}
        if cfg.get("provider_settings", {}).get("computer_use_runtime") != "sandbox":
            return False
        from astrbot.core.computer.computer_client import get_booter

        nonce = uuid.uuid4().hex[:12]
        try:
            booter = await get_booter(self.context, umo)
            result = await booter.python.exec(save_code(path, text, nonce), timeout=60)
        except Exception as e:  # noqa: BLE001 - the report is still returned
            logger.warning("openai_research: saving %s failed: %s", path, e)
            return False
        output = str((result or {}).get("output") or "")
        if f"@@OAR@@{nonce}@@" in output:
            return True
        logger.warning("openai_research: saving %s failed: %s", path, result)
        return False
