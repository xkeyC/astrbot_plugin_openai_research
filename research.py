"""One research request answered by an OpenAI model with its hosted web search.

The model searches and reads pages itself (Responses API ``web_search`` tool),
so a request is a single API call; this module builds it and turns the answer
and its URL citations into a report.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from datetime import date, timedelta
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import aiohttp

JsonObject = dict[str, Any]

logger = logging.getLogger("astrbot")

# Statuses worth one more try after a pause.
RETRY_STATUSES = (408, 429, 500, 502, 503, 504)

# Pauses before each new try of an overloaded API ("Our servers are currently
# overloaded. Please try again later."), whenever in the call it says so.
OVERLOAD_DELAYS_S = (3.0, 6.0, 12.0, 24.0)


def is_overloaded(text: str) -> bool:
    """Whether an API error says to try again later (``server_is_overloaded``)."""
    text = text.lower()
    return "overloaded" in text or "try again later" in text


SEARCH_MODES: dict[str, JsonObject] = {
    "live": {"external_web_access": True},
    "cached": {"external_web_access": False},
    "indexed": {"external_web_access": True, "indexed_web_access": True},
}

INSTRUCTIONS = """You are a web research assistant. Use web search to answer the \
research task with current, verifiable information. Search several times with focused \
queries where useful (English and the task's language), prefer primary and recent \
sources, and check facts that matter in a second source.

Write the report in the task instruction's language (Chinese when unclear): answer the \
instruction directly first, then the supporting findings, concise, at most \
{report_chars} characters. Cite sources inline. Say what you could not find or verify."""


def parse_time_range(text: str, today: date) -> tuple[str, str]:
    """Turn a time range into (after, before) dates for the prompt.

    Accepts ``7d`` / ``2w`` / ``3m`` / ``1y`` (that long until today; also
    ``day`` / ``week`` / ``month`` / ``year``, optionally ``past``-prefixed), a date
    (``2025``, ``2025-06``, ``2025-06-01``; from then on) or ``A..B`` with
    either side left open.

    Args:
        text: The range as the caller wrote it; empty means none.
        today: The date relative ranges end on.

    Returns:
        ``(after, before)``, each "" when open.

    Raises:
        ValueError: The text is none of the forms above.
    """
    t = text.strip().lower().replace(" ", "").replace("_", "")
    if not t:
        return "", ""
    # Words models write for a recent window.
    t = re.sub(r"^(past|last)", "", t) or t
    t = {
        "day": "1d",
        "today": "1d",
        "24h": "1d",
        "week": "7d",
        "month": "30d",
        "year": "365d",
    }.get(t, t)
    if m := re.fullmatch(r"(\d+)([dwmy])", t):
        days = int(m.group(1)) * {"d": 1, "w": 7, "m": 30, "y": 365}[m.group(2)]
        return (today - timedelta(days=days)).isoformat(), ""
    ends = t.split("..", 1) if ".." in t else [t, ""]
    for end in ends:
        if end and not re.fullmatch(r"\d{4}(-\d{2}(-\d{2})?)?", end):
            raise ValueError(f"bad date {end!r}")
    return ends[0], ends[1]


def build_request(
    *,
    model: str,
    question: str,
    instruction: str,
    after: str,
    before: str,
    domains: list[str],
    today: date,
    reasoning_effort: str,
    search_context_size: str,
    report_chars: int,
    search_mode: str = "live",
) -> JsonObject:
    """The Responses API request body for one research task."""
    lines = [
        f"Today is {today.isoformat()}.",
        f"Research task: {question}",
        f"Instruction: {instruction or '(none: give a well-sourced overview)'}",
    ]
    if after or before:
        lines.append(
            f"Only use sources published in {after or 'any time'} .. "
            f"{before or 'now'}; say so if there are none."
        )
    # How fresh results are (Codex's web_search modes): live fetches pages
    # now, cached answers from OpenAI's cache only, indexed fetches live but
    # only URLs in OpenAI's index.
    search: JsonObject = {"type": "web_search", **SEARCH_MODES.get(search_mode, {})}
    if search_context_size in ("low", "medium", "high"):
        search["search_context_size"] = search_context_size
    if domains:
        search["filters"] = {"allowed_domains": domains}
        lines.append("Search only these sites: " + ", ".join(domains))
    body: JsonObject = {
        "model": model,
        "instructions": INSTRUCTIONS.format(report_chars=report_chars),
        "input": "\n".join(lines),
        "tools": [search],
        "store": False,
    }
    if reasoning_effort:
        body["reasoning"] = {"effort": reasoning_effort}
    return body


def clean_url(url: str) -> str:
    """The URL without the ``utm_source=openai`` OpenAI's search adds."""
    parts = urlparse(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if k != "utm_source"]
    return urlunparse(parts._replace(query=urlencode(query)))


def parse_response(data: JsonObject) -> tuple[str, list[tuple[str, str]], list[str]]:
    """The answer, its cited sources and the searches run.

    Args:
        data: A Responses API response.

    Returns:
        ``(text, [(title, url)], [query])``. The text is the last assistant
        message (earlier ones are progress notes); sources are deduplicated in
        citation order.
    """
    text = ""
    sources: list[tuple[str, str]] = []
    queries: list[str] = []
    for item in data.get("output") or []:
        kind = item.get("type")
        if kind == "web_search_call":
            action = item.get("action") or {}
            found = action.get("queries") or (
                [action["query"]] if action.get("query") else []
            )
            queries.extend(str(q) for q in found)
        elif kind == "message":
            parts = [
                c for c in item.get("content") or [] if c.get("type") == "output_text"
            ]
            if not parts:
                continue
            text = "".join(str(c.get("text") or "") for c in parts)
            sources = []
            for c in parts:
                for a in c.get("annotations") or []:
                    if a.get("type") != "url_citation" or not a.get("url"):
                        continue
                    url = clean_url(str(a["url"]))
                    if all(url != u for _, u in sources):
                        sources.append((str(a.get("title") or ""), url))
    text = re.sub(r"\?utm_source=openai\)", ")", text)
    text = text.replace("&utm_source=openai", "").replace("?utm_source=openai", "")
    return text.strip(), sources, queries


class _Stalled(RuntimeError):
    """The stream went silent, or ended, before the response completed."""


class _Overloaded(RuntimeError):
    """The API is overloaded and asks to try again later."""


class OpenAIResearch:
    """Client of one Responses API endpoint."""

    def __init__(self, api_key: str, base_url: str, proxy: str = "") -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.proxy = proxy or None
        self._session: aiohttp.ClientSession | None = None

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def create(
        self, body: JsonObject, idle_s: float, deadline_s: float | None = None
    ) -> JsonObject:
        """POST ``/responses`` streamed; the response once it completes.

        A search and the answer may take long in total, so the timeout is how
        long the stream goes without a new event, not the whole call. An
        overloaded API is tried again after each pause of
        ``OVERLOAD_DELAYS_S``, even when it says so mid-stream (it did no
        work). Any other failure before the first event is retried once;
        after it, retrying would pay for the work again.

        Args:
            body: The request body (``stream`` is set here).
            idle_s: Seconds without a new event before giving up.
            deadline_s: Optional total limit, for runs that cancel the tool.

        Returns:
            The completed response, ``output`` included.

        Raises:
            RuntimeError: The API answered an error, the response failed, or
                the stream stalled.
        """
        if self._session is None or self._session.closed:
            # AstrBot puts its proxy setting (http_proxy / no_proxy) in the
            # environment; trust_env follows it. The plugin's own proxy, when
            # set, is passed per request and wins.
            self._session = aiohttp.ClientSession(trust_env=True)
        loop = asyncio.get_running_loop()
        deadline = None if deadline_s is None else loop.time() + deadline_s
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream",
        }
        error = "no attempt"
        retried = False
        overloads = 0
        while True:
            got_event = False
            overloaded = False
            try:
                async with self._session.post(
                    f"{self.base_url}/responses",
                    json={**body, "stream": True},
                    headers=headers,
                    proxy=self.proxy,
                    timeout=aiohttp.ClientTimeout(total=None, sock_connect=30),
                ) as resp:
                    if resp.status != 200:
                        raw = await asyncio.wait_for(resp.text(), idle_s)
                        try:
                            message = json.loads(raw)["error"]["message"]
                        except (ValueError, KeyError, TypeError):
                            message = raw[:300]
                        error = f"HTTP {resp.status}: {message}"
                        if is_overloaded(message):
                            raise _Overloaded(error)
                        if resp.status not in RETRY_STATUSES:
                            raise RuntimeError(error)
                    else:
                        items: list[JsonObject] = []
                        while True:
                            wait = idle_s
                            if deadline is not None:
                                wait = min(wait, deadline - loop.time())
                                if wait <= 0:
                                    raise RuntimeError(
                                        f"no answer within {deadline_s:.0f} s"
                                    )
                            try:
                                line = await asyncio.wait_for(
                                    resp.content.readline(), wait
                                )
                            except asyncio.TimeoutError:
                                if deadline is not None and loop.time() >= deadline:
                                    raise RuntimeError(
                                        f"no answer within {deadline_s:.0f} s"
                                    ) from None
                                raise _Stalled(
                                    f"the stream sent nothing for {idle_s:.0f} s"
                                ) from None
                            if not line:
                                raise _Stalled("the stream ended before the answer")
                            text = line.decode("utf-8", "replace").strip()
                            if not text.startswith("data:"):
                                continue  # event names, keep-alive comments
                            payload = text[5:].strip()
                            if payload == "[DONE]":
                                raise _Stalled("the stream ended before the answer")
                            try:
                                event = json.loads(payload)
                            except ValueError:
                                continue
                            got_event = True
                            done = self._event(event, items)
                            if done is not None:
                                return done
            except _Overloaded as e:
                error = str(e)
                overloaded = True
            except _Stalled as e:
                error = str(e)
                if got_event:
                    raise
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                error = f"network error: {e!s}" if str(e) else "network error"
                if got_event:
                    raise RuntimeError(error) from e
            if overloaded:
                if overloads == len(OVERLOAD_DELAYS_S):
                    raise RuntimeError(f"{error} (tried {overloads + 1} times)")
                pause = OVERLOAD_DELAYS_S[overloads]
                overloads += 1
            else:
                if retried:
                    raise RuntimeError(error)
                retried = True
                pause = 2.0
            if deadline is not None and loop.time() + pause >= deadline:
                raise RuntimeError(error)
            logger.warning("openai_research: %s; trying again in %.0f s", error, pause)
            await asyncio.sleep(pause)

    @staticmethod
    def _event(event: JsonObject, items: list[JsonObject]) -> JsonObject | None:
        """Handles one stream event; the response once it is complete.

        Raises:
            RuntimeError: The response failed or the stream reported an error.
        """
        kind = event.get("type")
        if kind == "response.output_item.done" and isinstance(event.get("item"), dict):
            items.append(event["item"])
        elif kind == "response.completed":
            response = event.get("response") or {}
            # Some relays leave the items out of the final event.
            if not response.get("output"):
                response = {**response, "output": items}
            return response
        elif kind in ("response.failed", "response.incomplete"):
            response = event.get("response") or {}
            detail = response.get("error") or response.get("incomplete_details")
            code = ""
            if isinstance(detail, dict):
                code = str(detail.get("code") or "")
                detail = detail.get("message") or detail.get("reason") or detail
            error = f"response {kind.split('.')[1]}: {detail}"
            if is_overloaded(f"{code} {detail}"):
                raise _Overloaded(error)
            raise RuntimeError(error)
        elif kind == "error":
            # Bare ({"type": "error", "message": ...}) or with an error object.
            detail = (
                event.get("error") if isinstance(event.get("error"), dict) else event
            )
            message = str(detail.get("message") or event)
            error = f"error: {message}"
            if is_overloaded(f"{detail.get('code') or ''} {message}"):
                raise _Overloaded(error)
            raise RuntimeError(error)
        return None


def format_report(
    text: str,
    sources: list[tuple[str, str]],
    queries: list[str],
    elapsed: float,
) -> str:
    """The whole report: answer, source list, one footer line."""
    lines = [text or "（模型没有给出答案）"]
    if sources:
        lines.append("")
        lines.append("来源：")
        lines.extend(
            f"[{i}] {title + ' - ' if title else ''}{url}"
            for i, (title, url) in enumerate(sources, 1)
        )
    lines.append("")
    lines.append(
        f"---\n用时 {elapsed:.0f} 秒，搜索 {len(queries)} 次，引用 {len(sources)} 个来源。"
    )
    return "\n".join(lines)


# Writes one file in the chat's sandbox through its Python executor (its file
# API only reaches /workspace). The content travels as base64; the output line
# carries a nonce so another run's output in the same kernel is never taken
# for this one's.
SAVE_CODE = """
import base64 as _b64, os as _os
_p = %r
_os.makedirs(_os.path.dirname(_p), exist_ok=True)
with open(_p, "w", encoding="utf-8") as _f:
    _f.write(_b64.b64decode(%r).decode("utf-8"))
print("@@OAR@@%s@@" + str(_os.path.getsize(_p)))
del _p, _f
"""


def save_code(path: str, text: str, nonce: str) -> str:
    """Python that writes ``text`` to ``path`` and prints the nonce mark."""
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return SAVE_CODE % (path, encoded, nonce)


def long_report(report: str, max_chars: int, saved_path: str | None) -> str:
    """What the agent gets for a report over ``max_chars``: its beginning, and
    where the whole one is (or, without a sandbox, that it was cut)."""
    head = report[:max_chars]
    if saved_path:
        return (
            f"{head}\n…\n（报告共 {len(report)} 字，以上是开头 {max_chars} 字；"
            f"全文含来源列表在沙箱 {saved_path}，需要时读取。）"
        )
    return f"{head}\n…（报告共 {len(report)} 字，过长已截断；没有沙箱可存全文。）"
