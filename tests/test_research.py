"""Request building and response parsing, without the API."""

import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import (
    build_request,
    clean_url,
    format_report,
    long_report,
    parse_response,
    parse_time_range,
    save_code,
)

TODAY = date(2026, 11, 28)


def test_time_ranges():
    assert parse_time_range("7d", TODAY) == ("2026-11-21", "")
    assert parse_time_range("2025-01..2025-06-30", TODAY) == ("2025-01", "2025-06-30")
    assert parse_time_range("", TODAY) == ("", "")
    # Words models write instead of 7d / 1m.
    assert parse_time_range("week", TODAY) == ("2026-11-21", "")
    assert parse_time_range("past month", TODAY) == ("2026-10-29", "")
    assert parse_time_range("last_year", TODAY) == ("2025-11-28", "")
    assert parse_time_range("24h", TODAY) == ("2026-11-27", "")
    with pytest.raises(ValueError):
        parse_time_range("recently", TODAY)


def test_request_has_web_search_filters_and_effort():
    body = build_request(
        model="gpt-6.1-terra",
        question="ts-rust 最新版本",
        instruction="两句话",
        after="2026-10-01",
        before="",
        domains=["github.com"],
        today=TODAY,
        reasoning_effort="low",
        search_context_size="medium",
        report_chars=6400,
    )
    assert body["model"] == "gpt-6.1-terra" and body["store"] is False
    assert body["tools"] == [
        {
            "type": "web_search",
            "external_web_access": True,
            "search_context_size": "medium",
            "filters": {"allowed_domains": ["github.com"]},
        }
    ]
    assert body["reasoning"] == {"effort": "low"}
    assert "Today is 2026-11-28." in body["input"]
    assert "2026-10-01 .. now" in body["input"] and "github.com" in body["input"]
    assert "6400 characters" in body["instructions"]

    plain = build_request(
        model="m",
        question="q",
        instruction="",
        after="",
        before="",
        domains=[],
        today=TODAY,
        reasoning_effort="",
        search_context_size="",
        report_chars=100,
    )
    assert plain["tools"] == [{"type": "web_search", "external_web_access": True}]
    assert "reasoning" not in plain


def test_parse_takes_the_last_message_its_citations_and_the_searches():
    data = {
        "output": [
            {"type": "reasoning"},
            {
                "type": "message",
                "content": [
                    {"type": "output_text", "text": "I'll check.", "annotations": []}
                ],
            },
            {
                "type": "web_search_call",
                "action": {"type": "search", "queries": ["a", "b"]},
            },
            {"type": "web_search_call", "action": {"type": "search", "query": "c"}},
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": "答案 ([x.com](https://x.com/a?utm_source=openai))，"
                        "另见 ([y.org](https://y.org/b?id=1&utm_source=openai))。",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://x.com/a?utm_source=openai",
                                "title": "X",
                            },
                            {
                                "type": "url_citation",
                                "url": "https://x.com/a?utm_source=openai",
                                "title": "X",
                            },
                            {
                                "type": "url_citation",
                                "url": "https://y.org/b?id=1&utm_source=openai",
                                "title": "Y",
                            },
                        ],
                    }
                ],
            },
        ]
    }
    text, sources, queries = parse_response(data)
    assert (
        text
        == "答案 ([x.com](https://x.com/a))，另见 ([y.org](https://y.org/b?id=1))。"
    )
    assert sources == [("X", "https://x.com/a"), ("Y", "https://y.org/b?id=1")]
    assert queries == ["a", "b", "c"]


def test_clean_url_keeps_other_query_parameters():
    assert clean_url("https://a.b/c?x=1&utm_source=openai") == "https://a.b/c?x=1"


def test_report_lists_sources():
    report = format_report("答案" * 50, [("T", "https://t.io")], ["q"], 21.4)
    assert report.startswith("答案" * 50)
    assert "[1] T - https://t.io" in report
    assert "用时 21 秒，搜索 1 次，引用 1 个来源" in report


def test_a_long_report_points_at_its_saved_copy():
    report = "字" * 100
    out = long_report(report, 30, "/tmp/openai_research/abc/report.md")
    assert out.startswith("字" * 30) and "共 100 字" in out
    assert "/tmp/openai_research/abc/report.md" in out
    assert "截断" in long_report(report, 30, None)


def test_the_save_code_writes_the_text_and_prints_its_mark(tmp_path):
    import subprocess

    path = tmp_path / "x" / "report.md"
    text = "报告\n含 \"引号\" 和 ''' 三引号"
    code = save_code(str(path), text, "n0nce")
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False
    )
    assert "@@OAR@@n0nce@@" in out.stdout, out.stderr
    assert path.read_text(encoding="utf-8") == text


def test_search_modes():
    def tool(mode):
        return build_request(
            model="m",
            question="q",
            instruction="",
            after="",
            before="",
            domains=[],
            today=TODAY,
            reasoning_effort="",
            search_context_size="",
            report_chars=100,
            search_mode=mode,
        )["tools"][0]

    assert tool("live") == {"type": "web_search", "external_web_access": True}
    assert tool("cached") == {"type": "web_search", "external_web_access": False}
    assert tool("indexed") == {
        "type": "web_search",
        "external_web_access": True,
        "indexed_web_access": True,
    }
    # Unknown: the server's default.
    assert tool("") == {"type": "web_search"}
