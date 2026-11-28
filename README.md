# astrbot_plugin_openai_research

AstrBotX（Codex runner）插件：给主 agent 一个 `openai_research` 工具。一次调用就是一次 OpenAI Responses API 请求，带上服务端自带的 `web_search` 工具：模型自己搜索、阅读网页并作答，返回带引用的报告。

它是默认的调研工具，中文信息也先用它。只有它查不到的中文信息（中文网站和新闻、贴吧、B 站、微博、知乎）才交给 [deepseek_research](https://github.com/xkeyC/astrbot_plugin_deepseek_research)，两个工具的描述里都写明了这个分工。

## 工具

`openai_research(question, instruction?, time_range?, domains?)`

| 参数 | 说明 |
| --- | --- |
| `question` | 要调研的问题或主题 |
| `instruction` | 报告要回答什么、侧重点、格式 |
| `time_range` | `7d` / `2w` / `3m` / `1y`（到今天为止），`2025` 或 `2025-06-01`（从该日起），`A..B`（任意一端可留空）。写进提示词，由模型按发布时间筛选来源 |
| `domains` | 只搜这些站点，如 `github.com`（`web_search` 的 `filters.allowed_domains`） |

返回报告正文、来源列表（去掉了 `utm_source=openai`）和一行统计（用时、搜索次数、引用数）。

## 流式与超时

请求用流式（`stream: true`）。超时只看"多久没有收到新事件"（`idle_timeout_s`，默认 90 秒），不限制总时长：搜索加作答本来就可能要几十秒到几分钟，只要还在输出就一直等。连接上的 keep-alive 注释行不算新事件。

- 服务端过载（`Our servers are currently overloaded. Please try again later.`，`server_is_overloaded`）：不管是 HTTP 错误还是流中途的 `response.failed` / `error` 事件，都自动重试，间隔 3 / 6 / 12 / 24 秒，最多 5 次；有总时限时不会等到超出时限。
- 其他失败在第一个事件之前（连不上、限流、5xx、没有任何事件）重试一次；收到事件之后再失败不重试，免得重复计费。
- 其余的 `response.failed` / `response.incomplete` / `error` 事件直接返回原因。
- 在会取消工具的运行里（旧版 AstrBot、`tool_loop_agent`、后台任务），另加总时限 `tool_call_timeout - 10` 秒，赶在被取消前返回。提供 `astrbot_tool_task` 的 Codex 主聊天没有这个限制：超过 `tool_call_timeout` 的调用转为工具任务继续跑，结束后结果回到对话。

## 长报告

报告超过 `result_max_chars`（默认 8000 字）时不截断：全文写进本对话沙箱的 `/tmp/openai_research/<id>/report.md`，返回开头 `result_max_chars` 字并注明全文位置，主 agent 需要时自己读。会话没有启用 sandbox 运行时的话，才退回截断。

文件通过沙箱的 Python 执行器写入（它的文件 API 只能访问 `/workspace`）。执行的代码由插件固定写死，内容用 base64 传入，输出行带随机标记，不会把同一内核里别的执行的输出当成自己的。

## 配置

| 配置 | 默认 | 说明 |
| --- | --- | --- |
| `api_key` | | Responses API 的 Key，必填 |
| `base_url` | `https://api.openai.com/v1` | 到 `/v1` 为止；中转需要支持 `web_search` 工具 |
| `model` | `gpt-6.1-terra` | |
| `reasoning_effort` | `low` | 越高越慢 |
| `search_context_size` | 空（服务端默认） | `low` / `medium` / `high` |
| `search_mode` | `live` | 搜索时效：`live` 实时联网；`cached` 只用 OpenAI 缓存（可能不是最新）；`indexed` 实时抓取但只限已收录网址 |
| `idle_timeout_s` | 90 | 无输出超时 |
| `result_max_chars` | 8000 | 超过就存进沙箱 |
| `proxy` | 空 | 留空跟随 AstrBot 的代理设置（`http_proxy` / `no_proxy`）；填了就用这里的 |

## 测试

```sh
python -m pytest tests   # 请求构造、响应解析、长报告、流式（本地假服务：正常、停顿超时、失败、503 重试、过载重试）
```
