# 普通使用者实验操作手册：设计规范

**日期：** 2026-07-17  
**状态：** 已确认，待规范审阅

## 目标

为项目使用者提供一份中文 Markdown 操作手册，使其无需了解内部实现即可完成安装、离线演示、资料导入、真实模型配置、CLI/API 操作与基础故障排查。

## 交付物

- 新建 `docs/USER_MANUAL.md`；
- 在 `README.md` 增加“用户操作手册”链接；
- 不新增开发者维护、二次开发、数据库维护或架构实现说明。

## 内容结构

1. 系统要求与安装；
2. 使用默认 `MockBackend` 的首次离线辩论；
3. 导入 TXT、Markdown、PDF 资料，及启用/关闭检索；
4. Ollama、LM Studio、llama.cpp 与阿里云 OpenAI-compatible 配置；
5. CLI：`debate`、`ingest`、`documents`、`show`、`serve`；
6. FastAPI 启动及 `curl` 请求；
7. 常见问题和安全提示；
8. 结果解读与 MVP 限制。

## 编写原则

- 命令使用 Windows PowerShell 兼容形式，并与实际入口 `python -m debate_agent` 对齐；
- 首次体验不需要 GPU、网络或 API Key，明确默认 MockBackend；
- 真实模型配置只使用环境变量示例，绝不出现真实密钥；
- 每段操作给出预期结果或验证方法；
- 指明上传仅支持 TXT、Markdown、PDF，提示资料为不可信输入；
- 明确 8GB 显存建议：7B/8B 4-bit、本地模型共享、串行推理、CPU embedding；
- 说明 `con_agent.py` 是 Windows 对 `con.py` 保留设备名的兼容命名。

## 验收

- 手册的每个 CLI 与 API 示例使用真实已实现的命令、参数和路由；
- README 能导航到手册；
- 文本面向普通使用者，且不要求阅读源码；
- 不包含占位符、秘密或尚未实现的功能承诺。
