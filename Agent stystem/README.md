# 🤖 智能项目文档与代码分析助手

> 基于多 Agent 协作 + Chain of Thought 的自动化项目分析系统

---

## 系统架构

```
用户自然语言输入
        ↓
┌─────────────────────────────────────┐
│         Orchestrator（调度器）        │
│                                     │
│  Stage 1 → CodeParserAgent          │  扫描代码目录，AST解析
│  Stage 2 → RequirementAgent         │  理解需求，生成方案
│  Stage 3 → DocGeneratorAgent        │  输出 Markdown 文档
│  Stage 4 → TestCheckerAgent         │  验证接口，生成报告
└─────────────────────────────────────┘
        ↓
  docs_output/
  ├── api_documentation.md
  ├── database_schema.md
  ├── project_summary.md
  └── test_report.md
```

---

## 快速上手

### 1. 无需安装依赖（纯标准库，Mock 模式）

```bash
# 分析当前目录
python agent_system.py --project .

# 指定需求
python agent_system.py --project ./myapp --query "分析订单模块并生成接口文档"
```

### 2. 接入 OpenAI API

```bash
export OPENAI_API_KEY="sk-xxxxxxxxxxxx"
python agent_system.py --project ./myapp --backend openai --query "分析用户模块"
```

### 3. 接入本地大模型（Ollama）

```bash
# 先启动 Ollama: ollama run qwen2
python agent_system.py --project ./myapp --backend local --local-model qwen2
```

### 4. 接入 DeepSeek / 其他 OpenAI 兼容接口

```bash
python agent_system.py \
  --project ./myapp \
  --backend openai \
  --api-base https://api.deepseek.com/v1 \
  --api-key sk-xxxx \
  --model deepseek-chat
```

---

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--project` / `-p` | `.` | 项目根目录路径 |
| `--query` / `-q` | 自动分析 | 自然语言需求 |
| `--output` / `-o` | `docs_output` | 文档输出目录 |
| `--backend` | `mock` | LLM 后端：`mock` / `openai` / `local` |
| `--api-key` | 环境变量 | OpenAI API Key |
| `--api-base` | OpenAI 官方 | API Base URL |
| `--model` | `gpt-3.5-turbo` | 模型名称 |
| `--local-model` | `qwen2` | 本地模型名称 |
| `--quiet` | False | 静默模式 |

---

## 支持识别的框架

| 框架 | 功能 |
|------|------|
| Flask | `@app.route()` 路由解析 |
| FastAPI | `@router.get/post/put/delete()` 解析 |
| SQLAlchemy | `Model` / `Base` 数据模型提取 |
| Django ORM | `models.Model` 子类识别 |

---

## 输出文档说明

| 文件 | 内容 |
|------|------|
| `api_documentation.md` | 完整接口列表，含路径/方法/参数/示例 |
| `database_schema.md` | 数据模型字段结构说明 |
| `project_summary.md` | 项目总览、目录树、需求分析结论 |
| `test_report.md` | 单元测试结果、静态检查问题、质量评分 |

---

## 扩展说明

系统核心为 `BaseAgent` 抽象类，可按需扩展新 Agent：

```python
class MyCustomAgent(BaseAgent):
    name = "MyCustomAgent"

    def run(self, summary: ProjectSummary) -> dict:
        self._log("开始自定义分析...")
        self._think("CoT步骤标签", "推理过程描述")
        # 你的逻辑
        return {}
```

---

## 依赖

**零额外依赖**，仅使用 Python 3.10+ 标准库：
`ast` / `pathlib` / `json` / `urllib` / `unittest` / `dataclasses`

如需接入真实 LLM，设置 `--backend openai` 或 `--backend local` 即可。
