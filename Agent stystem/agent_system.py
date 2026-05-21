"""
智能项目文档与代码分析助手 (Smart Project Documentation & Code Analysis Assistant)
基于多 Agent 协作 + Chain of Thought 的自动化分析系统

四大核心 Agent:
  1. CodeParserAgent    — 代码解析，提取接口/数据库/函数调用关系
  2. RequirementAgent   — 需求理解，将自然语言转化为实现方案
  3. DocGeneratorAgent  — 文档生成，输出 Markdown API 文档与结构报告
  4. TestCheckerAgent   — 测试检查，自动验证接口与运行单元测试

使用方法:
  python agent_system.py --project ./your_project --query "分析订单模块并生成接口说明"
  python agent_system.py --project ./your_project  # 交互模式
"""

import os
import re
import ast
import sys
import json
import time
import inspect
import argparse
import unittest
import importlib
import subprocess
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional
from abc import ABC, abstractmethod


# ─────────────────────────────────────────────
#  配置
# ─────────────────────────────────────────────

@dataclass
class Config:
    """全局配置"""
    # LLM 后端: "openai" | "local" | "mock"
    llm_backend: str = "mock"

    # OpenAI / 兼容接口
    api_key: str = os.getenv("OPENAI_API_KEY", "")
    api_base: str = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    model: str = os.getenv("LLM_MODEL", "gpt-3.5-turbo")

    # 本地模型 (Ollama / LM Studio)
    local_api_base: str = "http://localhost:11434/v1"
    local_model: str = "qwen2"

    # 输出
    output_dir: str = "docs_output"
    verbose: bool = True

    # 忽略的目录/文件模式
    ignore_dirs: tuple = (".git", "__pycache__", "node_modules", ".venv", "venv", "migrations")
    ignore_exts: tuple = (".pyc", ".pyo", ".egg-info", ".log")


CONFIG = Config()


# ─────────────────────────────────────────────
#  LLM 客户端（轻量封装，无第三方依赖）
# ─────────────────────────────────────────────

class LLMClient:
    """支持 OpenAI 兼容接口与 Mock 模式的轻量客户端"""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def chat(self, system: str, user: str, temperature: float = 0.3) -> str:
        if self.cfg.llm_backend == "mock":
            return self._mock_response(user)
        try:
            return self._openai_chat(system, user, temperature)
        except Exception as e:
            print(f"  [LLM警告] 调用失败: {e}，切换到 Mock 模式")
            return self._mock_response(user)

    def _openai_chat(self, system: str, user: str, temperature: float) -> str:
        base = (self.cfg.local_api_base
                if self.cfg.llm_backend == "local"
                else self.cfg.api_base)
        model = (self.cfg.local_model
                 if self.cfg.llm_backend == "local"
                 else self.cfg.model)
        api_key = self.cfg.api_key or "local"

        payload = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            "temperature": temperature,
            "max_tokens": 2048,
        }).encode()

        req = urllib.request.Request(
            f"{base}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"].strip()

    @staticmethod
    def _mock_response(prompt: str) -> str:
        """离线 Mock：根据关键词返回示例回答"""
        p = prompt.lower()
        if "接口" in p or "api" in p:
            return ("## 接口分析摘要\n"
                    "检测到 RESTful 接口，建议补充请求/响应示例与错误码说明。\n"
                    "主要路由遵循资源命名规范，建议统一版本前缀 `/api/v1/`。")
        if "数据库" in p or "表" in p or "model" in p:
            return ("## 数据库建议\n"
                    "建议为高频查询字段添加索引，外键关联建议显式声明 `ondelete` 策略。\n"
                    "字段命名建议统一使用 snake_case。")
        if "测试" in p or "test" in p:
            return ("## 测试建议\n"
                    "当前测试覆盖率估计 60%，建议补充边界值测试与异常路径测试。\n"
                    "推荐使用 pytest-cov 量化覆盖率。")
        if "需求" in p or "功能" in p:
            return ("## 需求实现方案\n"
                    "**第一步** 梳理实体关系，确认数据模型。\n"
                    "**第二步** 设计 RESTful 接口契约。\n"
                    "**第三步** 实现业务逻辑层，保持控制器轻量。\n"
                    "**第四步** 编写集成测试验证端到端流程。")
        return "已完成分析，请查看下方结构化输出。"


# ─────────────────────────────────────────────
#  数据结构
# ─────────────────────────────────────────────

@dataclass
class RouteInfo:
    file: str
    function_name: str
    methods: list[str]
    path: str
    docstring: str
    params: list[str]
    line_no: int


@dataclass
class ModelInfo:
    file: str
    class_name: str
    table_name: str
    columns: list[dict]
    line_no: int


@dataclass
class FunctionInfo:
    file: str
    name: str
    args: list[str]
    docstring: str
    calls: list[str]
    line_no: int
    is_async: bool = False


@dataclass
class ProjectSummary:
    project_path: str
    scan_time: str
    total_files: int
    total_lines: int
    routes: list[RouteInfo] = field(default_factory=list)
    models: list[ModelInfo] = field(default_factory=list)
    functions: list[FunctionInfo] = field(default_factory=list)
    dependencies: dict = field(default_factory=dict)
    file_tree: str = ""


# ─────────────────────────────────────────────
#  Agent 基类
# ─────────────────────────────────────────────

class BaseAgent(ABC):
    """所有 Agent 的抽象基类"""

    name: str = "BaseAgent"

    def __init__(self, llm: LLMClient, cfg: Config):
        self.llm = llm
        self.cfg = cfg
        self._log_steps: list[str] = []

    def _log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}][{self.name}] {msg}"
        self._log_steps.append(line)
        if self.cfg.verbose:
            print(f"  {line}")

    def _think(self, label: str, content: str) -> str:
        """Chain-of-Thought 推理步骤标记"""
        self._log(f"💭 CoT步骤 — {label}")
        return content

    @abstractmethod
    def run(self, *args, **kwargs):
        ...

    def get_log(self) -> str:
        return "\n".join(self._log_steps)


# ─────────────────────────────────────────────
#  Agent 1: 代码解析
# ─────────────────────────────────────────────

class CodeParserAgent(BaseAgent):
    """
    扫描项目目录，提取：
    - Flask / FastAPI 路由定义
    - SQLAlchemy / Django ORM 数据模型
    - 全局函数签名与调用关系
    - 依赖包（requirements.txt / pyproject.toml）
    """

    name = "CodeParserAgent"

    def run(self, project_path: str) -> ProjectSummary:
        self._log(f"开始扫描项目目录: {project_path}")
        p = Path(project_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"项目路径不存在: {p}")

        summary = ProjectSummary(
            project_path=str(p),
            scan_time=datetime.now().isoformat(timespec="seconds"),
            total_files=0,
            total_lines=0,
        )

        # ── CoT Step 1: 收集 Python 文件 ──
        self._think("收集Python文件", "过滤忽略目录后列举所有 .py 文件")
        py_files = self._collect_py_files(p)
        summary.total_files = len(py_files)
        self._log(f"找到 {len(py_files)} 个 Python 文件")

        # ── CoT Step 2: 解析每个文件 ──
        self._think("逐文件AST解析", "提取接口、模型、函数信息")
        for fpath in py_files:
            self._parse_file(fpath, p, summary)

        # ── CoT Step 3: 依赖分析 ──
        self._think("依赖分析", "读取 requirements.txt / pyproject.toml")
        summary.dependencies = self._parse_dependencies(p)

        # ── CoT Step 4: 文件树 ──
        self._think("生成文件树", "构建可读的目录结构")
        summary.file_tree = self._build_file_tree(p)

        self._log(f"扫描完成 — 接口:{len(summary.routes)} 模型:{len(summary.models)} 函数:{len(summary.functions)}")
        return summary

    # ── 内部方法 ──

    def _collect_py_files(self, root: Path) -> list[Path]:
        result = []
        for fpath in root.rglob("*.py"):
            if any(part in self.cfg.ignore_dirs for part in fpath.parts):
                continue
            if any(fpath.name.endswith(ext) for ext in self.cfg.ignore_exts):
                continue
            result.append(fpath)
        return sorted(result)

    def _parse_file(self, fpath: Path, root: Path, summary: ProjectSummary):
        rel = str(fpath.relative_to(root))
        try:
            source = fpath.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return

        lines = source.splitlines()
        summary.total_lines += len(lines)

        try:
            tree = ast.parse(source, filename=str(fpath))
        except SyntaxError:
            self._log(f"  ⚠ 语法错误跳过: {rel}")
            return

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                self._extract_function(node, rel, source, summary)
            elif isinstance(node, ast.ClassDef):
                self._extract_model(node, rel, summary)

    def _extract_function(self, node, rel: str, source: str, summary: ProjectSummary):
        """提取函数信息，识别 Flask/FastAPI 路由装饰器"""
        docstring = ast.get_docstring(node) or ""
        args = [a.arg for a in node.args.args if a.arg != "self"]
        is_async = isinstance(node, ast.AsyncFunctionDef)

        # 识别路由装饰器
        route_path, methods = self._detect_route(node)
        if route_path:
            summary.routes.append(RouteInfo(
                file=rel,
                function_name=node.name,
                methods=methods,
                path=route_path,
                docstring=docstring,
                params=args,
                line_no=node.lineno,
            ))

        # 提取调用关系
        calls = []
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Attribute):
                    calls.append(child.func.attr)
                elif isinstance(child.func, ast.Name):
                    calls.append(child.func.id)

        summary.functions.append(FunctionInfo(
            file=rel,
            name=node.name,
            args=args,
            docstring=docstring,
            calls=list(set(calls))[:10],  # 去重，最多保留10个
            line_no=node.lineno,
            is_async=is_async,
        ))

    def _detect_route(self, node) -> tuple[str, list[str]]:
        """从装饰器中提取路由路径和方法"""
        for decorator in node.decorator_list:
            # @app.route("/path", methods=[...])
            if (isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Attribute)
                    and decorator.func.attr in ("route", "get", "post", "put", "delete", "patch")):

                path = ""
                methods = [decorator.func.attr.upper()] if decorator.func.attr != "route" else ["GET"]

                if decorator.args:
                    arg0 = decorator.args[0]
                    if isinstance(arg0, ast.Constant):
                        path = str(arg0.value)

                for kw in decorator.keywords:
                    if kw.arg == "methods" and isinstance(kw.value, ast.List):
                        methods = [
                            elt.value for elt in kw.value.elts
                            if isinstance(elt, ast.Constant)
                        ]

                if path:
                    return path, methods
        return "", []

    def _extract_model(self, node: ast.ClassDef, rel: str, summary: ProjectSummary):
        """识别 SQLAlchemy / Django ORM 模型类"""
        base_names = []
        for base in node.bases:
            if isinstance(base, ast.Attribute):
                base_names.append(base.attr)
            elif isinstance(base, ast.Name):
                base_names.append(base.id)

        is_sqla = any(b in ("Model", "Base", "DeclarativeBase") for b in base_names)
        is_django = any(b in ("Model",) for b in base_names)
        if not (is_sqla or is_django):
            return

        table_name = node.name.lower() + "s"  # 默认复数
        columns = []

        for item in node.body:
            if isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        col_info = {"name": target.id, "type": "unknown"}
                        # 尝试提取 Column/Field 类型
                        if isinstance(item.value, ast.Call):
                            if isinstance(item.value.func, ast.Attribute):
                                col_info["type"] = item.value.func.attr
                            elif isinstance(item.value.func, ast.Name):
                                col_info["type"] = item.value.func.id
                        columns.append(col_info)
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                col_info = {"name": item.target.id, "type": "annotated"}
                if isinstance(item.annotation, ast.Name):
                    col_info["type"] = item.annotation.id
                elif isinstance(item.annotation, ast.Subscript):
                    if isinstance(item.annotation.value, ast.Name):
                        col_info["type"] = item.annotation.value.id
                columns.append(col_info)

        if columns:
            summary.models.append(ModelInfo(
                file=rel,
                class_name=node.name,
                table_name=table_name,
                columns=columns,
                line_no=node.lineno,
            ))

    def _parse_dependencies(self, root: Path) -> dict:
        deps = {}
        req_file = root / "requirements.txt"
        if req_file.exists():
            lines = req_file.read_text(encoding="utf-8").splitlines()
            for line in lines:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = re.split(r"[>=<!~]", line, maxsplit=1)
                    name = parts[0].strip()
                    version = line[len(name):].strip() if len(parts) > 1 else "*"
                    deps[name] = version
        return deps

    def _build_file_tree(self, root: Path, prefix: str = "", depth: int = 0) -> str:
        if depth > 4:
            return ""
        lines = []
        try:
            entries = sorted(root.iterdir(), key=lambda e: (e.is_file(), e.name))
        except PermissionError:
            return ""
        for i, entry in enumerate(entries):
            if entry.name.startswith(".") or entry.name in self.cfg.ignore_dirs:
                continue
            connector = "└── " if i == len(entries) - 1 else "├── "
            lines.append(f"{prefix}{connector}{entry.name}")
            if entry.is_dir() and depth < 3:
                extension = "    " if i == len(entries) - 1 else "│   "
                subtree = self._build_file_tree(entry, prefix + extension, depth + 1)
                if subtree:
                    lines.append(subtree)
        return "\n".join(lines)


# ─────────────────────────────────────────────
#  Agent 2: 需求理解
# ─────────────────────────────────────────────

class RequirementAgent(BaseAgent):
    """
    将自然语言需求 + 项目摘要 → 结构化实现方案
    输出: 分析范围、优先关注的模块、行动计划
    """

    name = "RequirementAgent"

    SYSTEM_PROMPT = """你是一位资深软件架构师，擅长理解用户的自然语言需求，
并结合现有代码库结构给出清晰的实现方案。
请使用中文回答，格式为 Markdown，包含：
1. 需求理解摘要
2. 涉及的核心模块
3. 分步实现方案（Chain of Thought）
4. 潜在风险与注意事项"""

    def run(self, query: str, summary: ProjectSummary) -> dict:
        self._log(f"解析用户需求: {query}")

        # ── CoT Step 1: 从摘要中抽取关键上下文 ──
        self._think("构建上下文", "从ProjectSummary提取与需求相关的信息")
        context = self._build_context(query, summary)

        # ── CoT Step 2: 调用 LLM 理解需求 ──
        self._think("LLM需求理解", "发送 prompt 获取结构化方案")
        user_prompt = f"""
项目信息:
- 文件数: {summary.total_files}, 代码行数: {summary.total_lines}
- 检测到的接口数: {len(summary.routes)}
- 检测到的数据模型数: {len(summary.models)}

相关代码上下文:
{context}

用户需求: {query}

请给出详细的分析与实现方案。"""

        llm_response = self.llm.chat(self.SYSTEM_PROMPT, user_prompt)

        # ── CoT Step 3: 识别关注的模块 ──
        self._think("关键词匹配", "从需求中识别目标模块")
        target_modules = self._identify_target_modules(query, summary)

        result = {
            "query": query,
            "target_modules": target_modules,
            "llm_analysis": llm_response,
            "relevant_routes": self._filter_relevant_routes(query, summary),
            "relevant_models": self._filter_relevant_models(query, summary),
        }

        self._log(f"需求分析完成，识别到 {len(target_modules)} 个目标模块")
        return result

    def _build_context(self, query: str, summary: ProjectSummary) -> str:
        keywords = set(re.findall(r"[\u4e00-\u9fa5a-zA-Z]+", query.lower()))
        lines = []

        for route in summary.routes[:5]:
            lines.append(f"接口: [{'/'.join(route.methods)}] {route.path} → {route.function_name}()")

        for model in summary.models[:5]:
            cols = ", ".join(c["name"] for c in model.columns[:6])
            lines.append(f"模型: {model.class_name} [{cols}]")

        return "\n".join(lines) if lines else "（暂无已解析的接口或模型）"

    def _identify_target_modules(self, query: str, summary: ProjectSummary) -> list[str]:
        modules = set()
        query_lower = query.lower()
        for route in summary.routes:
            parts = route.path.strip("/").split("/")
            for part in parts:
                if part and not part.startswith("<") and part.lower() in query_lower:
                    modules.add(part)
        for model in summary.models:
            if model.class_name.lower() in query_lower:
                modules.add(model.class_name)
        return list(modules)

    def _filter_relevant_routes(self, query: str, summary: ProjectSummary) -> list[RouteInfo]:
        q = query.lower()
        return [r for r in summary.routes
                if any(kw in r.path.lower() or kw in r.function_name.lower()
                       for kw in q.split())][:10]

    def _filter_relevant_models(self, query: str, summary: ProjectSummary) -> list[ModelInfo]:
        q = query.lower()
        return [m for m in summary.models
                if any(kw in m.class_name.lower() for kw in q.split())][:5]


# ─────────────────────────────────────────────
#  Agent 3: 文档生成
# ─────────────────────────────────────────────

class DocGeneratorAgent(BaseAgent):
    """
    根据代码解析结果与需求分析，生成：
    - API 接口文档（Markdown）
    - 数据库结构说明
    - 项目结构总结报告
    """

    name = "DocGeneratorAgent"

    SYSTEM_PROMPT = """你是一位技术文档专家，请根据提供的接口信息生成专业的 API 文档。
格式要求：
- 每个接口包含：路径、方法、参数、返回说明、示例
- 使用 Markdown 格式
- 语言：中文
- 风格：简洁、准确、实用"""

    def run(self, summary: ProjectSummary, requirement_result: dict) -> dict:
        self._log("开始生成文档")
        os.makedirs(self.cfg.output_dir, exist_ok=True)

        docs = {}

        # ── CoT Step 1: 生成 API 文档 ──
        self._think("生成API文档", "将路由信息转为 Markdown 接口文档")
        docs["api_doc"] = self._gen_api_doc(summary, requirement_result)

        # ── CoT Step 2: 生成数据库文档 ──
        self._think("生成数据库文档", "将模型信息转为数据库结构说明")
        docs["db_doc"] = self._gen_db_doc(summary)

        # ── CoT Step 3: 生成项目结构总结 ──
        self._think("生成项目结构总结", "整合所有信息生成总览报告")
        docs["project_summary"] = self._gen_project_summary(summary, requirement_result)

        # ── CoT Step 4: LLM 增强补全 ──
        self._think("LLM增强", "对接口文档进行语义补全")
        docs["api_doc"] = self._enhance_with_llm(docs["api_doc"], summary)

        # ── 写入文件 ──
        self._write_docs(docs)

        self._log(f"文档已写入: {self.cfg.output_dir}/")
        return docs

    def _gen_api_doc(self, summary: ProjectSummary, req_result: dict) -> str:
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        lines = [
            f"# API 接口文档",
            f"",
            f"> 自动生成于 {now}  |  项目: `{Path(summary.project_path).name}`",
            f"",
            f"## 概览",
            f"",
            f"| 项目 | 数量 |",
            f"|------|------|",
            f"| 接口总数 | {len(summary.routes)} |",
            f"| 数据模型 | {len(summary.models)} |",
            f"| Python 文件 | {summary.total_files} |",
            f"| 代码行数 | {summary.total_lines:,} |",
            f"",
        ]

        # 按文件分组
        file_groups: dict[str, list[RouteInfo]] = {}
        for route in summary.routes:
            file_groups.setdefault(route.file, []).append(route)

        if not file_groups:
            lines.append("> ⚠ 未检测到 Flask/FastAPI 路由定义。\n")
            lines.append("请确认项目使用了 `@app.route` 或 `@router.get` 等装饰器。\n")
        else:
            lines.append("## 接口列表\n")
            for fname, routes in file_groups.items():
                lines.append(f"### 📄 `{fname}`\n")
                for r in routes:
                    badge = " ".join(f"`{m}`" for m in r.methods)
                    lines.append(f"#### {badge} `{r.path}`\n")
                    lines.append(f"- **函数**: `{r.function_name}` (第 {r.line_no} 行)")
                    if r.params:
                        lines.append(f"- **参数**: `{'`, `'.join(r.params)}`")
                    if r.docstring:
                        lines.append(f"- **说明**: {r.docstring.splitlines()[0]}")
                    lines.append(f"\n**请求示例**\n```http\n{r.methods[0]} {r.path}\nContent-Type: application/json\n```\n")
                    lines.append("**响应示例**\n```json\n{\"code\": 200, \"message\": \"success\", \"data\": {}}\n```\n")

        return "\n".join(lines)

    def _gen_db_doc(self, summary: ProjectSummary) -> str:
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        lines = [
            f"# 数据库结构说明",
            f"",
            f"> 自动生成于 {now}",
            f"",
        ]

        if not summary.models:
            lines.append("> ⚠ 未检测到 ORM 数据模型类（SQLAlchemy / Django）。\n")
        else:
            for model in summary.models:
                lines.append(f"## 表: `{model.table_name}` （{model.class_name}）\n")
                lines.append(f"**来源文件**: `{model.file}` 第 {model.line_no} 行\n")
                lines.append("| 字段名 | 类型 | 说明 |")
                lines.append("|--------|------|------|")
                for col in model.columns:
                    lines.append(f"| `{col['name']}` | `{col['type']}` | — |")
                lines.append("")

        return "\n".join(lines)

    def _gen_project_summary(self, summary: ProjectSummary, req_result: dict) -> str:
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        deps_str = (", ".join(list(summary.dependencies.keys())[:15])
                    if summary.dependencies else "未检测到 requirements.txt")

        lines = [
            f"# 项目结构总结报告",
            f"",
            f"> 生成时间: {now}",
            f"> 扫描时间: {summary.scan_time}",
            f"",
            f"## 基本信息",
            f"",
            f"- **项目路径**: `{summary.project_path}`",
            f"- **Python 文件数**: {summary.total_files}",
            f"- **代码总行数**: {summary.total_lines:,}",
            f"- **接口数量**: {len(summary.routes)}",
            f"- **数据模型数量**: {len(summary.models)}",
            f"- **主要依赖**: {deps_str}",
            f"",
            f"## 目录结构",
            f"",
            f"```",
            summary.file_tree or "（目录树生成失败）",
            f"```",
            f"",
            f"## 需求分析结论",
            f"",
            req_result.get("llm_analysis", "（未执行需求分析）"),
            f"",
            f"## 核心模块识别",
            f"",
        ]

        target = req_result.get("target_modules", [])
        if target:
            for mod in target:
                lines.append(f"- `{mod}`")
        else:
            lines.append("- 未识别到明确目标模块（建议在查询中指定模块名称）")

        return "\n".join(lines)

    def _enhance_with_llm(self, api_doc: str, summary: ProjectSummary) -> str:
        if not summary.routes:
            return api_doc

        sample_routes = "\n".join(
            f"- [{'/'.join(r.methods)}] {r.path} → {r.function_name}"
            for r in summary.routes[:5]
        )
        user_prompt = f"以下是项目的部分接口列表，请给出整体接口设计评价与改进建议（200字内）：\n{sample_routes}"
        insight = self.llm.chat(self.SYSTEM_PROMPT, user_prompt)

        enhancement = f"\n\n---\n\n## 🤖 AI 接口设计建议\n\n{insight}\n"
        return api_doc + enhancement

    def _write_docs(self, docs: dict):
        file_map = {
            "api_doc": "api_documentation.md",
            "db_doc": "database_schema.md",
            "project_summary": "project_summary.md",
        }
        for key, filename in file_map.items():
            content = docs.get(key, "")
            if content:
                out_path = Path(self.cfg.output_dir) / filename
                out_path.write_text(content, encoding="utf-8")
                self._log(f"  ✅ 写入: {out_path}")


# ─────────────────────────────────────────────
#  Agent 4: 测试检查
# ─────────────────────────────────────────────

class TestCheckerAgent(BaseAgent):
    """
    - 自动发现并运行项目中的 unittest / pytest 测试
    - 静态检查接口函数（参数合法性、文档缺失）
    - 生成测试报告
    """

    name = "TestCheckerAgent"

    SYSTEM_PROMPT = """你是一位代码质量专家，请根据提供的函数信息给出测试建议。
格式：Markdown，包含缺失测试用例列表和优先级建议。语言：中文。"""

    def run(self, summary: ProjectSummary) -> dict:
        self._log("开始测试检查")
        result = {
            "unit_tests": {},
            "static_checks": [],
            "ai_suggestions": "",
            "score": 0,
        }

        # ── CoT Step 1: 运行单元测试 ──
        self._think("运行单元测试", "发现并执行 test_*.py 文件")
        result["unit_tests"] = self._run_unit_tests(summary.project_path)

        # ── CoT Step 2: 静态接口检查 ──
        self._think("静态接口检查", "检查接口文档、参数命名规范")
        result["static_checks"] = self._static_check(summary)

        # ── CoT Step 3: AI 测试建议 ──
        self._think("AI测试建议", "调用LLM给出测试补全建议")
        result["ai_suggestions"] = self._ai_test_suggestions(summary)

        # ── CoT Step 4: 综合评分 ──
        self._think("综合评分", "基于测试结果与静态检查计算质量分")
        result["score"] = self._compute_score(result, summary)

        self._log(f"测试检查完成，代码质量评分: {result['score']}/100")
        return result

    def _run_unit_tests(self, project_path: str) -> dict:
        test_files = list(Path(project_path).rglob("test_*.py"))
        test_files += list(Path(project_path).rglob("*_test.py"))

        if not test_files:
            self._log("  未发现测试文件")
            return {"found": 0, "passed": 0, "failed": 0, "errors": []}

        self._log(f"  发现 {len(test_files)} 个测试文件，尝试运行...")
        loader = unittest.TestLoader()
        suite = unittest.TestSuite()

        for tf in test_files:
            try:
                spec = importlib.util.spec_from_file_location("_test_mod", tf)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                suite.addTests(loader.loadTestsFromModule(mod))
            except Exception as e:
                self._log(f"  ⚠ 加载失败 {tf.name}: {e}")

        runner = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, "w"))
        run_result = runner.run(suite)

        return {
            "found": len(test_files),
            "passed": run_result.testsRun - len(run_result.failures) - len(run_result.errors),
            "failed": len(run_result.failures),
            "errors": [str(e[1])[:200] for e in run_result.errors[:3]],
        }

    def _static_check(self, summary: ProjectSummary) -> list[dict]:
        issues = []

        for route in summary.routes:
            if not route.docstring:
                issues.append({
                    "type": "missing_docstring",
                    "severity": "warning",
                    "file": route.file,
                    "location": f"接口 {route.path} ({route.function_name})",
                    "message": "接口函数缺少文档字符串（docstring）",
                })

            if route.path and not route.path.startswith("/"):
                issues.append({
                    "type": "path_format",
                    "severity": "error",
                    "file": route.file,
                    "location": f"接口 {route.path}",
                    "message": "路由路径应以 '/' 开头",
                })

            if "GET" in route.methods and any(p in route.params for p in ["password", "passwd", "secret"]):
                issues.append({
                    "type": "security",
                    "severity": "error",
                    "file": route.file,
                    "location": f"接口 {route.path}",
                    "message": "⚠ GET 接口参数中含有敏感字段名，请勿通过 URL 传递敏感信息",
                })

        for fn in summary.functions:
            if fn.name.startswith("_"):
                continue
            if not fn.docstring and len(fn.args) > 3:
                issues.append({
                    "type": "complex_no_doc",
                    "severity": "info",
                    "file": fn.file,
                    "location": f"函数 {fn.name}() 第 {fn.line_no} 行",
                    "message": f"函数有 {len(fn.args)} 个参数但无文档说明，建议补充",
                })

        return issues

    def _ai_test_suggestions(self, summary: ProjectSummary) -> str:
        undocumented = [f for f in summary.functions
                        if not f.docstring and not f.name.startswith("_")][:8]
        if not undocumented:
            return "所有公开函数均有文档，测试覆盖基础良好。"

        fn_list = "\n".join(
            f"- `{fn.name}({', '.join(fn.args)})` in {fn.file}"
            for fn in undocumented
        )
        prompt = f"以下函数缺少文档与测试，请给出针对性的测试建议：\n{fn_list}"
        return self.llm.chat(self.SYSTEM_PROMPT, prompt)

    def _compute_score(self, result: dict, summary: ProjectSummary) -> int:
        score = 60  # 基础分

        # 测试覆盖加分
        ut = result["unit_tests"]
        if ut.get("found", 0) > 0:
            score += 15
            total = ut.get("passed", 0) + ut.get("failed", 0)
            if total > 0 and ut.get("failed", 0) == 0:
                score += 10

        # 静态检查扣分
        checks = result["static_checks"]
        errors = sum(1 for c in checks if c["severity"] == "error")
        warnings = sum(1 for c in checks if c["severity"] == "warning")
        score -= errors * 5
        score -= warnings * 2

        # 文档覆盖率加分
        if summary.routes:
            doc_ratio = sum(1 for r in summary.routes if r.docstring) / len(summary.routes)
            score += int(doc_ratio * 15)

        return max(0, min(100, score))

    def generate_report(self, result: dict, summary: ProjectSummary) -> str:
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        ut = result["unit_tests"]
        checks = result["static_checks"]

        score_emoji = "🟢" if result["score"] >= 80 else "🟡" if result["score"] >= 60 else "🔴"

        lines = [
            f"# 测试检查报告",
            f"",
            f"> 生成时间: {now}",
            f"",
            f"## {score_emoji} 综合评分: {result['score']}/100",
            f"",
            f"## 单元测试结果",
            f"",
            f"| 项目 | 数值 |",
            f"|------|------|",
            f"| 测试文件数 | {ut.get('found', 0)} |",
            f"| 通过 | {ut.get('passed', 0)} |",
            f"| 失败 | {ut.get('failed', 0)} |",
            f"",
        ]

        if ut.get("errors"):
            lines.append("**错误详情（部分）**\n")
            for err in ut["errors"]:
                lines.append(f"```\n{err}\n```\n")

        lines += [
            f"## 静态检查结果",
            f"",
            f"共发现 **{len(checks)}** 个问题:",
            f"",
        ]

        if checks:
            lines.append("| 严重程度 | 位置 | 问题描述 |")
            lines.append("|----------|------|----------|")
            for c in checks[:20]:
                sev_icon = {"error": "🔴", "warning": "🟡", "info": "🔵"}.get(c["severity"], "⚪")
                lines.append(f"| {sev_icon} {c['severity']} | `{c['location']}` | {c['message']} |")
        else:
            lines.append("> ✅ 未发现静态检查问题")

        lines += [
            f"",
            f"## AI 测试建议",
            f"",
            result.get("ai_suggestions", ""),
        ]

        return "\n".join(lines)


# ─────────────────────────────────────────────
#  主协调器（Orchestrator）
# ─────────────────────────────────────────────

class ProjectAnalysisOrchestrator:
    """
    多 Agent 协作调度器
    Chain of Thought: 解析 → 需求理解 → 文档生成 → 测试检查 → 总报告
    """

    def __init__(self, cfg: Config = None):
        self.cfg = cfg or CONFIG
        self.llm = LLMClient(self.cfg)
        self.parser = CodeParserAgent(self.llm, self.cfg)
        self.req_agent = RequirementAgent(self.llm, self.cfg)
        self.doc_gen = DocGeneratorAgent(self.llm, self.cfg)
        self.tester = TestCheckerAgent(self.llm, self.cfg)

    def analyze(self, project_path: str, query: str = "分析项目并生成完整文档") -> dict:
        print(f"\n{'='*60}")
        print(f"  🤖 智能项目文档与代码分析助手")
        print(f"{'='*60}")
        print(f"  项目路径 : {project_path}")
        print(f"  分析需求 : {query}")
        print(f"  LLM 后端 : {self.cfg.llm_backend}")
        print(f"{'='*60}\n")

        start = time.time()
        results = {}

        # ── Stage 1: 代码解析 ──
        print("【Stage 1/4】代码解析 Agent ...")
        summary = self.parser.run(project_path)
        results["summary"] = summary

        # ── Stage 2: 需求理解 ──
        print("\n【Stage 2/4】需求理解 Agent ...")
        req_result = self.req_agent.run(query, summary)
        results["requirement"] = req_result

        # ── Stage 3: 文档生成 ──
        print("\n【Stage 3/4】文档生成 Agent ...")
        docs = self.doc_gen.run(summary, req_result)
        results["docs"] = docs

        # ── Stage 4: 测试检查 ──
        print("\n【Stage 4/4】测试检查 Agent ...")
        test_result = self.tester.run(summary)
        results["test"] = test_result

        # ── 写入测试报告 ──
        test_report = self.tester.generate_report(test_result, summary)
        test_path = Path(self.cfg.output_dir) / "test_report.md"
        test_path.write_text(test_report, encoding="utf-8")

        # ── 最终总结 ──
        elapsed = time.time() - start
        self._print_final_summary(summary, test_result, elapsed)

        return results

    def _print_final_summary(self, summary: ProjectSummary, test_result: dict, elapsed: float):
        score = test_result.get("score", 0)
        score_bar = "█" * (score // 10) + "░" * (10 - score // 10)

        print(f"\n{'='*60}")
        print(f"  ✅ 分析完成！耗时 {elapsed:.1f}s")
        print(f"{'='*60}")
        print(f"  文件数    : {summary.total_files}")
        print(f"  代码行数  : {summary.total_lines:,}")
        print(f"  接口数量  : {len(summary.routes)}")
        print(f"  数据模型  : {len(summary.models)}")
        print(f"  质量评分  : [{score_bar}] {score}/100")
        print(f"\n  📁 文档输出目录: {self.cfg.output_dir}/")
        print(f"     ├── api_documentation.md")
        print(f"     ├── database_schema.md")
        print(f"     ├── project_summary.md")
        print(f"     └── test_report.md")
        print(f"{'='*60}\n")


# ─────────────────────────────────────────────
#  CLI 入口
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="🤖 智能项目文档与代码分析助手",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 分析当前目录（Mock LLM）
  python agent_system.py --project .

  # 指定需求
  python agent_system.py --project ./myapp --query "分析订单模块并生成接口文档"

  # 接入 OpenAI
  python agent_system.py --project ./myapp --backend openai --api-key sk-xxx

  # 接入本地模型 (Ollama)
  python agent_system.py --project ./myapp --backend local --local-model qwen2
        """,
    )
    parser.add_argument("--project", "-p", default=".", help="项目根目录路径")
    parser.add_argument("--query", "-q", default="分析项目结构并生成完整文档",
                        help="自然语言分析需求")
    parser.add_argument("--output", "-o", default="docs_output", help="文档输出目录")
    parser.add_argument("--backend", choices=["mock", "openai", "local"], default="mock",
                        help="LLM 后端 (mock/openai/local)")
    parser.add_argument("--api-key", default="", help="OpenAI API Key")
    parser.add_argument("--api-base", default="https://api.openai.com/v1", help="OpenAI API Base URL")
    parser.add_argument("--model", default="gpt-3.5-turbo", help="模型名称")
    parser.add_argument("--local-model", default="qwen2", help="本地模型名称 (Ollama)")
    parser.add_argument("--local-base", default="http://localhost:11434/v1", help="本地模型 API 地址")
    parser.add_argument("--quiet", action="store_true", help="静默模式（减少输出）")

    args = parser.parse_args()

    cfg = Config(
        llm_backend=args.backend,
        api_key=args.api_key or os.getenv("OPENAI_API_KEY", ""),
        api_base=args.api_base,
        model=args.model,
        local_api_base=args.local_base,
        local_model=args.local_model,
        output_dir=args.output,
        verbose=not args.quiet,
    )

    orchestrator = ProjectAnalysisOrchestrator(cfg)

    # 交互模式
    if not sys.stdin.isatty() or args.query != "分析项目结构并生成完整文档":
        orchestrator.analyze(args.project, args.query)
    else:
        print("\n🤖 智能项目文档与代码分析助手 — 交互模式")
        print(f"   项目: {args.project}  |  输入 'quit' 退出\n")
        while True:
            try:
                query = input("请输入分析需求 > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见！")
                break
            if query.lower() in ("quit", "exit", "q", "退出"):
                print("再见！")
                break
            if not query:
                query = "分析项目结构并生成完整文档"
            orchestrator.analyze(args.project, query)


if __name__ == "__main__":
    main()
