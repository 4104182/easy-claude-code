"""Permanent C1 static AST security guards for easy-claude-code."""

from __future__ import annotations

import ast
import pathlib
import tempfile
import unittest

from examples import _model, l1_startup

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIP_PARTS = {".git", "__pycache__", ".venv", "venv", "node_modules", "build", "dist", ".pytest_cache"}
HTTP_FUNCS = {"urlopen", "get", "post", "put", "delete", "patch", "head", "request", "options"}
SUBP_FUNCS = {"run", "call", "check_call", "check_output"}
UNSAFE_CALLS = {
    "eval",
    "exec",
    "pickle.loads",
    "pickle.load",
    "marshal.loads",
    "marshal.load",
    "yaml.load",
    "yaml.unsafe_load",
}


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parts: list[str] = []
        cur: ast.AST = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _active_python_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if any(part in SKIP_PARTS for part in rel.parts):
            continue
        if "tests" in rel.parts or path.name.startswith("test_") or path.name.endswith("_test.py"):
            continue
        files.append(path)
    return files


class TestC1StaticSecurityGuards(unittest.TestCase):
    def test_no_unbounded_json_subprocess_http_or_unsafe_calls(self) -> None:
        json_no_pc: list[str] = []
        subp_no_to: list[str] = []
        http_no_to: list[str] = []
        unsafe_hits: list[str] = []

        for path in _active_python_files():
            rel = path.relative_to(ROOT)
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = _call_name(node.func)
                kws = {kw.arg for kw in node.keywords if kw.arg}
                if fn in {"json.loads", "json.load"} and "parse_constant" not in kws:
                    json_no_pc.append(f"{rel}:{node.lineno}:{fn}")
                if fn in {f"subprocess.{x}" for x in SUBP_FUNCS} and "timeout" not in kws:
                    subp_no_to.append(f"{rel}:{node.lineno}:{fn}")
                if (
                    fn.startswith("urllib.request.urlopen")
                    or (fn.startswith("requests.") and fn.split(".")[-1] in HTTP_FUNCS)
                    or (fn.startswith("httpx.") and fn.split(".")[-1] in HTTP_FUNCS)
                ) and "timeout" not in kws:
                    http_no_to.append(f"{rel}:{node.lineno}:{fn}")
                if fn in UNSAFE_CALLS and not (fn == "yaml.load" and "Loader" in kws):
                    unsafe_hits.append(f"{rel}:{node.lineno}:{fn}")

        self.assertEqual(json_no_pc, [], f"json.load(s) missing parse_constant: {json_no_pc}")
        self.assertEqual(subp_no_to, [], f"subprocess call missing timeout: {subp_no_to}")
        self.assertEqual(http_no_to, [], f"HTTP call missing timeout: {http_no_to}")
        self.assertEqual(unsafe_hits, [], f"unsafe dynamic call found: {unsafe_hits}")

    def test_parse_command_rejects_nonstandard_json_constants(self) -> None:
        with self.assertRaises(ValueError):
            _model.parse_command({"name": "bash", "arguments": '{"command": "echo hi", "x": NaN}'})

    def test_load_config_rejects_nonstandard_json_constants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = pathlib.Path(tmp) / "config.json"
            cfg.write_text('{"model": "custom", "extra": Infinity}', encoding="utf-8")
            result = l1_startup.load_config(cfg)
            self.assertEqual(result["model"], "deepseek-chat")
