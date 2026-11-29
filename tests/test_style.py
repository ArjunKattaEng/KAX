import ast
import io
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIPPED_DIRS = {".venv", "__pycache__", "build", "dist"}
MAX_LINE_LENGTH = 100


def python_files(*roots: str) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        for path in (ROOT / root).rglob("*.py"):
            if not SKIPPED_DIRS.intersection(path.parts):
                files.append(path)
    return sorted(files)


def package_files() -> list[Path]:
    return python_files("kax")


def all_source_files() -> list[Path]:
    return python_files("kax", "tests", "examples")


def comment_lines(source: str) -> list[int]:
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [token.start[0] for token in tokens if token.type == tokenize.COMMENT]


def docstring_nodes(tree: ast.AST) -> list[ast.AST]:
    scoped = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, scoped) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                found.append(first)
    return found


def unannotated_functions(tree: ast.AST) -> list[str]:
    problems = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.returns is None:
            problems.append(f"{node.name}: missing return annotation")
        arguments = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        for argument in arguments:
            if argument.arg in {"self", "cls"}:
                continue
            if argument.annotation is None:
                problems.append(f"{node.name}: argument {argument.arg!r} not annotated")
    return problems


def test_no_comments_in_any_source_file():
    offenders = {
        str(path.relative_to(ROOT)): comment_lines(path.read_text())
        for path in all_source_files()
    }
    assert {name: lines for name, lines in offenders.items() if lines} == {}


def test_no_docstrings_in_any_source_file():
    offenders = {}
    for path in all_source_files():
        found = docstring_nodes(ast.parse(path.read_text()))
        if found:
            offenders[str(path.relative_to(ROOT))] = [node.lineno for node in found]
    assert offenders == {}


def test_lines_fit_the_length_limit():
    offenders = []
    for path in all_source_files():
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if len(line) > MAX_LINE_LENGTH:
                offenders.append(f"{path.relative_to(ROOT)}:{number}")
    assert offenders == []


def test_package_is_fully_annotated():
    offenders = {}
    for path in package_files():
        problems = unannotated_functions(ast.parse(path.read_text()))
        if problems:
            offenders[str(path.relative_to(ROOT))] = problems
    assert offenders == {}


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
    print("All style checks passed!")
