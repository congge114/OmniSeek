from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import tree_sitter_cpp
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from omnilocal.parsers.base import (
    BaseParser,
    compute_file_sha256,
    fallback_line_chunks,
    make_chunk_id,
)
from omnilocal.schemas import ASTMetadata, DocumentChunk, EmbeddingSpace, Modality

_LANGUAGES = {
    suffix: (name, Language(grammar))
    for suffix, name, grammar in (
        (".py", "python", tree_sitter_python.language()),
        (".cpp", "cpp", tree_sitter_cpp.language()),
        (".cc", "cpp", tree_sitter_cpp.language()),
        (".h", "cpp", tree_sitter_cpp.language()),
        (".hpp", "cpp", tree_sitter_cpp.language()),
        (".ts", "typescript", tree_sitter_typescript.language_typescript()),
        (".tsx", "typescript", tree_sitter_typescript.language_tsx()),
        (".js", "javascript", tree_sitter_javascript.language()),
        (".jsx", "javascript", tree_sitter_javascript.language()),
    )
}
_SYMBOL_TYPES = frozenset(
    {
        "function_definition",
        "class_definition",
        "function_declaration",
        "function_signature",
        "generator_function_declaration",
        "function_expression",
        "generator_function",
        "arrow_function",
        "method_definition",
        "method_signature",
        "abstract_method_signature",
        "class",
        "class_declaration",
        "abstract_class_declaration",
        "class_specifier",
        "struct_specifier",
        "interface_declaration",
    }
)
_BINDING_TYPES = frozenset(
    {"variable_declarator", "public_field_definition", "field_definition"}
)
_WRAPPER_TYPES = frozenset(
    {"decorated_definition", "template_declaration", "export_statement"}
)
_MAX_CHUNK_CHARS = 1500


@dataclass(frozen=True, slots=True)
class _Symbol:
    declaration: Node
    name: str
    scope: str | None
    signature: str


def _node_text(source: bytes, node: Node) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _cpp_declarator_name(node: Node) -> Node | None:
    current = node.child_by_field_name("declarator")
    while current is not None:
        nested = current.child_by_field_name("declarator")
        if nested is None and current.type == "parenthesized_declarator":
            nested = next(iter(current.named_children), None)
        if nested is None:
            return current
        current = nested
    return None


def _find_symbol(node: Node, source: bytes, scope: str | None) -> _Symbol | None:
    if node.type not in _SYMBOL_TYPES:
        return None

    declaration = node
    name_node = node.child_by_field_name("name")
    if node.type == "function_definition" and name_node is None:
        name_node = _cpp_declarator_name(node)
    if (
        node.type in {"class_specifier", "struct_specifier"}
        and node.child_by_field_name("body") is None
    ):
        return None

    parent = node.parent
    if (
        parent is not None
        and parent.type in _BINDING_TYPES
        and parent.child_by_field_name("value") == node
    ):
        name_node = parent.child_by_field_name("name") or parent.child_by_field_name(
            "property"
        )
        declaration = parent
        statement = declaration.parent
        if (
            statement is not None
            and statement.type in {"lexical_declaration", "variable_declaration"}
            and sum(
                child.type == "variable_declarator"
                for child in statement.named_children
            )
            == 1
        ):
            declaration = statement
    if name_node is None:
        return None

    while declaration.parent is not None and declaration.parent.type in _WRAPPER_TYPES:
        declaration = declaration.parent

    name = _node_text(source, name_node)
    if name_node.type == "qualified_identifier":
        qualifier, _, name = name.rpartition("::")
        scope = "::".join(part for part in (scope, qualifier) if part)

    body = node.child_by_field_name("body")
    signature_end = body.start_byte if body is not None else node.end_byte
    signature = (
        source[declaration.start_byte : signature_end]
        .decode("utf-8", errors="replace")
        .strip()
    )
    return _Symbol(declaration, name, scope, signature)


def _symbols(root: Node, source: bytes) -> Iterator[_Symbol]:
    stack: list[tuple[Node, str | None]] = [(root, None)]
    while stack:
        node, scope = stack.pop()
        symbol = _find_symbol(node, source, scope)
        if symbol is not None and not node.has_error and not node.is_missing:
            yield symbol
        if symbol is not None:
            scope = ".".join(part for part in (symbol.scope, symbol.name) if part)
        elif node.type in {"namespace_definition", "internal_module"}:
            name = node.child_by_field_name("name")
            if name is not None:
                scope = ".".join(
                    part for part in (scope, _node_text(source, name)) if part
                )
        stack.extend((child, scope) for child in reversed(node.named_children))


def _line_range(node: Node) -> tuple[int, int]:
    start = node.start_point.row + 1
    end = node.end_point.row + int(node.end_point.column != 0)
    return start, max(start, end)


def _covered_lines(symbols: list[_Symbol]) -> int:
    covered = end = 0
    for start, stop in sorted(_line_range(symbol.declaration) for symbol in symbols):
        covered += max(0, stop - max(end, start - 1))
        end = max(end, stop)
    return covered


def _split_node(
    content: str, signature: str, start_line: int, end_line: int
) -> Iterator[tuple[str, int, int]]:
    if len(content) <= _MAX_CHUNK_CHARS:
        yield content, start_line, end_line
        return

    # Keep room for source even when the declaration itself has a very long signature.
    prefix = signature[:499] + "…" if len(signature) > 500 else signature
    prefix = prefix + "\n" if prefix else ""
    offset = 0
    line = start_line
    while offset < len(content):
        limit = _MAX_CHUNK_CHARS if offset == 0 else _MAX_CHUNK_CHARS - len(prefix)
        stop = min(offset + limit, len(content))
        if stop < len(content):
            boundary = content.rfind("\n", offset + limit // 2, stop)
            if boundary >= 0:
                stop = boundary + 1
        part = content[offset:stop]
        line_breaks = part.count("\n")
        last_line = line + line_breaks - int(part.endswith("\n"))
        yield (part if offset == 0 else prefix + part), line, min(last_line, end_line)
        line += line_breaks
        offset = stop


class CodeParser(BaseParser):
    extensions: ClassVar[frozenset[str]] = frozenset(_LANGUAGES)

    def parse(self, path: Path, *, sha256: str | None = None) -> list[DocumentChunk]:
        grammar = _LANGUAGES.get(path.suffix.lower())
        if grammar is None:
            return []
        language, parser_language = grammar
        path = path.resolve()
        source = path.read_text(encoding="utf-8", errors="replace")
        source_bytes = source.encode("utf-8")
        revision = sha256 if sha256 is not None else compute_file_sha256(path)
        root = Parser(parser_language).parse(source_bytes).root_node
        symbols = list(_symbols(root, source_bytes))
        total_lines = source.count("\n") + int(
            bool(source) and not source.endswith("\n")
        )
        degraded = root.has_error and _covered_lines(symbols) * 2 < total_lines
        if degraded or not symbols:
            return fallback_line_chunks(
                path,
                source,
                self.config.fallback_chunk_lines,
                self.config.fallback_overlap_lines,
                parse_degraded=degraded,
                sha256=revision,
            )

        chunks: list[DocumentChunk] = []
        for symbol in symbols:
            node = symbol.declaration
            start, end = _line_range(node)
            for index, (content, part_start, part_end) in enumerate(
                _split_node(
                    _node_text(source_bytes, node), symbol.signature, start, end
                )
            ):
                chunks.append(
                    DocumentChunk(
                        chunk_id=make_chunk_id(
                            path,
                            Modality.CODE,
                            f"ast:{node.start_byte}:{node.end_byte}:{index}",
                            revision,
                        ),
                        file_path=path.as_posix(),
                        file_sha256=revision,
                        modality=Modality.CODE,
                        embedding_space=EmbeddingSpace.TEXT,
                        content=content,
                        start_line=part_start,
                        end_line=part_end,
                        ast_metadata=ASTMetadata(
                            start_line=start,
                            end_line=end,
                            signature=symbol.signature,
                            symbol_name=symbol.name,
                            parent_scope=symbol.scope,
                            language=language,
                        ),
                    )
                )
        return chunks
