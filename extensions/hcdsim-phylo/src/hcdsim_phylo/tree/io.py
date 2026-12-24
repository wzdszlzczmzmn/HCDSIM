"""Read standard Newick and write clone tree artifacts.

External-tree initialization is adapted from HCDSIM
src/hcdsim/beta_splitting_model_tree.py at c0925e771d9075837b9521670b132e61d63071aa.
See LICENSE for the original copyright and permission notice.
"""

import csv
import math
import re
from collections import deque
from collections.abc import Iterator
from pathlib import Path

import newick

from .clone_tree import TreeNode, iter_nodes

_PART = re.compile(r"\s+|'(?:''|[^'])*'|[()\[\],:;]|[^\s'()\[\],:;]+")
_BRACKET = re.compile(r"[\[\]]")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_END_NODE = {",", ")", ";"}
_ALLOWED_PREVIOUS = {
    "(": {None, "(", ","},
    "name": {None, "(", ",", ")"},
    ":": {"name", ")", "(", ","},
    "length": {":"},
    ",": {"name", "length", ")"},
    ")": {"name", "length", ")"},
    ";": {"name", "length", ")"},
}
_MISSING_LENGTH = -1.0


def _newick_parts(text: str) -> Iterator[str]:
    """Yield lexical parts while skipping whitespace and bracketed comments."""
    offset = 0
    while offset < len(text):
        match = _PART.match(text, offset)
        if match is None:
            raise ValueError("Unterminated quoted Newick label")
        part = match[0]
        offset = match.end()
        if part == "[":
            depth = 1
            for bracket in _BRACKET.finditer(text, offset):
                depth += 1 if bracket[0] == "[" else -1
                if depth == 0:
                    offset = bracket.end()
                    break
            if depth:
                raise ValueError("Unterminated Newick comment")
        elif part == "]":
            raise ValueError("Unexpected closing bracket in Newick")
        elif not part.isspace():
            yield part


def _checked_length(part: str) -> float:
    if part.lower().endswith("cells"):
        raise ValueError("Legacy HCDSIM :Ncells is unsupported. Use numeric Newick branch lengths.")
    if not _NUMBER.fullmatch(part):
        raise ValueError(f"Expected a finite nonnegative Newick branch length, got {part!r}")
    value = float(part)
    mantissa = part.lower().split("e", 1)[0]
    negative = mantissa.startswith("-") and any(digit in "123456789" for digit in mantissa)
    if not math.isfinite(value) or negative:
        raise ValueError(f"Expected a finite nonnegative Newick branch length, got {part!r}")
    return value


def _prepare_newick(text: str) -> tuple[str, dict[str, str]]:
    """Validate framing and suffixes before letting newick parse the topology."""
    pieces = []
    names = {}
    previous = None
    depth = 0
    for part in _newick_parts(text):
        if previous == ";":
            raise ValueError("Expected exactly one Newick tree with no trailing content")
        if part in {"(", ")", ",", ":", ";"}:
            kind = part
        elif previous == ":" and not part.startswith("'"):
            kind = "length"
        else:
            kind = "name"
        if previous not in _ALLOWED_PREVIOUS[kind]:
            raise ValueError(f"Unexpected token {part!r} in Newick")

        if kind == "(":
            depth += 1
        elif kind == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced parentheses in Newick")
        elif (kind == "," and depth == 0) or (kind == ";" and depth != 0):
            raise ValueError("Unbalanced Newick tree or separator outside a subtree")

        if kind == "name":
            name = part[1:-1].replace("''", "'") if part.startswith("'") else part
            # Safe aliases preserve punctuation and literal backslashes in quoted labels.
            part = f"node{len(names)}"
            names[part] = name
        elif kind == "length":
            part = repr(_checked_length(part))
        elif kind in _END_NODE and previous != "length":
            # newick.Node.length maps both missing lengths and explicit zero to 0.0.
            pieces.append(f":{_MISSING_LENGTH}")
        pieces.append(part)
        previous = kind

    if previous != ";":
        raise ValueError("Expected one complete Newick tree ending with a semicolon")
    return "".join(pieces), names


def load_tree_from_newick(text: str) -> TreeNode:
    """Parse one rooted Newick tree and initialize IDs, depths and intervals."""
    checked_text, original_names = _prepare_newick(text)
    try:
        parsed, = newick.loads(checked_text)
    except RecursionError as exc:
        raise ValueError("Newick nesting exceeds the parser's recursion capacity") from exc

    root = TreeNode(original_names.get(parsed.name, ""))
    if root.name != "normal":
        raise ValueError("Newick root must be explicitly named 'normal'")
    if not parsed.descendants:
        raise ValueError("Newick tree must contain at least two nodes")

    # HCDSIM assigns IDs in BFS order and divides each parent interval among its children.
    queue = deque([(parsed, root)])
    named_nodes = set()
    unnamed_nodes = []
    next_id = 0
    while queue:
        source, node = queue.popleft()
        node.id = next_id
        next_id += 1
        length = source.length
        node.edge_length = None if length == _MISSING_LENGTH else length

        if node.name:
            if node.name in named_nodes:
                raise ValueError(f"Duplicate Newick node name {node.name!r}")
            named_nodes.add(node.name)
        elif source.descendants:
            unnamed_nodes.append(node)
        else:
            raise ValueError("Anonymous Newick leaf is not allowed")

        if source.descendants:
            start, end = node.interval
            child_width = (end - start) / len(source.descendants)
            for index, child_source in enumerate(source.descendants):
                child_start = start + index * child_width
                child = TreeNode(
                    original_names.get(child_source.name, ""),
                    parent=node,
                    depth=node.depth + 1,
                    interval=(child_start, child_start + child_width),
                )
                node.children.append(child)
                queue.append((child_source, child))

    next_internal_id = 1
    for node in unnamed_nodes:
        while f"internal_{next_internal_id}" in named_nodes:
            next_internal_id += 1
        node.name = f"internal_{next_internal_id}"
        next_internal_id += 1
    return root


def tree_to_newick(root: TreeNode) -> str:
    """Serialize ordered topology, labels and numeric lengths without recursion."""
    pieces = []
    stack: list[TreeNode | str] = [root]
    while stack:
        entry = stack.pop()
        if isinstance(entry, str):
            pieces.append(entry)
            continue

        label = entry.name
        if any(char.isspace() or char in "(),:;[]'\\" for char in label):
            label = "'" + label.replace("'", "''") + "'"
        if entry.edge_length is not None:
            label += f":{float(entry.edge_length)!r}"
        if entry.children:
            pieces.append("(")
            stack.append(")" + label)
            for child in reversed(entry.children[1:]):
                stack.extend((child, ","))
            stack.append(entry.children[0])
        else:
            pieces.append(label)

    return "".join(pieces) + ";"


def write_clone_nodes(root: TreeNode, path: Path) -> None:
    """Write one row per node in breadth-first order."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("node", "parent", "depth", "cell_no", "edge_length"))
        for node in iter_nodes(root):
            writer.writerow((
                node.name,
                None if node.parent is None else node.parent.name,
                node.depth,
                node.cell_no,
                node.edge_length,
            ))


def write_full_tree_tables(root: TreeNode, nodes_path: Path, observed_path: Path) -> None:
    """Write the validated full tree and its observed-cell mapping in ID order."""
    nodes = sorted(iter_nodes(root), key=lambda node: node.id)
    clone_names = {node.id: node.name for node in nodes if node.node_type == "clone_founder"}
    with (
        nodes_path.open("x", encoding="utf-8", newline="") as node_file,
        observed_path.open("x", encoding="utf-8", newline="") as observed_file,
    ):
        node_writer = csv.writer(node_file)
        observed_writer = csv.writer(observed_file)
        node_writer.writerow((
            "node_id", "node_name", "parent_id", "node_type", "clone_id", "clone_name",
            "depth", "cell_no", "interval_start", "interval_end", "edge_length",
        ))
        observed_writer.writerow(("cell_id", "cell_name", "clone_id", "clone_name"))
        for node in nodes:
            assert node.clone_id is not None
            clone_name = clone_names[node.clone_id]
            node_writer.writerow((
                node.id, node.name, None if node.parent is None else node.parent.id,
                node.node_type, node.clone_id, clone_name, node.depth, node.cell_no,
                *node.interval, node.edge_length,
            ))
            if node.node_type == "observed_cell":
                observed_writer.writerow((node.id, node.name, node.clone_id, clone_name))
