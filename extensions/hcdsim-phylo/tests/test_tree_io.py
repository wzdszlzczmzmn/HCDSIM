import newick
import pytest

from hcdsim_phylo.tree.clone_tree import validate_tree
from hcdsim_phylo.tree.io import load_tree_from_newick, tree_to_newick


def _node_rows(root):
    return [
        (node.id, node.name, node.parent.name if node.parent else None,
         node.depth, node.edge_length, node.interval)
        for node in validate_tree(root)
    ]


def test_external_newick_preserves_order_and_initializes_nodes():
    text = "[&R]((inner_leaf:1.25e-2)internal:0.0,[comment]second,third:0)normal:0.4;"
    root = load_tree_from_newick(text)

    assert _node_rows(root) == [
        (0, "normal", None, 0, 0.4, (0.0, 1.0)),
        (1, "internal", "normal", 1, 0.0, (0.0, 1 / 3)),
        (2, "second", "normal", 1, None, (1 / 3, 2 / 3)),
        (3, "third", "normal", 1, 0.0, (2 / 3, 1.0)),
        (4, "inner_leaf", "internal", 2, 0.0125, (0.0, 1 / 3)),
    ]
    serialized = tree_to_newick(root)
    assert serialized == "((inner_leaf:0.0125)internal:0.0,second,third:0.0)normal:0.4;"
    assert _node_rows(load_tree_from_newick(serialized)) == _node_rows(root)
    parsed, = newick.loads(serialized)
    assert [child.name for child in parsed.descendants] == ["internal", "second", "third"]


def test_quoted_labels_and_nested_comments_round_trip():
    text = r"('label; (one) [x]: comma,','O''Brien','path \name:part')[a[nested]]'normal';"
    root = load_tree_from_newick(text)
    assert [node.name for node in root.children] == [
        "label; (one) [x]: comma,", "O'Brien", r"path \name:part"
    ]
    assert _node_rows(load_tree_from_newick(tree_to_newick(root))) == _node_rows(root)


def test_anonymous_internal_names_are_deterministic_and_do_not_conflict():
    text = "(((tip):0)outer,(other),internal_1,internal_3)normal;"
    rows = _node_rows(load_tree_from_newick(text))
    assert [row[1] for row in rows] == [
        "normal", "outer", "internal_2", "internal_1", "internal_3", "internal_4", "other", "tip"
    ]
    assert _node_rows(load_tree_from_newick(text)) == rows


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "complete Newick"),
        ("(a,b)normal", "semicolon"),
        ("(a,b)normal; trailing", "no trailing content"),
        ("(a,b)normal;(c,d)normal;", "exactly one"),
        ("(a,b)normal;;", "exactly one"),
        ("(a,b)wrong;", "named 'normal'"),
        ("(a,b);", "named 'normal'"),
        ("normal;", "at least two"),
        ("(a,'a')normal;", "Duplicate"),
        ("((a)b,b)normal;", "Duplicate"),
        ("(normal,b)normal;", "Duplicate"),
        ("('',b)normal;", "Anonymous"),
        ("(:1,b)normal;", "Anonymous"),
        ("(a,,b)normal;", "Unexpected token"),
        ("()normal;", "Unexpected token"),
        ("((a)b,c normal;", "Unexpected token"),
        ("(a,b;", "Unbalanced"),
        ("(a,b))normal;", "Unbalanced"),
        ("(a,b)normal,extra;", "separator outside"),
        ("((a)(b),c)normal;", "Unexpected token"),
        ("(a:1:2,b)normal;", "Unexpected token"),
        ("(a:1 2,b)normal;", "Unexpected token"),
        ("(a:,b)normal;", "Unexpected token"),
        ("(a:'0',b)normal;", "Unexpected token"),
        ("(a,'b)normal;", "Unterminated quoted"),
        ("(a,b[c)normal;", "Unterminated Newick comment"),
        ("(a:-0.01,b)normal;", "nonnegative"),
        ("(a:-1e-999,b)normal;", "nonnegative"),
        ("(a:NaN,b)normal;", "finite"),
        ("(a:Inf,b)normal;", "finite"),
        ("(a:1e500,b)normal;", "finite"),
        ("(a:1_000,b)normal;", "branch length"),
        ("(clone1:50cells)normal:10cells;", "Legacy HCDSIM"),
    ],
)
def test_newick_rejects_invalid_trees(text, message):
    with pytest.raises(ValueError, match=message):
        load_tree_from_newick(text)
