import argparse
import json
import re
import shlex
import subprocess
from collections import defaultdict
from html import escape
from math import log2
from pathlib import Path
from shutil import which

from matplotlib import colormaps
from matplotlib.colors import Normalize, to_hex


FILLER_TOKENS = {"m", "sp", "g", "f", "o", "c", "p", "k", "d"}
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT_DIR / "publication-inputs/linnaeus475.json"
DEFAULT_OUTPUT = ROOT_DIR / "publication-figures/linnaeus475_taxonomy_tree_radial.svg"
DETAIL_CLASS_PREFIX = "flagellate-Chaetoceros_didymus-"
HIGHLIGHT_COLOR = "#d9482b"
FIGURE_WIDTH = 1400
FIGURE_HEIGHT = 900
PNG_SCALE = 3


def remove_leading_fillers(tax_path):
    parts = tax_path.split("-")
    while parts and parts[0] in FILLER_TOKENS:
        parts.pop(0)
    return "-".join(parts)


def make_trie():
    return defaultdict(make_trie)


def compute_node_metrics(node):
    accuracy_sum = 0
    leaf_count = 0

    if "_class" in node:
        accuracy_sum += node["_accuracy"]
        leaf_count += 1

    for name, child in node.items():
        if not name.startswith("_"):
            compute_node_metrics(child)
            accuracy_sum += child["_accuracy_sum"]
            leaf_count += child["_leaf_count"]

    node["_leaf_count"] = leaf_count
    node["_accuracy_sum"] = accuracy_sum


def escape_dot(value):
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def node_diameter(leaf_count):
    return 0.19 + 0.06 * log2(leaf_count + 1)


def add_nodes(lines, node, norm, cmap, parent=None, next_id=None):
    if next_id is None:
        next_id = [0]

    for name, child in node.items():
        if name.startswith("_"):
            continue

        node_name = f"node_{next_id[0]}"
        next_id[0] += 1
        child["_node_id"] = node_name
        leaf_count = child.get("_leaf_count", 1)
        size = node_diameter(leaf_count)
        accuracy = child.get("_accuracy_sum", 0) / leaf_count if leaf_count else 0
        fillcolor = to_hex(cmap(norm(accuracy)))
        tooltip = child.get("_class", name)

        highlighted = child.get("_highlight_subtree", False)
        outline_color = HIGHLIGHT_COLOR if highlighted else fillcolor
        pen_width = "2.2" if highlighted else "0"
        lines.append(
            f'  {node_name} [label="", shape="circle", width="{size}", '
            f'height="{size}", fixedsize="true", style="filled", '
            f'fillcolor="{fillcolor}", color="{outline_color}", penwidth="{pen_width}", '
            f'tooltip="{escape_dot(tooltip)}"];'
        )
        if parent:
            edge_attributes = (
                f' [color="{HIGHLIGHT_COLOR}", penwidth="1.5"]' if highlighted else ""
            )
            lines.append(f"  {parent} -- {node_name}{edge_attributes};")
        add_nodes(lines, child, norm, cmap, node_name, next_id)


def load_linnaeus475(input_path):
    with input_path.open(encoding="utf-8") as input_file:
        records = json.load(input_file)["classes"]

    included = []
    for record in records:
        cleaned = remove_leading_fillers(record["className"])
        path = cleaned.split("-")[::-1]
        if path and path[0] == "Eukarya":
            included.append((record, path))
    return records, included


def node_accuracy(node):
    leaf_count = node.get("_leaf_count", 0)
    return node.get("_accuracy_sum", 0) / leaf_count if leaf_count else 0


def find_detail_nodes(trie, record, path):
    node = trie
    path_nodes = []
    for part in path:
        node = node[part]
        path_nodes.append(node)

    scientific_lineage = [item for item in record["lineage"] if item["rank"] != "label"]
    labels = [(item["rank"].title(), item["name"]) for item in scientific_lineage]
    labels.append(("Morphology", record["className"].split("-", 1)[0]))
    if len(labels) != len(path_nodes):
        raise ValueError("Detail class lineage does not match its canonical class path")
    return list(zip(labels, path_nodes))


def parse_plain_layout(plain_output):
    layout = {}
    for line in plain_output.splitlines():
        fields = shlex.split(line)
        if fields and fields[0] == "node":
            layout[fields[1]] = {
                "x": float(fields[2]),
                "y": float(fields[3]),
                "width": float(fields[4]),
            }
    return layout


def collect_graph_structure(node, nodes=None, edges=None, parent_id=None):
    if nodes is None:
        nodes = {}
        edges = []
    for name, child in node.items():
        if name.startswith("_"):
            continue
        node_id = child["_node_id"]
        nodes[node_id] = child
        if parent_id:
            edges.append((parent_id, node_id))
        collect_graph_structure(child, nodes, edges, node_id)
    return nodes, edges


def collect_descendant_ids(node):
    node_ids = {node["_node_id"]}
    for name, child in node.items():
        if not name.startswith("_"):
            node_ids.update(collect_descendant_ids(child))
    return node_ids


def mark_subtree(node):
    node["_highlight_subtree"] = True
    for name, child in node.items():
        if not name.startswith("_"):
            mark_subtree(child)


def transform_subtree_layout(detail_nodes, selected_ids, layout):
    path_ids = [node["_node_id"] for _, node in detail_nodes]
    genus_index = next(
        index for index, ((rank, _), _) in enumerate(detail_nodes) if rank == "Genus"
    )
    root_position = layout[path_ids[0]]
    genus_position = layout[path_ids[genus_index]]
    direction_x = genus_position["x"] - root_position["x"]
    direction_y = genus_position["y"] - root_position["y"]
    direction_length = (direction_x ** 2 + direction_y ** 2) ** 0.5
    vertical_x = direction_x / direction_length
    vertical_y = direction_y / direction_length
    horizontal_x = -vertical_y
    horizontal_y = vertical_x

    rotated = {}
    for node_id in selected_ids:
        relative_x = layout[node_id]["x"] - root_position["x"]
        relative_y = layout[node_id]["y"] - root_position["y"]
        rotated[node_id] = (
            relative_x * horizontal_x + relative_y * horizontal_y,
            relative_x * vertical_x + relative_y * vertical_y,
        )

    min_x = min(position[0] for position in rotated.values())
    max_x = max(position[0] for position in rotated.values())
    min_y = min(position[1] for position in rotated.values())
    max_y = max(position[1] for position in rotated.values())
    graph_left, graph_right = 985, 1095
    graph_top, graph_bottom = 70, 735
    scale = min(
        (graph_right - graph_left) / max(max_x - min_x, 1),
        (graph_bottom - graph_top) / max(max_y - min_y, 1),
    )
    offset_x = (graph_left + graph_right - scale * (min_x + max_x)) / 2
    offset_y = (graph_top + graph_bottom - scale * (min_y + max_y)) / 2
    transformed = {
        node_id: (offset_x + scale * x, offset_y + scale * y)
        for node_id, (x, y) in rotated.items()
    }
    return transformed, scale


def render_detail_panel(detail_nodes, trie, layout, norm, cmap):
    rank_x = 965
    name_x = 1120
    graph_nodes, graph_edges = collect_graph_structure(trie)
    genus_node = next(node for (rank, _), node in detail_nodes if rank == "Genus")
    subtree_ids = collect_descendant_ids(genus_node)
    selected_ids = {node["_node_id"] for _, node in detail_nodes}
    selected_ids.update(subtree_ids)
    positions, scale = transform_subtree_layout(detail_nodes, selected_ids, layout)
    lines = [
        '<defs><linearGradient id="accuracy-gradient" x1="0" y1="0" x2="1" y2="0">'
    ]
    for index in range(11):
        value = index / 10
        lines.append(
            f'<stop offset="{value:.1f}" stop-color="{to_hex(cmap(norm(value)))}"/>'
        )
    lines.append("</linearGradient></defs>")

    for parent_id, child_id in graph_edges:
        if parent_id in selected_ids and child_id in selected_ids:
            parent_x, parent_y = positions[parent_id]
            child_x, child_y = positions[child_id]
            in_subtree = parent_id in subtree_ids
            edge_color = HIGHLIGHT_COLOR if in_subtree else "#777"
            edge_width = 1.5 if in_subtree else 0.8
            lines.append(
                f'<line x1="{parent_x:.2f}" y1="{parent_y:.2f}" '
                f'x2="{child_x:.2f}" y2="{child_y:.2f}" '
                f'stroke="{edge_color}" stroke-width="{edge_width}"/>'
            )

    for node_id in selected_ids:
        node = graph_nodes[node_id]
        x, y = positions[node_id]
        radius = max(2.2, layout[node_id]["width"] * scale / 2)
        fillcolor = to_hex(cmap(norm(node_accuracy(node))))
        in_subtree = node_id in subtree_ids
        stroke = HIGHLIGHT_COLOR if in_subtree else "none"
        stroke_width = 1.8 if in_subtree else 0
        lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{fillcolor}" '
            f'stroke="{stroke}" stroke-width="{stroke_width}"/>'
        )

    for (rank, taxon), node in detail_nodes:
        _, y = positions[node["_node_id"]]
        if rank == "Order":
            taxon = taxon.replace(" incertae sedis", "")
        if rank == "Species":
            taxon = ""
        elif rank == "Morphology":
            taxon = ""
        lines.append(
            f'<text x="{rank_x}" y="{y + 6}" font-size="18" text-anchor="end" '
            f'font-family="Arial, sans-serif">{escape(rank)}</text>'
        )
        if taxon:
            lines.append(
                f'<text x="{name_x}" y="{y + 6}" font-size="18" '
                f'font-family="Arial, sans-serif">{escape(taxon)}</text>'
            )

    colorbar_x = 950
    colorbar_y = 810
    colorbar_width = 400
    colorbar_height = 32
    lines.append(
        f'<text x="{colorbar_x + colorbar_width / 2}" y="790" font-size="18" '
        'font-family="Arial, sans-serif" text-anchor="middle">'
        'Mean descendant-class recall</text>'
    )
    lines.append(
        f'<rect x="{colorbar_x}" y="{colorbar_y}" width="{colorbar_width}" '
        f'height="{colorbar_height}" '
        'fill="url(#accuracy-gradient)" stroke="#333" stroke-width="0.8"/>'
    )
    for index in range(6):
        value = index / 5
        x = colorbar_x + colorbar_width * value
        lines.extend(
            [
                f'<line x1="{x}" y1="{colorbar_y + colorbar_height}" '
                f'x2="{x}" y2="{colorbar_y + colorbar_height + 8}" '
                'stroke="#333" stroke-width="0.8"/>',
                f'<text x="{x}" y="{colorbar_y + colorbar_height + 27}" font-size="16" '
                f'font-family="Arial, sans-serif" text-anchor="middle">{value:.1f}</text>',
            ]
        )
    return "\n".join(lines), len(subtree_ids)


def compose_figure(radial_svg, detail_panel, source_position):
    view_box_match = re.search(r'viewBox="([^"]+)"', radial_svg)
    if not view_box_match:
        raise ValueError("Graphviz SVG is missing a viewBox")
    view_box = [float(value) for value in view_box_match.group(1).split()]
    panel_x, panel_y, panel_width, panel_height = 10, 40, 880, 850
    panel_scale = min(panel_width / view_box[2], panel_height / view_box[3])
    source_x = (
        panel_x
        + (panel_width - view_box[2] * panel_scale) / 2
        + (source_position["x"] * 72 - view_box[0]) * panel_scale
    )
    source_y = (
        panel_y
        + (panel_height - view_box[3] * panel_scale) / 2
        + (view_box[3] - source_position["y"] * 72 - view_box[1]) * panel_scale
    )
    svg_start = radial_svg.index(">", radial_svg.index("<svg")) + 1
    svg_body = radial_svg[svg_start:radial_svg.rindex("</svg>")]
    return "\n".join(
        [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<svg xmlns="http://www.w3.org/2000/svg" '
            f'xmlns:xlink="http://www.w3.org/1999/xlink" width="{FIGURE_WIDTH}" '
            f'height="{FIGURE_HEIGHT}" viewBox="0 0 {FIGURE_WIDTH} {FIGURE_HEIGHT}">',
            f'<rect width="{FIGURE_WIDTH}" height="{FIGURE_HEIGHT}" fill="white"/>',
            '<text x="18" y="31" font-size="25" font-weight="600" '
            'fill="#303030" font-family="Arial, sans-serif">(a)</text>',
            '<text x="66" y="31" font-size="25" font-weight="600" fill="#303030" '
            'font-family="Arial, sans-serif">Full Eukaryotic hierarchy</text>',
            f'<svg x="{panel_x}" y="{panel_y}" width="{panel_width}" '
            f'height="{panel_height}" '
            f'viewBox="{view_box_match.group(1)}" preserveAspectRatio="xMidYMid meet">',
            svg_body,
            "</svg>",
            f'<line x1="{source_x:.2f}" y1="{source_y:.2f}" '
            f'x2="897" y2="25" stroke="{HIGHLIGHT_COLOR}" '
            'stroke-width="1.5"/>',
            f'<circle cx="897" cy="25" r="3.5" fill="{HIGHLIGHT_COLOR}"/>',
            '<text x="910" y="31" font-size="25" font-weight="600" '
            'fill="#303030" font-family="Arial, sans-serif">(b)</text>',
            '<text x="958" y="31" font-size="25" font-weight="600" fill="#303030" '
            'font-family="Arial, sans-serif">Chaetoceros subtree</text>',
            detail_panel,
            "</svg>",
        ]
    )


def render_radial_tree(input_path, output_path):
    records, included = load_linnaeus475(input_path)
    trie = make_trie()
    for record, path in included:
        node = trie
        for part in path:
            node = node[part]
        node["_class"] = record["className"]
        node["_accuracy"] = record["accuracy"]
        node["_support"] = record["support"]

    compute_node_metrics(trie)
    norm = Normalize(vmin=0, vmax=1)
    cmap = colormaps["viridis"]
    detail_matches = [
        (record, path)
        for record, path in included
        if record["className"].startswith(DETAIL_CLASS_PREFIX)
    ]
    if len(detail_matches) != 1:
        raise ValueError(f"Expected one detail class, found {len(detail_matches)}")
    detail_record, detail_path = detail_matches[0]
    detail_nodes = find_detail_nodes(trie, detail_record, detail_path)
    genus_node = next(node for (rank, _), node in detail_nodes if rank == "Genus")
    mark_subtree(genus_node)

    dot_lines = [
        "graph taxonomy_tree_radial {",
        '  graph [layout="twopi", ranksep="1.3"];',
        '  edge [arrowhead="none", color="#747474", penwidth="0.7"];',
    ]
    add_nodes(dot_lines, trie, norm, cmap)
    dot_lines.append("}")

    radial_svg = subprocess.run(
        ["dot", "-Ktwopi", "-Tsvg"],
        input="\n".join(dot_lines),
        text=True,
        check=True,
        capture_output=True,
    ).stdout
    plain_layout = parse_plain_layout(
        subprocess.run(
            ["dot", "-Ktwopi", "-Tplain"],
            input="\n".join(dot_lines),
            text=True,
            check=True,
            capture_output=True,
        ).stdout
    )
    detail_panel, detail_node_count = render_detail_panel(
        detail_nodes, trie, plain_layout, norm, cmap
    )
    figure_svg = compose_figure(
        radial_svg,
        detail_panel,
        plain_layout[genus_node["_node_id"]],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(figure_svg, encoding="utf-8")
    png_output_path = output_path.with_suffix(".png")
    if which("rsvg-convert"):
        subprocess.run(
            [
                "rsvg-convert",
                "-w",
                str(FIGURE_WIDTH * PNG_SCALE),
                "-h",
                str(FIGURE_HEIGHT * PNG_SCALE),
                str(output_path),
                "-o",
                str(png_output_path),
            ],
            check=True,
        )

    total_support = sum(record["support"] for record, _ in included)
    mean_class_recall = sum(record["accuracy"] for record, _ in included) / len(included)
    print(f"Classes included beneath Eukarya: {len(included)} of {len(records)}")
    print(f"Included support: {total_support}")
    print(f"Propagated Eukarya mean class recall: {mean_class_recall:.4f}")
    print(f"Chaetoceros detail nodes: {detail_node_count}")
    print(f"Saved: {output_path}")
    if which("rsvg-convert"):
        print(f"Saved: {png_output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render the Linnaeus475 radial taxonomy tree with propagated accuracies."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    render_radial_tree(args.input, args.output)