import argparse
import json
import textwrap
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT_DIR / "publication-inputs/linnaeus475.json"
DEFAULT_EXEMPLARS = ROOT_DIR / "publication-inputs/taxonomy-exemplars"
DEFAULT_PROJECTION_MANIFEST = (
    ROOT_DIR / "publication-inputs/embedding-exemplars.json"
)
DEFAULT_PROJECTION_EXEMPLARS = ROOT_DIR / "publication-inputs/projection-exemplars"
DEFAULT_OUTPUT = ROOT_DIR / "publication-figures/linnaeus475_confusion_taxonomy.png"
DEFAULT_CURATED_IMAGES = ROOT_DIR / "publication-inputs/images/confusion-panels"

ZOOM_COLOR = "#00AEEF"
PHYTO_COLOR = "#52D000"
DETRITUS_COLOR = "#FF2B00"
NEUTRAL_COLOR = "#8A918C"
HIGHLIGHT_YELLOW = "#FFD400"
PANEL_EDGE = "#000000"
PANEL_FACE = "#000000"

# Panel exemplars are chosen by hand rather than by confusion rank so that the
# curated images can be used. Coscinodiscus round/square is the highlighted pair.
HAND_PICKED_CLASSES = {
    "Copepods": [
        "m-sp-g-f-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
        "eggs-sp-g-f-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
        "frilly_antennae-sp-g-f-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
        "octomoms-sp-g-f-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
        "nauplii-sp-g-f-o-Copepoda-Arthropoda-Animalia-Eukarya",
        "m-sp-Eudiaptomus-Diaptomidae-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
    ],
    "Diatoms": [
        "round-sp-Coscinodiscus-Coscinodiscaceae-Coscinodiscales-"
        "Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
        "square-sp-Coscinodiscus-Coscinodiscaceae-Coscinodiscales-"
        "Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
        "m-sp-Navicula-Naviculaceae-Naviculales-Bacillariophyceae-"
        "Heterokontophyta-Chromista-Eukarya",
        "flagellate-sp-Chaetoceros-Chaetocerotaceae-"
        "Chaetocerotanae_incertae_sedis-Bacillariophyceae-Heterokontophyta-"
        "Chromista-Eukarya",
        "m-Guinardia_deliculata-Guinardia-Rhizosoleniaceae-Rhizosoleniales-"
        "Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
        "m-sp-Hemiaulus-Hemiaulaceae-Hemiaulales-Bacillariophyceae-"
        "Heterokontophyta-Chromista-Eukarya",
        "Box_chain-sp-g-f-o-Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
    ],
    "Ciliates": [
        "m-Strombidium_capitatum-Strombidium-Strombidiidae-Choreotrichida-"
        "Oligotrichea-Ciliophora-Chromista-Eukarya",
        "morphotype2-sp-Strombidium-Strombidiidae-Choreotrichida-Oligotrichea-"
        "Ciliophora-Chromista-Eukarya",
        "m-sp-Euplotes-Euplotidae-Euplotida-Spirotrichea-Ciliophora-Chromista-"
        "Eukarya",
        "m-Tontonia_appendiculariformis-Tontonia-Tontoniidae-Oligotrichida-"
        "Oligotrichea-Ciliophora-Chromista-Eukarya",
        "m-sp-g-f-Tintinnida-Spirotrichea-Ciliophora-Chromista-Eukarya",
        "m-sp-Mesodinium-Mesodiniidae-Cyclotrichiida-Litostomatea-Ciliophora-"
        "Chromista-Eukarya",
    ],
}

CURATED_IMAGE_GROUPS = {
    "Copepods": [
        "109461.jpg",
        "15209.jpg",
        "18666.jpg",
        "64089.jpg",
        "82753.jpg",
        "SPC-EAWAG-0P5X-1527127004939192-1268855920285-069939-054-1732-42-496-328.jpeg",
        "SPC-UW-1536519751310178-723004496459-000857-161-2744-1612-88-64.png",
        "SPC-UW-1533906600138153-221874945863-004862-319-3186-258-317-308.png",
    ],
    "Diatoms": [
        "9091-0.jpg",
        "IFCB1_2010_012_194611_00095.png",
        "IFCB1_2012_260_034655_00832.png",
        "IFCB5_2012_003_014750_00171.png",
        "IFCB5_2012_052_025703_02055.png",
        "IFCB5_2012_242_010357_05493.png",
        "IFCB5_2012_242_010357_05519.png",
        "S04a_012548_00002_splat.tif",
        "S25c_002545_00002_splat.tif",
        "Station15_000941_00003_splat.tif",
    ],
    "Ciliates": [
        "IFCB1_2009_158_182808_00608.png",
        "IFCB1_2012_167_164059_00286.png",
        "IFCB1_2014_150_192358_02360.png",
        "IFCB1_2014_176_155350_01815.png",
        "IFCB1_2006_361_004644_00117.png",
        "IFCB1_2009_133_123322_00123.png",
        "IFCB5_2013_067_224713_02838.png",
        "IFCB5_2013_127_202414_03462.png",
    ],
}

CURATED_IMAGE_TARGETS = {
    "109461.jpg": "octomoms-sp-g-f-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
    "15209.jpg": "octomoms-sp-g-f-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
    "18666.jpg": "frilly_antennae-sp-g-f-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
    "64089.jpg": "m-sp-g-f-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
    "82753.jpg": "eggs-sp-g-f-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
    "9091-0.jpg": "m-sp-Navicula-Naviculaceae-Naviculales-Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
    "IFCB1_2009_158_182808_00608.png": "m-Strombidium_capitatum-Strombidium-Strombidiidae-Choreotrichida-Oligotrichea-Ciliophora-Chromista-Eukarya",
    "IFCB1_2006_361_004644_00117.png": "m-sp-g-f-Tintinnida-Spirotrichea-Ciliophora-Chromista-Eukarya",
    "IFCB1_2009_133_123322_00123.png": "m-sp-Mesodinium-Mesodiniidae-Cyclotrichiida-Litostomatea-Ciliophora-Chromista-Eukarya",
    "IFCB1_2010_012_194611_00095.png": "flagellate-sp-Chaetoceros-Chaetocerotaceae-Chaetocerotanae_incertae_sedis-Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
    "IFCB1_2012_167_164059_00286.png": "m-Tontonia_appendiculariformis-Tontonia-Tontoniidae-Oligotrichida-Oligotrichea-Ciliophora-Chromista-Eukarya",
    "IFCB1_2012_260_034655_00832.png": "flagellate-sp-Chaetoceros-Chaetocerotaceae-Chaetocerotanae_incertae_sedis-Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
    "IFCB5_2013_067_224713_02838.png": "m-sp-Euplotes-Euplotidae-Euplotida-Spirotrichea-Ciliophora-Chromista-Eukarya",
    "IFCB1_2014_150_192358_02360.png": "morphotype2-sp-Strombidium-Strombidiidae-Choreotrichida-Oligotrichea-Ciliophora-Chromista-Eukarya",
    "IFCB1_2014_176_155350_01815.png": "m-sp-Euplotes-Euplotidae-Euplotida-Spirotrichea-Ciliophora-Chromista-Eukarya",
    "IFCB5_2012_003_014750_00171.png": "m-Guinardia_deliculata-Guinardia-Rhizosoleniaceae-Rhizosoleniales-Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
    "IFCB5_2012_052_025703_02055.png": "m-Guinardia_deliculata-Guinardia-Rhizosoleniaceae-Rhizosoleniales-Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
    "IFCB5_2012_242_010357_05493.png": "m-sp-Hemiaulus-Hemiaulaceae-Hemiaulales-Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
    "IFCB5_2012_242_010357_05519.png": "m-sp-Hemiaulus-Hemiaulaceae-Hemiaulales-Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
    "IFCB5_2013_127_202414_03462.png": "m-Tontonia_appendiculariformis-Tontonia-Tontoniidae-Oligotrichida-Oligotrichea-Ciliophora-Chromista-Eukarya",
    "S04a_012548_00002_splat.tif": "round-sp-Coscinodiscus-Coscinodiscaceae-Coscinodiscales-Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
    "S25c_002545_00002_splat.tif": "square-sp-Coscinodiscus-Coscinodiscaceae-Coscinodiscales-Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
    "SPC-EAWAG-0P5X-1527127004939192-1268855920285-069939-054-1732-42-496-328.jpeg": "m-sp-Eudiaptomus-Diaptomidae-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
    "SPC-UW-1536519751310178-723004496459-000857-161-2744-1612-88-64.png": "nauplii-sp-g-f-o-Copepoda-Arthropoda-Animalia-Eukarya",
    "SPC-UW-1533906600138153-221874945863-004862-319-3186-258-317-308.png": "m-sp-g-f-Calanoida-Copepoda-Arthropoda-Animalia-Eukarya",
    "Station15_000941_00003_splat.tif": "Box_chain-sp-g-f-o-Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
}


def lineage_names(record):
    return {item["name"] for item in record["lineage"] if item["rank"] != "label"}


def has_taxon(record, *names):
    return bool(lineage_names(record).intersection(names))


def taxonomy_order(classes):
    return sorted(
        range(len(classes)),
        key=lambda index: tuple(reversed(classes[index]["className"].split("-"))),
    )


def group_positions(classes, order, predicate):
    positions = [position for position, index in enumerate(order) if predicate(classes[index])]
    if not positions:
        raise ValueError("Taxonomic group has no matching classes")
    return min(positions), max(positions), positions


def draw_block(
    axis,
    bounds,
    color,
    label,
    label_side="left",
    linewidth=1.4,
    label_y=None,
    label_x=None,
    label_va="center",
    fontsize=13.5,
    fontweight="semibold",
    zorder=4,
):
    start, end = bounds
    size = end - start + 1
    axis.add_patch(
        Rectangle(
            (start - 0.5, start - 0.5),
            size,
            size,
            fill=False,
            edgecolor=color,
            linewidth=linewidth,
            zorder=zorder,
            clip_on=False,
        )
    )
    if label_side == "left":
        label_position = (start + end) / 2 if label_y is None else label_y
        text_anchor = {
            "bottom": (1, 0),
            "center": (1, 0.5),
            "top": (1, 1),
        }[label_va]
        axis.annotate(
            label,
            xy=(start - 0.5, (start + end) / 2),
            xytext=(-50, label_position),
            textcoords="data",
            ha="right",
            va=label_va,
            color=color,
            fontsize=fontsize,
            fontweight=fontweight,
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "linewidth": linewidth * 1.1,
                "relpos": text_anchor,
            },
            annotation_clip=False,
            zorder=zorder,
        )
    else:
        label_position = (start + end) / 2 if label_y is None else label_y
        axis.annotate(
            label,
            xy=(end + 0.5, (start + end) / 2),
            xytext=(525 if label_x is None else label_x, label_position),
            textcoords="data",
            ha="left",
            va="center",
            color=color,
            fontsize=fontsize,
            fontweight=fontweight,
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": linewidth * 1.1},
            annotation_clip=False,
            zorder=zorder,
        )


def exemplar_path(exemplar_dir, class_id):
    candidates = [
        exemplar_dir / f"{class_id:03d}.webp",
        exemplar_dir / f"{class_id:03d}-1.webp",
        exemplar_dir / f"{class_id:03d}-2.webp",
    ]
    return next((path for path in candidates if path.exists()), None)


def choose_confusion_pairs(normalized_matrix, bounds, classes, order, pair_count=3, max_distance=8):
    start, end = bounds
    candidates = []
    for first_position in range(start, end + 1):
        upper = min(end, first_position + max_distance)
        for second_position in range(first_position + 1, upper + 1):
            first_id = order[first_position]
            second_id = order[second_position]
            first_name = classes[first_id]["name"]
            second_name = classes[second_id]["name"]
            if first_name == second_name:
                continue
            forward = normalized_matrix[first_position, second_position]
            reverse = normalized_matrix[second_position, first_position]
            total_confusion = forward + reverse
            if total_confusion == 0:
                continue
            distance = second_position - first_position
            score = total_confusion / np.sqrt(distance)
            candidates.append(
                (
                    score,
                    total_confusion,
                    first_position,
                    second_position,
                    forward,
                    reverse,
                )
            )

    used_positions = set()
    used_names = set()
    selected = []
    for _, total, first_position, second_position, forward, reverse in sorted(
        candidates, reverse=True
    ):
        first_id = order[first_position]
        second_id = order[second_position]
        names = {classes[first_id]["name"], classes[second_id]["name"]}
        if (
            first_position in used_positions
            or second_position in used_positions
            or names.intersection(used_names)
        ):
            continue
        selected.append(
            {
                "class_ids": (first_id, second_id),
                "positions": (first_position, second_position),
                "distance": second_position - first_position,
                "forward": forward,
                "reverse": reverse,
                "total": total,
            }
        )
        used_positions.update((first_position, second_position))
        used_names.update(names)
        if len(selected) == pair_count:
            break
    if len(selected) != pair_count:
        raise ValueError(f"Found only {len(selected)} distinct confusion pairs in bounds {bounds}")
    return selected


def projection_exemplar_paths(manifest_path, exemplar_dir):
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        int(class_id): exemplar_dir / Path(records[0]["image"]).name
        for class_id, records in payload["classes"].items()
        if records
    }


def add_exemplars(
    fig,
    matrix_axis,
    classes,
    pairs,
    exemplar_dir,
    projection_paths,
    columns,
    rows,
    image_size,
    color,
):
    for pair_index, pair in enumerate(pairs, start=1):
        pair_y = rows[pair_index - 1]
        fig.text(
            columns[0] - 0.012,
            pair_y + image_size[1] / 2,
            str(pair_index),
            color=color,
            fontsize=13,
            fontweight="bold",
            ha="center",
            va="center",
        )
        first_position, second_position = pair["positions"]
        target_cells = ((second_position, first_position), (first_position, second_position))
        for class_id, target_cell, image_x in zip(pair["class_ids"], target_cells, columns):
            projection_path = projection_paths.get(class_id)
            image_path = (
                projection_path
                if projection_path is not None and projection_path.exists()
                else exemplar_path(exemplar_dir, class_id)
            )
            if image_path is None:
                continue
            image_axis = fig.add_axes([image_x, pair_y, image_size[0], image_size[1]])
            image_axis.imshow(mpimg.imread(image_path), cmap="gray")
            image_axis.set_xticks([])
            image_axis.set_yticks([])
            for spine in image_axis.spines.values():
                spine.set_color(color)
                spine.set_linewidth(0.8)
            image_axis.set_title(
                textwrap.fill(classes[class_id]["name"], width=18),
                fontsize=10.5,
                pad=4,
                linespacing=0.95,
            )

            matrix_axis.add_patch(
                Rectangle(
                    (target_cell[0] - 0.5, target_cell[1] - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor=color,
                    linewidth=1.0,
                    zorder=7,
                )
            )
            matrix_axis.text(
                target_cell[0],
                target_cell[1],
                str(pair_index),
                color=color,
                fontsize=8.5,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=8,
            )


def add_zoom_source_marker(axis, bounds, panel_label, color):
    start, end = bounds
    axis.text(
        end - 2,
        start + 2,
        panel_label,
        color=color,
        fontsize=12,
        fontweight="bold",
        ha="right",
        va="top",
        bbox={"boxstyle": "square,pad=0.16", "facecolor": "white", "edgecolor": color},
        zorder=8,
    )


def plot_zoom(axis, normalized_matrix, bounds, color):
    start, end = bounds
    padding = 1.5
    axis.imshow(
        normalized_matrix,
        cmap="viridis",
        interpolation="nearest",
        norm=PowerNorm(gamma=0.18, vmin=0, vmax=1),
    )
    axis.set_xlim(start - padding, end + padding)
    axis.set_ylim(end + padding, start - padding)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color(color)
        spine.set_linewidth(1.3)


def segments_cross(first, second):
    def orientation(start, end, point):
        return ((end[0] - start[0]) * (point[1] - start[1])) - (
            (end[1] - start[1]) * (point[0] - start[0])
        )

    first_start, first_end = first
    second_start, second_end = second
    return (
        orientation(first_start, first_end, second_start)
        * orientation(first_start, first_end, second_end)
        < 0
        and orientation(second_start, second_end, first_start)
        * orientation(second_start, second_end, first_end)
        < 0
    )


def segment_enters_box(segment, box):
    start, end = segment
    x, y, width, height = box
    delta_x = end[0] - start[0]
    delta_y = end[1] - start[1]
    lower, upper = 0.0, 1.0
    for coefficient, distance in (
        (-delta_x, start[0] - x),
        (delta_x, x + width - start[0]),
        (-delta_y, start[1] - y),
        (delta_y, y + height - start[1]),
    ):
        if abs(coefficient) < 1e-12:
            if distance < 0:
                return False
            continue
        ratio = distance / coefficient
        if coefficient < 0:
            lower = max(lower, ratio)
        else:
            upper = min(upper, ratio)
        if lower > upper:
            return False
    return upper > 1e-6 and lower < 1 - 1e-6


def trim_white_border(image):
    """Exemplars are letterboxed onto a white canvas; drop that padding."""
    limit = 0.96 if image.dtype.kind == "f" else 245
    content = (image[..., :3] < limit).any(axis=2)
    rows = np.flatnonzero(content.any(axis=1))
    columns = np.flatnonzero(content.any(axis=0))
    if rows.size == 0 or columns.size == 0:
        return image
    return image[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]


def add_reference_exemplars(fig, matrix_axis, exemplars, boxes, color, highlight_ids=()):
    if len(exemplars) != len(boxes):
        raise ValueError("Every exemplar must have one image box")
    for first_index, first_box in enumerate(boxes):
        for second_box in boxes[first_index + 1:]:
            separated = (
                first_box[0] + first_box[2] <= second_box[0]
                or second_box[0] + second_box[2] <= first_box[0]
                or first_box[1] + first_box[3] <= second_box[1]
                or second_box[1] + second_box[3] <= first_box[1]
            )
            if not separated:
                raise ValueError("Exemplar image boxes must not overlap")

    image_axes = []
    for exemplar, box in zip(exemplars, boxes):
        image_path = exemplar["image_path"]
        if not image_path.exists():
            raise FileNotFoundError(f"Missing class exemplar: {image_path}")
        image_axis = fig.add_axes(box, facecolor="white")
        image_axis.imshow(trim_white_border(mpimg.imread(image_path)))
        image_axis.set_xticks([])
        image_axis.set_yticks([])
        highlighted = exemplar["class_id"] in highlight_ids
        for spine in image_axis.spines.values():
            spine.set_color(HIGHLIGHT_YELLOW if highlighted else "white")
            spine.set_linewidth(3.5 if highlighted else 1.0)
        image_axis.set_anchor("W")
        image_axes.append(image_axis)

    fig.canvas.draw()
    rendered_boxes = [list(image_axis.get_position().bounds) for image_axis in image_axes]
    inverse_figure_transform = fig.transFigure.inverted()
    routes = []
    near_column_x = min(box[0] for box in rendered_boxes)
    for index, (exemplar, box) in enumerate(zip(exemplars, rendered_boxes)):
        anchor = tuple(
            inverse_figure_transform.transform(
                matrix_axis.transData.transform(
                    (exemplar["position"], exemplar["position"])
                )
            )
        )
        target = (box[0], box[1] + box[3] / 2)
        routes.append(
            [anchor, target]
            if index % 2 == 0
            else [anchor, (near_column_x - 0.008, target[1]), target]
        )

    segments = [
        (route[point_index], route[point_index + 1], route_index)
        for route_index, route in enumerate(routes)
        for point_index in range(len(route) - 1)
    ]
    for segment_index, (start, end, owner) in enumerate(segments):
        for other_start, other_end, other_owner in segments[segment_index + 1:]:
            if owner != other_owner and segments_cross(
                (start, end), (other_start, other_end)
            ):
                raise ValueError(
                    f"Exemplar connectors {owner} and {other_owner} cross"
                )
        for box_index, box in enumerate(rendered_boxes):
            if box_index != owner and segment_enters_box((start, end), box):
                raise ValueError(
                    f"Exemplar connector {owner} intersects image {box_index}"
                )
    for route in routes:
        for start, end in zip(route, route[1:]):
            fig.add_artist(
                Line2D(
                    [start[0], end[0]],
                    [start[1], end[1]],
                    transform=fig.transFigure,
                    color=color,
                    linewidth=1.8,
                    zorder=2,
                    clip_on=False,
                )
            )


def add_panel(fig, bounds):
    fig.add_artist(
        Rectangle(
            (bounds[0], bounds[1]),
            bounds[2],
            bounds[3],
            transform=fig.transFigure,
            facecolor=PANEL_FACE,
            edgecolor=PANEL_EDGE,
            linewidth=0.8,
            zorder=-10,
        )
    )


def add_panel_heading(fig, x, y, panel_label, title, color, subtitle=None):
    fig.text(x, y, panel_label, fontsize=24, fontweight="bold", va="top")
    fig.text(x + 0.04, y, title, color=color, fontsize=24, fontweight="semibold", va="top")
    if subtitle:
        fig.text(
            x + 0.04,
            y - 0.052,
            subtitle,
            color="#555B57",
            fontsize=14,
            va="top",
        )


def build_figure(
    input_path,
    exemplar_dir,
    projection_manifest_path,
    projection_exemplar_dir,
    curated_image_dir,
    output_path,
    show=False,
):
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    classes = payload["classes"]
    matrix = np.asarray(payload["matrix"], dtype=float)
    order = taxonomy_order(classes)
    reordered = matrix[np.ix_(order, order)]
    row_totals = reordered.sum(axis=1, keepdims=True)
    normalized = np.divide(reordered, row_totals, out=np.zeros_like(reordered), where=row_totals != 0)

    predicates = {
        "Crustaceans": lambda record: has_taxon(
            record, "Crustacea", "Maxillopoda", "Malacostraca", "Branchiopoda", "Oligostraca"
        ),
        "Copepods": lambda record: has_taxon(record, "Copepoda"),
        "Chordates": lambda record: has_taxon(record, "Chordata"),
        "Jellyfish, siphonophores,\nctenophores": lambda record: has_taxon(
            record, "Cnidaria", "Ctenophora"
        ),
        "Gastropods": lambda record: has_taxon(record, "Gastropoda"),
        "Ciliates": lambda record: has_taxon(record, "Ciliophora"),
        "Diatoms": lambda record: has_taxon(record, "Bacillariophyceae", "Bacillariophyta"),
        "Dinoflagellates": lambda record: any(
            "Dinophy" in name or name == "Dinoflagellata" for name in lineage_names(record)
        ),
        "Zooplankton": lambda record: has_taxon(record, "Animalia"),
        "Phytoplankton": lambda record: has_taxon(
            record, "Bacillariophyceae", "Bacillariophyta"
        )
        or any("Dinophy" in name for name in lineage_names(record)),
        "Detritus, aggregates": lambda record: not lineage_names(record),
    }
    groups = {
        name: group_positions(classes, order, predicate) for name, predicate in predicates.items()
    }
    fig = plt.figure(figsize=(18, 10.5), facecolor="black")
    full_axis = fig.add_axes([0.22, 0.53, 0.23, 0.42])
    copepod_axis = fig.add_axes([0.615, 0.61, 0.175, 0.30])
    diatom_axis = fig.add_axes([0.15, 0.08, 0.25, 0.35])
    ciliate_axis = fig.add_axes([0.615, 0.08, 0.175, 0.35])

    for label, position in (
        ("(a)", (0.025, 0.97)),
        ("(b)", (0.565, 0.97)),
        ("(c)", (0.025, 0.49)),
        ("(d)", (0.565, 0.49)),
    ):
        fig.text(*position, label, color="white", fontsize=28, fontweight="bold", va="top")
    fig.text(0.69, 0.94, "Copepods", color=ZOOM_COLOR, fontsize=20, fontweight="bold", ha="center")
    fig.text(0.275, 0.455, "Diatoms", color=PHYTO_COLOR, fontsize=20, fontweight="bold", ha="center")
    fig.text(0.69, 0.455, "Ciliates", color=ZOOM_COLOR, fontsize=20, fontweight="bold", ha="center")

    image = full_axis.imshow(
        normalized,
        cmap="viridis",
        interpolation="nearest",
        norm=PowerNorm(gamma=0.10, vmin=0, vmax=1),
    )
    full_axis.set_xticks([])
    full_axis.set_yticks([])
    for spine in full_axis.spines.values():
        spine.set_visible(False)

    broad_blocks = [
        ("Zooplankton", 135),
        ("Phytoplankton", 360),
        ("Detritus, aggregates", 466),
    ]
    for name, label_y in broad_blocks:
        start, end, _ = groups[name]
        draw_block(
            full_axis,
            (start, end),
            DETRITUS_COLOR if name == "Detritus, aggregates" else (
                PHYTO_COLOR if name == "Phytoplankton" else ZOOM_COLOR
            ),
            name,
            "right",
            1.8,
            label_y,
            label_x=485,
            fontsize=24,
            fontweight="bold",
            zorder=3,
        )

    for name, color, label_y, label_va in (
        ("Crustaceans", ZOOM_COLOR, None, "bottom"),
        ("Copepods", ZOOM_COLOR, None, "top"),
        ("Chordates", ZOOM_COLOR, None, "center"),
        ("Jellyfish, siphonophores,\nctenophores", ZOOM_COLOR, None, "center"),
        ("Gastropods", ZOOM_COLOR, None, "center"),
        ("Ciliates", ZOOM_COLOR, None, "center"),
        ("Diatoms", PHYTO_COLOR, None, "center"),
        ("Dinoflagellates", PHYTO_COLOR, None, "center"),
    ):
        draw_block(
            full_axis,
            groups[name][:2],
            color,
            name,
            "left",
            linewidth=2.0,
            label_y=label_y,
            label_va=label_va,
            fontsize=19,
            fontweight="normal",
            zorder=4,
        )

    for name, color in (
        ("Copepods", ZOOM_COLOR),
        ("Ciliates", ZOOM_COLOR),
        ("Diatoms", PHYTO_COLOR),
    ):
        start, end, _ = groups[name]
        size = end - start + 1
        full_axis.add_patch(
            Rectangle(
                (start - 0.5, start - 0.5),
                size,
                size,
                fill=False,
                edgecolor=color,
                linewidth=1.8,
                zorder=5,
            )
        )

    for name, panel_label, color in [
        ("Copepods", "b", ZOOM_COLOR),
        ("Diatoms", "c", PHYTO_COLOR),
        ("Ciliates", "d", ZOOM_COLOR),
    ]:
        add_zoom_source_marker(full_axis, groups[name][:2], panel_label, color)

    plot_zoom(copepod_axis, normalized, groups["Copepods"][:2], ZOOM_COLOR)
    plot_zoom(diatom_axis, normalized, groups["Diatoms"][:2], PHYTO_COLOR)
    plot_zoom(ciliate_axis, normalized, groups["Ciliates"][:2], ZOOM_COLOR)

    selected_exemplars = {}
    # Hand-picked images take precedence over the automatic exemplar lookup.
    curated_by_class = {}
    for filename, class_name in CURATED_IMAGE_TARGETS.items():
        path = curated_image_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing curated image: {path}")
        curated_by_class.setdefault(class_name, path)

    class_id_by_name = {record["className"]: index for index, record in enumerate(classes)}
    position_of = {class_id: position for position, class_id in enumerate(order)}
    for name, wanted in HAND_PICKED_CLASSES.items():
        low, high = groups[name][:2]
        exemplars = []
        for class_name in wanted:
            if class_name not in class_id_by_name:
                raise KeyError(f"{name}: unknown class {class_name}")
            class_id = class_id_by_name[class_name]
            position = position_of[class_id]
            if not low <= position <= high:
                raise ValueError(
                    f"{name}: {classes[class_id]['name']} at position {position} "
                    f"falls outside the panel range {low}-{high}"
                )
            curated = curated_by_class.get(class_name)
            image_path = curated or exemplar_path(exemplar_dir, class_id)
            if image_path is None:
                raise FileNotFoundError(f"No local exemplar for class {class_id}")
            exemplars.append(
                {
                    "class_id": class_id,
                    "position": position,
                    "image_path": image_path,
                    "curated": curated is not None,
                }
            )
        selected_exemplars[name] = sorted(
            exemplars, key=lambda exemplar: exemplar["position"]
        )

    exemplar_boxes = {
        "Copepods": [
            [0.802, 0.830, 0.098, 0.065], [0.902, 0.770, 0.098, 0.065],
            [0.802, 0.710, 0.098, 0.065], [0.902, 0.650, 0.098, 0.065],
            [0.802, 0.590, 0.098, 0.065], [0.902, 0.530, 0.098, 0.065],
        ],
        "Diatoms": [
            [0.410, 0.3600, 0.095, 0.070], [0.514, 0.3125, 0.106, 0.078],
            [0.399, 0.2650, 0.106, 0.078], [0.514, 0.2175, 0.095, 0.070],
            [0.410, 0.1700, 0.095, 0.070], [0.514, 0.1225, 0.095, 0.070],
            [0.410, 0.0750, 0.095, 0.070],
        ],
        "Ciliates": [
            [0.802, 0.355, 0.098, 0.065], [0.902, 0.295, 0.098, 0.065],
            [0.802, 0.235, 0.098, 0.065], [0.902, 0.175, 0.098, 0.065],
            [0.802, 0.115, 0.098, 0.065], [0.902, 0.055, 0.098, 0.065],
        ],
    }
    # Coscinodiscus morphotype pair called out in the discussion. Matched on the
    # full lineage string because display names repeat across the class list.
    highlight_class_names = {
        "round-sp-Coscinodiscus-Coscinodiscaceae-Coscinodiscales-"
        "Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
        "square-sp-Coscinodiscus-Coscinodiscaceae-Coscinodiscales-"
        "Bacillariophyceae-Heterokontophyta-Chromista-Eukarya",
    }
    highlight_ids = {
        record["id"]
        for record in classes
        if record.get("className") in highlight_class_names
    }
    if len(highlight_ids) != len(highlight_class_names):
        raise ValueError("Could not resolve every highlighted class")

    for name, axis, color in (
        ("Copepods", copepod_axis, ZOOM_COLOR),
        ("Diatoms", diatom_axis, PHYTO_COLOR),
        ("Ciliates", ciliate_axis, ZOOM_COLOR),
    ):
        add_reference_exemplars(
            fig,
            axis,
            selected_exemplars[name],
            exemplar_boxes[name],
            color,
            highlight_ids,
        )

    colorbar_axis = fig.add_axes([0.075, 0.06, 0.022, 0.48])
    colorbar = fig.colorbar(image, cax=colorbar_axis)
    # PowerNorm(gamma=0.1) compresses 0.2-1.0 into the top sliver, so default
    # ticks collide; these are spaced evenly in display space instead.
    colorbar.set_ticks([0, 0.01, 0.05, 0.2, 0.5, 1.0])
    colorbar.set_ticklabels(["0", "0.01", "0.05", "0.2", "0.5", "1.0"])
    colorbar.set_label("Accuracy", fontsize=15, labelpad=10, color="white")
    colorbar.ax.tick_params(labelsize=11, colors="white")
    colorbar.outline.set_edgecolor("white")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=600, facecolor="black")
    svg_path = output_path.with_suffix(".svg")
    fig.savefig(svg_path, facecolor="black")
    print(f"Saved: {output_path}")
    print(f"Saved: {svg_path}")
    for name in ("Copepods", "Diatoms", "Ciliates"):
        start, end, positions = groups[name]
        print(f"{name}: {len(positions)} classes, sorted indices {start}-{end}")
    if show:
        plt.show()
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a taxonomically annotated Linnaeus475 confusion-matrix figure."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--exemplars", type=Path, default=DEFAULT_EXEMPLARS)
    parser.add_argument("--projection-manifest", type=Path, default=DEFAULT_PROJECTION_MANIFEST)
    parser.add_argument("--projection-exemplars", type=Path, default=DEFAULT_PROJECTION_EXEMPLARS)
    parser.add_argument("--curated-images", type=Path, default=DEFAULT_CURATED_IMAGES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    build_figure(
        arguments.input,
        arguments.exemplars,
        arguments.projection_manifest,
        arguments.projection_exemplars,
        arguments.curated_images,
        arguments.output,
        arguments.show,
    )