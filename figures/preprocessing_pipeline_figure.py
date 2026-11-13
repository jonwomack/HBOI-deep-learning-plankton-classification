#!/usr/bin/env python3
"""Draw the Linnaeus475 image preparation and D4 augmentation pipeline."""

import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = (
    ROOT_DIR
    / "publication-inputs/images/preprocessing/flowcamnet-calanoida-165087442.png"
)
DEFAULT_OUTPUT = ROOT_DIR / "publication-figures/linnaeus475_preprocessing_pipeline.png"
CALIBRI_REGULAR = Path(
    "/Applications/Microsoft Word.app/Contents/Resources/DFonts/Calibri.ttf"
)
CALIBRI_BOLD = Path(
    "/Applications/Microsoft Word.app/Contents/Resources/DFonts/Calibrib.ttf"
)

INK = "#202421"
MUTED = "#68716D"
LINE = "#D8DCD8"
PAPER = "#FAFBF9"
BLUE = "#0072B2"
GREEN = "#009E73"
RED = "#D55E00"
TEXT_SCALE = 1.34
TITLE_SIZE = 14
SUBTITLE_SIZE = 11.5
DIM_SIZE = 11.5
TILE_LABEL_SIZE = 11
MAPPING_SIZE = 12

# Layout coordinates were authored for a canvas with large blank margins; these
# remap that content band to fill the figure instead.
CONTENT_Y_MIN = 0.138
CONTENT_Y_MAX = 0.927
CONTENT_PAD = 0.012
# Blank band between the two panel rows, kept only wide enough for header (e).
GAP_LO = 0.49
GAP_HI = 0.635
GAP_KEEP = 0.5
_GAP_REMOVED = (GAP_HI - GAP_LO) * (1 - GAP_KEEP)


def _compress(value):
    if value <= GAP_LO:
        return value
    if value >= GAP_HI:
        return value - _GAP_REMOVED
    return GAP_LO + (value - GAP_LO) * GAP_KEEP


_Y_SCALE = (1 - 2 * CONTENT_PAD) / (_compress(CONTENT_Y_MAX) - CONTENT_Y_MIN)
FIGURE_WIDTH = 18
FIGURE_HEIGHT = 9 / _Y_SCALE


def _y(value):
    return CONTENT_PAD + (_compress(value) - CONTENT_Y_MIN) * _Y_SCALE


def _h(value):
    return value * _Y_SCALE


for font_path in (CALIBRI_REGULAR, CALIBRI_BOLD):
    if not font_path.exists():
        raise FileNotFoundError(f"Required Calibri font not found: {font_path}")
    font_manager.fontManager.addfont(font_path)
plt.rcParams["font.family"] = "Calibri"


def prepare_images(image_path, seed):
    with Image.open(image_path) as source:
        original = source.convert("RGB")
    side = max(original.size)
    padded = Image.new("RGB", (side, side), "white")
    paste_x = (side - original.width) // 2
    paste_y = (side - original.height) // 2
    padded.paste(original, (paste_x, paste_y))
    resized = padded.resize((439, 439))
    crop_rng = random.Random(seed)
    crop_origin = (crop_rng.randint(0, 439 - 384), crop_rng.randint(0, 439 - 384))
    crop = resized.crop((*crop_origin, crop_origin[0] + 384, crop_origin[1] + 384))
    if crop.size != (384, 384):
        raise RuntimeError(f"Unexpected crop size: {crop.size}")
    return original, padded, resized, crop, (paste_x, paste_y), crop_origin


def add_box(axis, x, y, width, height, edge=LINE, face=PAPER, linewidth=1.2):
    box = FancyBboxPatch(
        (x, _y(y)),
        width,
        _h(height),
        boxstyle="round,pad=0.007,rounding_size=0.012",
        transform=axis.transAxes,
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        clip_on=False,
    )
    axis.add_patch(box)
    return box


def add_arrow(axis, start, end, color=INK):
    axis.add_patch(
        FancyArrowPatch(
            (start[0], _y(start[1])),
            (end[0], _y(end[1])),
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.5,
            color=color,
            transform=axis.transAxes,
            clip_on=False,
        )
    )


def add_text(axis, x, y, text, size=10, color=INK, weight="normal", ha="left", va="center"):
    axis.text(
        x,
        _y(y),
        text,
        transform=axis.transAxes,
        fontsize=size * TEXT_SCALE,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
    )


def image_axis(figure, bounds, image):
    left, bottom, width, height = bounds
    axis = figure.add_axes([left, _y(bottom), width, _h(height)])
    axis.imshow(image)
    axis.set_facecolor("white")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color(LINE)
        spine.set_linewidth(0.8)
    return axis


def stage_header(canvas, center_x, y, letter, title, color=INK):
    add_text(
        canvas,
        center_x,
        y,
        f"({letter}) {title}",
        TITLE_SIZE,
        color,
        "bold",
        "center",
    )


def d4_images(image):
    return [
        ("Identity", image, None),
        ("90°", image.transpose(Image.Transpose.ROTATE_90), None),
        ("180°", image.transpose(Image.Transpose.ROTATE_180), None),
        ("270°", image.transpose(Image.Transpose.ROTATE_270), None),
        ("Vertical flip", image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), "vertical"),
        ("Horizontal flip", image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), "horizontal"),
        ("Transpose", image.transpose(Image.Transpose.TRANSPOSE), "descending"),
        ("Transverse", image.transpose(Image.Transpose.TRANSVERSE), "ascending"),
    ]


def add_reflection_axis(axis, direction):
    endpoints = {
        "vertical": ((0.5, 0.08), (0.5, 0.92)),
        "horizontal": ((0.08, 0.5), (0.92, 0.5)),
        "descending": ((0.08, 0.92), (0.92, 0.08)),
        "ascending": ((0.08, 0.08), (0.92, 0.92)),
    }
    if direction is None:
        return
    start, end = endpoints[direction]
    axis.plot(
        (start[0], end[0]),
        (start[1], end[1]),
        color=GREEN,
        linewidth=1.4,
        linestyle=(0, (4, 3)),
        transform=axis.transAxes,
    )


def add_pixel_mapping(canvas):
    add_box(canvas, 0.72, 0.145, 0.245, 0.345, edge=BLUE, face=PAPER, linewidth=1.5)
    stage_header(canvas, 0.8425, 0.458, "f", "Convert to tensor")
    mappings = [
        (0.365, "#000000", "0", "0.0"),
        (0.295, "#808080", "128", "0.502"),
        (0.225, "#FFFFFF", "255", "1.0"),
    ]
    for y, swatch_color, integer_value, float_value in mappings:
        canvas.add_patch(
            Rectangle(
                (0.755, _y(y - 0.018)),
                0.018,
                _h(0.036),
                transform=canvas.transAxes,
                facecolor=swatch_color,
                edgecolor=LINE,
                linewidth=0.8,
            )
        )
        add_text(canvas, 0.79, y, integer_value, MAPPING_SIZE, MUTED, "bold")
        add_text(canvas, 0.855, y, "→", MAPPING_SIZE + 1, BLUE, "bold", "center")
        add_text(canvas, 0.92, y, float_value, MAPPING_SIZE, INK, "bold", "center")


def build_figure(image_path, output_path, seed=42, show=False):
    original, padded, resized, crop, paste_origin, crop_origin = prepare_images(image_path, seed)
    figure = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), facecolor="white")
    canvas = figure.add_axes([0, 0, 1, 1])
    canvas.set_axis_off()

    panel_y = 0.635
    panel_height = 0.285
    panels = [
        (0.035, 0.17),
        (0.235, 0.19),
        (0.455, 0.22),
        (0.705, 0.26),
    ]
    for x, width in panels:
        add_box(canvas, x, panel_y, width, panel_height)

    stage_header(canvas, 0.12, 0.887, "a", "Original image")
    image_axis(figure, [0.054, 0.70, 0.132, 0.15], original)
    add_text(
        canvas,
        0.12,
        0.665,
        f"{original.width} × {original.height} px",
        DIM_SIZE,
        MUTED,
        "bold",
        "center",
    )

    stage_header(canvas, 0.33, 0.887, "b", "Pad to square")
    padding_axis = image_axis(figure, [0.274, 0.685, 0.112, 0.165], padded)
    paste_x, paste_y = paste_origin
    if paste_y:
        padding_axis.add_patch(
            Rectangle(
                (-0.5, -0.5),
                padded.width,
                paste_y,
                facecolor=BLUE,
                edgecolor=BLUE,
                alpha=0.24,
                hatch="////",
                linewidth=0.8,
            )
        )
        padding_axis.add_patch(
            Rectangle(
                (-0.5, paste_y + original.height - 0.5),
                padded.width,
                padded.height - paste_y - original.height,
                facecolor=BLUE,
                edgecolor=BLUE,
                alpha=0.24,
                hatch="////",
                linewidth=0.8,
            )
        )
    if paste_x:
        padding_axis.add_patch(
            Rectangle((-0.5, -0.5), paste_x, padded.height, facecolor=BLUE, alpha=0.24)
        )
        padding_axis.add_patch(
            Rectangle(
                (paste_x + original.width - 0.5, -0.5),
                padded.width - paste_x - original.width,
                padded.height,
                facecolor=BLUE,
                alpha=0.24,
            )
        )
    add_text(
        canvas,
        0.33,
        0.665,
        f"white, centered · {padded.width} × {padded.height} px",
        DIM_SIZE,
        BLUE,
        "bold",
        "center",
    )

    stage_header(canvas, 0.565, 0.887, "c", "Resize")
    image_axis(figure, [0.475, 0.695, 0.08, 0.16], padded)
    add_arrow(canvas, (0.56, 0.78), (0.575, 0.78), BLUE)
    image_axis(figure, [0.585, 0.735, 0.045, 0.09], resized)
    add_text(
        canvas,
        0.515,
        0.68,
        f"{padded.width} × {padded.height} px",
        DIM_SIZE,
        MUTED,
        "bold",
        "center",
    )
    add_text(canvas, 0.6075, 0.68, "439 × 439 px", DIM_SIZE, BLUE, "bold", "center")

    stage_header(canvas, 0.835, 0.887, "d", "Random crop")
    crop_left, crop_top = crop_origin
    crop_source_axis = image_axis(figure, [0.735, 0.695, 0.105, 0.155], resized)
    crop_source_axis.add_patch(
        Rectangle(
            (crop_left, crop_top),
            384,
            384,
            fill=False,
            edgecolor=RED,
            linewidth=3,
        )
    )
    add_arrow(canvas, (0.843, 0.772), (0.87, 0.772), RED)
    image_axis(figure, [0.877, 0.695, 0.105, 0.155], crop)
    add_text(canvas, 0.788, 0.665, "select 384 × 384 px", DIM_SIZE, RED, "bold", "center")
    add_text(canvas, 0.929, 0.665, "384 × 384 px", DIM_SIZE, MUTED, "bold", "center")

    for first, second in zip(panels, panels[1:]):
        first_x, first_width = first
        second_x, _ = second
        add_arrow(canvas, (first_x + first_width + 0.006, 0.775), (second_x - 0.006, 0.775), BLUE)

    stage_header(
        canvas,
        0.3525,
        0.565,
        "e",
        "Training-only D4 augmentation",
        GREEN,
    )
    add_box(canvas, 0.035, 0.145, 0.145, 0.345, edge=GREEN, face="#F4FAF7", linewidth=1.5)
    add_text(canvas, 0.1075, 0.458, "PREPARED IMAGE", SUBTITLE_SIZE, GREEN, "bold", "center")
    image_axis(figure, [0.056, 0.205, 0.103, 0.22], crop)
    add_text(canvas, 0.1075, 0.175, "384 × 384 px", DIM_SIZE, MUTED, "bold", "center")
    add_arrow(canvas, (0.19, 0.318), (0.218, 0.318), GREEN)

    d4_panel_x = 0.225
    d4_panel_width = 0.445
    add_box(canvas, d4_panel_x, 0.145, d4_panel_width, 0.345, edge=GREEN, face="#F4FAF7", linewidth=1.5)
    tile_width = 0.092
    tile_height = 0.09
    tile_gap = 0.012
    tile_start = d4_panel_x + 0.019
    row_positions = [(0.35, 0.325), (0.205, 0.18)]
    for index, (name, transformed, reflection_axis) in enumerate(d4_images(crop)):
        row, column = divmod(index, 4)
        image_y, label_y = row_positions[row]
        x = tile_start + column * (tile_width + tile_gap)
        tile_axis = image_axis(figure, [x, image_y, tile_width, tile_height], transformed)
        add_reflection_axis(tile_axis, reflection_axis)
        add_text(canvas, x + tile_width / 2, label_y, name, TILE_LABEL_SIZE, MUTED, "bold", "center")
    add_text(
        canvas,
        0.4475,
        0.463,
        "8 POSSIBLE D4 OUTCOMES · 384 × 384 px",
        SUBTITLE_SIZE,
        GREEN,
        "bold",
        "center",
    )

    add_arrow(canvas, (0.68, 0.318), (0.712, 0.318), INK)
    add_pixel_mapping(canvas)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, facecolor="white")
    figure.savefig(output_path.with_suffix(".svg"), facecolor="white")
    print(f"Saved: {output_path}")
    print(f"Saved: {output_path.with_suffix('.svg')}")
    print(f"Crop: left={crop_left}, top={crop_top}, size={crop.width} × {crop.height}")
    if show:
        plt.show()
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    build_figure(arguments.image, arguments.output, arguments.seed, arguments.show)