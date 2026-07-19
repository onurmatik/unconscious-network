from __future__ import annotations

from io import BytesIO
from math import cos, pi, sin
from typing import TYPE_CHECKING, Iterable

from PIL import Image, ImageColor, ImageDraw, ImageFont
from django.urls import reverse

if TYPE_CHECKING:
    from django.http import HttpRequest

    from .models import ConceptMap, ConceptMapVersion


SOCIAL_IMAGE_WIDTH = 1200
SOCIAL_IMAGE_HEIGHT = 630

_PALETTE = (
    "#818CF8",
    "#2DD4BF",
    "#FB7185",
    "#FCD34D",
    "#A78BFA",
    "#38BDF8",
    "#F97316",
    "#84CC16",
)
_INK = "#1C1917"
_PAPER = "#FBFBF9"
_STONE = "#57534E"
_BORDER = "#E7E5E4"


def social_preview_for_version(
    request: HttpRequest,
    concept_map: ConceptMap,
    version: ConceptMapVersion,
    *,
    canonical_path: str,
) -> dict[str, str | int]:
    title = version.title.strip() or "Untitled map"
    handle = concept_map.owner.profile.public_name
    labels = _published_node_labels(version)
    description = _social_description(title, handle, labels)
    image_path = reverse(
        "maps:social_image",
        args=[concept_map.public_id, version.version_number],
    )
    return {
        "title": f"{title} - Unconscious Network",
        "description": description,
        "url": request.build_absolute_uri(canonical_path),
        "image_url": request.build_absolute_uri(image_path),
        "image_alt": f'Semantic map visualization for “{title}”.',
        "image_width": SOCIAL_IMAGE_WIDTH,
        "image_height": SOCIAL_IMAGE_HEIGHT,
    }


def render_social_image(version: ConceptMapVersion, graph_payload: dict) -> bytes:
    scale = 2
    width = SOCIAL_IMAGE_WIDTH * scale
    height = SOCIAL_IMAGE_HEIGHT * scale
    image = Image.new("RGB", (width, height), _PAPER)
    draw = ImageDraw.Draw(image, "RGBA")

    def box(values: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return tuple(value * scale for value in values)

    _draw_background_grid(draw, width, height, scale)
    _draw_brand_header(draw, version, scale)

    panel = box((48, 140, 1152, 552))
    draw.rounded_rectangle(
        panel,
        radius=18 * scale,
        fill="#FFFFFF",
        outline=_BORDER,
        width=1 * scale,
    )
    _draw_panel_grid(draw, panel, scale)
    _draw_semantic_graph(draw, graph_payload, panel, scale)
    _draw_footer(draw, version, graph_payload, scale)

    image = image.resize(
        (SOCIAL_IMAGE_WIDTH, SOCIAL_IMAGE_HEIGHT),
        Image.Resampling.LANCZOS,
    )
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def _published_node_labels(version: ConceptMapVersion) -> list[str]:
    nodes = version.graph_json.get("nodes", []) if isinstance(version.graph_json, dict) else []
    return [
        str(node.get("label") or "").strip()
        for node in nodes
        if isinstance(node, dict) and str(node.get("label") or "").strip()
    ]


def _social_description(title: str, handle: str, labels: list[str]) -> str:
    for sample_count in range(min(4, len(labels)), -1, -1):
        description = _description_sentence(title, handle, labels, sample_count)
        if len(description) <= 160:
            return description

    title_budget = max(
        24,
        160 - len(_description_sentence("", handle, labels, sample_count=0)),
    )
    return _description_sentence(
        _truncate(title, title_budget),
        handle,
        labels,
        sample_count=0,
    )


def _description_sentence(
    title: str,
    handle: str,
    labels: list[str],
    sample_count: int,
) -> str:
    if labels:
        subject = f" connecting {len(labels)} concepts"
        if sample_count:
            samples = ", ".join(labels[:sample_count])
            subject = f"{subject}, including {samples}"
    else:
        subject = ""
    return (
        f'Explore “{title}”, a semantic map{subject}, published by @{handle} '
        "on Unconscious Network."
    )


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return f"{value[: limit - 1].rstrip()}…"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _draw_background_grid(draw: ImageDraw.ImageDraw, width: int, height: int, scale: int) -> None:
    step = 40 * scale
    grid_color = "#F1F0ED"
    for x in range(0, width + 1, step):
        draw.line((x, 0, x, height), fill=grid_color, width=scale)
    for y in range(0, height + 1, step):
        draw.line((0, y, width, y), fill=grid_color, width=scale)


def _draw_brand_header(draw: ImageDraw.ImageDraw, version: ConceptMapVersion, scale: int) -> None:
    icon_x = 48 * scale
    icon_y = 30 * scale
    icon_color = ImageColor.getrgb(_STONE)
    points = (
        (icon_x, icon_y + 7 * scale),
        (icon_x + 15 * scale, icon_y),
        (icon_x + 28 * scale, icon_y + 12 * scale),
    )
    draw.line((*points[0], *points[1]), fill=icon_color, width=2 * scale)
    draw.line((*points[1], *points[2]), fill=icon_color, width=2 * scale)
    draw.line((*points[0], *points[2]), fill=icon_color, width=2 * scale)
    for x, y in points:
        draw.ellipse(
            (x - 4 * scale, y - 4 * scale, x + 4 * scale, y + 4 * scale),
            fill="#FFFFFF",
            outline=icon_color,
            width=2 * scale,
        )

    brand_font = _font(18 * scale)
    draw.text(
        (88 * scale, 20 * scale),
        "UNCONSCIOUS NETWORK",
        font=brand_font,
        fill=_STONE,
    )
    version_label = f"SEMANTIC MAP  ·  V{version.version_number}"
    version_font = _font(15 * scale)
    version_width = draw.textlength(version_label, font=version_font)
    draw.text(
        (1152 * scale - version_width, 22 * scale),
        version_label,
        font=version_font,
        fill="#78716C",
    )

    title_font = _font(38 * scale)
    title_lines = _fit_text_lines(
        draw,
        version.title.strip() or "Untitled map",
        title_font,
        1104 * scale,
        max_lines=2,
    )
    for index, line in enumerate(title_lines):
        draw.text(
            (48 * scale, (55 + index * 36) * scale),
            line,
            font=title_font,
            fill=_INK,
        )


def _draw_panel_grid(
    draw: ImageDraw.ImageDraw,
    panel: tuple[int, int, int, int],
    scale: int,
) -> None:
    left, top, right, bottom = panel
    step = 40 * scale
    color = "#F5F5F2"
    for x in range(left + step, right, step):
        draw.line((x, top + scale, x, bottom - scale), fill=color, width=scale)
    for y in range(top + step, bottom, step):
        draw.line((left + scale, y, right - scale, y), fill=color, width=scale)


def _draw_semantic_graph(
    draw: ImageDraw.ImageDraw,
    graph: dict,
    panel: tuple[int, int, int, int],
    scale: int,
) -> None:
    nodes = graph.get("nodes", []) if isinstance(graph, dict) else []
    meta = graph.get("meta", {}) if isinstance(graph, dict) else {}
    if not nodes:
        return

    left, top, right, bottom = panel
    radius = float(meta.get("coordinate_max_radius") or 0.52)
    padding_x = 82 * scale
    padding_y = 50 * scale
    graph_scale = min(
        (right - left - 2 * padding_x) / (radius * 2),
        (bottom - top - 2 * padding_y) / (radius * 2),
    )
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    positioned = []
    for node in nodes:
        positioned.append(
            {
                **node,
                "px": center_x + float(node["x"]) * graph_scale,
                "py": center_y + float(node["y"]) * graph_scale,
            }
        )

    _draw_cluster_regions(draw, positioned, scale)
    node_radius = 9 * scale
    for node in positioned:
        x = float(node["px"])
        y = float(node["py"])
        color = _node_color(node)
        draw.ellipse(
            (x - node_radius, y - node_radius, x + node_radius, y + node_radius),
            fill=color,
            outline="#FFFFFF",
            width=2 * scale,
        )

    _draw_node_labels(draw, positioned, panel, scale)


def _draw_cluster_regions(draw: ImageDraw.ImageDraw, nodes: list[dict], scale: int) -> None:
    by_cluster: dict[int, list[dict]] = {}
    for node in nodes:
        by_cluster.setdefault(int(node.get("cluster") or 0), []).append(node)

    region_padding = 38 * scale
    for cluster, members in sorted(by_cluster.items()):
        expanded = []
        for node in members:
            for index in range(12):
                angle = (2 * pi * index) / 12
                expanded.append(
                    (
                        float(node["px"]) + cos(angle) * region_padding,
                        float(node["py"]) + sin(angle) * region_padding,
                    )
                )
        hull = _convex_hull(expanded)
        if len(hull) < 3:
            continue
        color = _cluster_color(cluster)
        fill = (*ImageColor.getrgb(color), 15)
        outline = (*ImageColor.getrgb(color), 68)
        draw.polygon(hull, fill=fill)
        draw.line((*hull, hull[0]), fill=outline, width=2 * scale, joint="curve")


def _draw_node_labels(
    draw: ImageDraw.ImageDraw,
    nodes: list[dict],
    panel: tuple[int, int, int, int],
    scale: int,
) -> None:
    font_size = 16 if len(nodes) <= 24 else 14
    font = _font(font_size * scale)
    occupied: list[tuple[float, float, float, float]] = []
    left, top, right, bottom = panel
    margin = 10 * scale

    ordered_nodes = sorted(
        nodes,
        key=lambda item: (-int(item.get("degree") or 0), str(item.get("label") or "").casefold()),
    )
    for node in ordered_nodes[:40]:
        label = _truncate(str(node.get("label") or ""), 28)
        if not label:
            continue
        text_box = draw.textbbox((0, 0), label, font=font, stroke_width=2 * scale)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        x = float(node["px"])
        y = float(node["py"])
        gap = 13 * scale
        candidates = (
            (x - text_width / 2, y + gap),
            (x - text_width / 2, y - gap - text_height),
            (x + gap, y - text_height / 2),
            (x - gap - text_width, y - text_height / 2),
        )
        placement = None
        for text_x, text_y in candidates:
            candidate = (
                text_x - 3 * scale,
                text_y - 2 * scale,
                text_x + text_width + 3 * scale,
                text_y + text_height + 2 * scale,
            )
            if (
                candidate[0] >= left + margin
                and candidate[1] >= top + margin
                and candidate[2] <= right - margin
                and candidate[3] <= bottom - margin
                and not any(_boxes_overlap(candidate, existing) for existing in occupied)
            ):
                placement = (text_x, text_y, candidate)
                break
        if placement is None:
            continue
        text_x, text_y, candidate = placement
        occupied.append(candidate)
        draw.text(
            (text_x, text_y),
            label,
            font=font,
            fill=_INK,
            stroke_width=3 * scale,
            stroke_fill="#FFFFFF",
        )


def _draw_footer(
    draw: ImageDraw.ImageDraw,
    version: ConceptMapVersion,
    graph: dict,
    scale: int,
) -> None:
    nodes = graph.get("nodes", []) if isinstance(graph, dict) else []
    handle = version.concept_map.owner.profile.public_name
    meta_font = _font(16 * scale)
    draw.text(
        (48 * scale, 579 * scale),
        f"@{handle}  ·  {len(nodes)} concepts",
        font=meta_font,
        fill=_STONE,
    )
    site = "unconscious.network"
    site_width = draw.textlength(site, font=meta_font)
    draw.text(
        (1152 * scale - site_width, 579 * scale),
        site,
        font=meta_font,
        fill=_STONE,
    )


def _node_color(node: dict) -> str:
    score = node.get("anchor_score")
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        return _blend("#A8A29E", "#FB7185", max(0.0, min(1.0, float(score))))
    set_color = str(node.get("set_color") or "")
    if _is_hex_color(set_color):
        return set_color
    return _cluster_color(int(node.get("cluster") or 0))


def _cluster_color(cluster: int) -> str:
    return _PALETTE[abs(cluster) % len(_PALETTE)]


def _is_hex_color(value: str) -> bool:
    if len(value) != 7 or value[0] != "#":
        return False
    try:
        int(value[1:], 16)
    except ValueError:
        return False
    return True


def _blend(start: str, end: str, amount: float) -> str:
    start_rgb = ImageColor.getrgb(start)
    end_rgb = ImageColor.getrgb(end)
    values = tuple(
        round(start_value + (end_value - start_value) * amount)
        for start_value, end_value in zip(start_rgb, end_rgb, strict=True)
    )
    return "#{:02X}{:02X}{:02X}".format(*values)


def _fit_text_lines(
    draw: ImageDraw.ImageDraw,
    value: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: float,
    *,
    max_lines: int,
) -> list[str]:
    words = value.split()
    if not words:
        return ["Untitled map"]
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if not current or draw.textlength(candidate, font=font) <= max_width:
            current = candidate
            continue
        lines.append(current)
        current = _ellipsize_to_width(draw, word, font, max_width)
        if len(lines) == max_lines:
            break
    if len(lines) < max_lines and current:
        lines.append(current)
    consumed = " ".join(lines)
    if consumed != value and lines:
        lines[-1] = _ellipsize_to_width(
            draw,
            lines[-1],
            font,
            max_width,
            force_ellipsis=True,
        )
    return lines[:max_lines]


def _ellipsize_to_width(
    draw: ImageDraw.ImageDraw,
    value: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: float,
    *,
    force_ellipsis: bool = False,
) -> str:
    if not force_ellipsis and draw.textlength(value, font=font) <= max_width:
        return value
    candidate = value.rstrip("…")
    while candidate and draw.textlength(f"{candidate}…", font=font) > max_width:
        candidate = candidate[:-1].rstrip()
    return f"{candidate}…" if candidate else "…"


def _convex_hull(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    unique = sorted(set(points))
    if len(unique) <= 1:
        return unique

    def cross(
        origin: tuple[float, float],
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> float:
        return (
            (first[0] - origin[0]) * (second[1] - origin[1])
            - (first[1] - origin[1]) * (second[0] - origin[0])
        )

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _boxes_overlap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    return not (
        first[2] <= second[0]
        or first[0] >= second[2]
        or first[3] <= second[1]
        or first[1] >= second[3]
    )
