from __future__ import annotations

import argparse
import math
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


KML_DOT_ICON = "https://maps.google.com/mapfiles/kml/shapes/shaded_dot.png"


@dataclass(frozen=True)
class ColorStop:
    position: float
    rgb: tuple[int, int, int]


COLOR_STOPS = (
    ColorStop(0.00, (143, 0, 0)),
    ColorStop(0.25, (255, 80, 0)),
    ColorStop(0.50, (255, 255, 0)),
    ColorStop(0.625, (127, 255, 127)),
    ColorStop(0.75, (0, 255, 255)),
    ColorStop(1.00, (0, 0, 127)),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera um KMZ a partir de um CSV longo com colunas ID, X, Y, Date e Value."
    )
    parser.add_argument("input_csv", type=Path, help="Caminho do CSV de entrada.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Caminho do KMZ de saída. Se omitido, usa o nome do CSV.",
    )
    parser.add_argument(
        "--color-min",
        type=float,
        default=-20.0,
        help="Valor mínimo da escala de cor em mm. Padrão: -20.",
    )
    parser.add_argument(
        "--color-max",
        type=float,
        default=20.0,
        help="Valor máximo da escala de cor em mm. Padrão: 20.",
    )
    parser.add_argument(
        "--icon-scale",
        type=float,
        default=0.6,
        help="Escala do ponto no KML. Padrão: 0.6.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=65,
        help="Quantidade de estilos/classes de cor. Padrão: 65.",
    )
    return parser.parse_args()


def interpolate_rgb(start: tuple[int, int, int], end: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(round(a + (b - a) * t) for a, b in zip(start, end))


def ratio_to_rgb(ratio: float) -> tuple[int, int, int]:
    ratio = min(max(ratio, 0.0), 1.0)
    for left, right in zip(COLOR_STOPS, COLOR_STOPS[1:]):
        if ratio <= right.position:
            local_t = (ratio - left.position) / (right.position - left.position)
            return interpolate_rgb(left.rgb, right.rgb, local_t)
    return COLOR_STOPS[-1].rgb


def value_to_ratio(value: float, color_min: float, color_max: float) -> float:
    if color_max <= color_min:
        raise ValueError("color_max deve ser maior que color_min.")
    clipped = min(max(value, color_min), color_max)
    return (clipped - color_min) / (color_max - color_min)


def rgb_to_kml(rgb: tuple[int, int, int], alpha: int = 255) -> str:
    r, g, b = rgb
    return f"{alpha:02x}{b:02x}{g:02x}{r:02x}"


def format_mm(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def make_legend_png(color_min: float, color_max: float, width: int = 360, height: int = 96) -> bytes:
    image = Image.new("RGBA", (width, height), (255, 255, 255, 235))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    margin_x = 18
    bar_top = 26
    bar_bottom = 54
    bar_left = margin_x
    bar_right = width - margin_x

    for x in range(bar_left, bar_right):
        ratio = (x - bar_left) / max(bar_right - bar_left - 1, 1)
        color = ratio_to_rgb(ratio)
        draw.line([(x, bar_top), (x, bar_bottom)], fill=color, width=1)

    draw.rectangle((bar_left, bar_top, bar_right, bar_bottom), outline=(60, 60, 60, 255), width=1)
    title = f"Deslocamento acumulado [mm]"
    draw.text((margin_x, 8), title, fill=(20, 20, 20, 255), font=font)

    ticks = (
        (0.0, color_min),
        (0.5, 0.0),
        (1.0, color_max),
    )
    for tick_ratio, tick_value in ticks:
        x = round(bar_left + tick_ratio * (bar_right - bar_left))
        draw.line([(x, bar_bottom), (x, bar_bottom + 6)], fill=(60, 60, 60, 255), width=1)
        label = format_mm(tick_value)
        label_width = draw.textlength(label, font=font)
        draw.text((x - label_width / 2, bar_bottom + 10), label, fill=(20, 20, 20, 255), font=font)

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def build_svg_chart(
    series: pd.DataFrame,
    global_min_value: float,
    global_max_value: float,
    width: int = 360,
    height: int = 160,
) -> str:
    values = series["Value"].astype(float).tolist()
    dates = series["DateLabel"].tolist()
    if not values:
        return "<div>Sem dados.</div>"

    min_value = global_min_value
    max_value = global_max_value
    if math.isclose(min_value, max_value):
        min_value -= 1.0
        max_value += 1.0

    padding_left = 42
    padding_right = 16
    padding_top = 10
    padding_bottom = 28
    plot_width = width - padding_left - padding_right
    plot_height = height - padding_top - padding_bottom

    def x_pos(index: int) -> float:
        if len(values) == 1:
            return padding_left + plot_width / 2
        return padding_left + (index / (len(values) - 1)) * plot_width

    def y_pos(value: float) -> float:
        return padding_top + (1 - (value - min_value) / (max_value - min_value)) * plot_height

    line_points = " ".join(f"{x_pos(i):.1f},{y_pos(v):.1f}" for i, v in enumerate(values))
    zero_visible = min_value <= 0 <= max_value
    zero_y = y_pos(0.0) if zero_visible else None

    circle_nodes = []
    for index, (date_label, value) in enumerate(zip(dates, values)):
        cx = x_pos(index)
        cy = y_pos(value)
        title = f"{date_label}: {format_mm(value)} mm"
        circle_nodes.append(
            f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='2.8' fill='#0f4c81'>"
            f"<title>{escape(title)}</title></circle>"
        )

    start_label = escape(dates[0])
    end_label = escape(dates[-1])
    min_label = escape(format_mm(min_value))
    max_label = escape(format_mm(max_value))

    zero_line = ""
    if zero_y is not None:
        zero_line = (
            f"<line x1='{padding_left}' y1='{zero_y:.1f}' x2='{width - padding_right}' y2='{zero_y:.1f}' "
            "stroke='#9aa5b1' stroke-dasharray='4 4' stroke-width='1'/>"
            f"<text x='6' y='{zero_y + 4:.1f}' font-size='10' fill='#51606f'>0</text>"
        )

    return f"""
<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>
  <rect x='0' y='0' width='{width}' height='{height}' fill='#ffffff' stroke='#d8dee4'/>
  <line x1='{padding_left}' y1='{padding_top}' x2='{padding_left}' y2='{height - padding_bottom}' stroke='#3b4552' stroke-width='1'/>
  <line x1='{padding_left}' y1='{height - padding_bottom}' x2='{width - padding_right}' y2='{height - padding_bottom}' stroke='#3b4552' stroke-width='1'/>
  {zero_line}
  <polyline fill='none' stroke='#0f4c81' stroke-width='2' points='{line_points}'/>
  {''.join(circle_nodes)}
  <text x='6' y='{padding_top + 10}' font-size='10' fill='#51606f'>{max_label}</text>
  <text x='6' y='{height - padding_bottom}' font-size='10' fill='#51606f'>{min_label}</text>
  <text x='{padding_left}' y='{height - 8}' font-size='10' fill='#51606f'>{start_label}</text>
  <text x='{width - padding_right}' y='{height - 8}' font-size='10' text-anchor='end' fill='#51606f'>{end_label}</text>
</svg>
""".strip()


def build_description(
    point_id: str,
    series: pd.DataFrame,
    global_min_value: float,
    global_max_value: float,
) -> str:
    latest_row = series.iloc[-1]
    first_row = series.iloc[0]
    latest_value = float(latest_row["Value"])
    min_value = float(series["Value"].min())
    max_value = float(series["Value"].max())
    count = int(series["Value"].count())
    chart = build_svg_chart(
        series,
        global_min_value=global_min_value,
        global_max_value=global_max_value,
    )

    return f"""<![CDATA[
<div style="font-family: Arial, sans-serif; min-width: 390px;">
  <div style="font-size: 16px; font-weight: bold; margin-bottom: 8px;">Ponto {escape(str(point_id))}</div>
  <table style="border-collapse: collapse; font-size: 12px; margin-bottom: 10px;">
    <tr><td style="padding: 2px 10px 2px 0;"><b>Leituras</b></td><td>{count}</td></tr>
    <tr><td style="padding: 2px 10px 2px 0;"><b>Primeira data</b></td><td>{escape(first_row["DateLabel"])}</td></tr>
    <tr><td style="padding: 2px 10px 2px 0;"><b>Última data</b></td><td>{escape(latest_row["DateLabel"])}</td></tr>
    <tr><td style="padding: 2px 10px 2px 0;"><b>Acumulado final [mm]</b></td><td>{format_mm(latest_value)}</td></tr>
    <tr><td style="padding: 2px 10px 2px 0;"><b>Mínimo [mm]</b></td><td>{format_mm(min_value)}</td></tr>
    <tr><td style="padding: 2px 10px 2px 0;"><b>Máximo [mm]</b></td><td>{format_mm(max_value)}</td></tr>
    <tr><td style="padding: 2px 10px 2px 0;"><b>Longitude</b></td><td>{float(latest_row["X"]):.6f}</td></tr>
    <tr><td style="padding: 2px 10px 2px 0;"><b>Latitude</b></td><td>{float(latest_row["Y"]):.6f}</td></tr>
  </table>
  <div style="font-size: 12px; font-weight: bold; margin-bottom: 4px;">Série temporal</div>
  {chart}
</div>
]]>"""


def make_style_map(bins: int, icon_scale: float) -> tuple[str, list[str]]:
    style_defs: list[str] = []
    style_ids: list[str] = []
    for index in range(bins):
        ratio = index / max(bins - 1, 1)
        color = rgb_to_kml(ratio_to_rgb(ratio))
        style_id = f"s{index + 1}"
        style_ids.append(style_id)
        style_defs.append(
            f"""
    <Style id="{style_id}">
      <IconStyle>
        <color>{color}</color>
        <scale>{icon_scale}</scale>
        <Icon>
          <href>{KML_DOT_ICON}</href>
        </Icon>
      </IconStyle>
    </Style>""".rstrip()
        )
    return "\n".join(style_defs), style_ids


def pick_style_id(value: float, color_min: float, color_max: float, style_ids: list[str]) -> str:
    ratio = value_to_ratio(value, color_min, color_max)
    index = round(ratio * (len(style_ids) - 1))
    return style_ids[index]


def build_placemark(
    point_id: str,
    series: pd.DataFrame,
    color_min: float,
    color_max: float,
    style_ids: list[str],
    global_min_value: float,
    global_max_value: float,
) -> str:
    latest_row = series.iloc[-1]
    x = float(latest_row["X"])
    y = float(latest_row["Y"])
    latest_value = float(latest_row["Value"])
    style_id = pick_style_id(latest_value, color_min, color_max, style_ids)
    description = build_description(
        point_id,
        series,
        global_min_value=global_min_value,
        global_max_value=global_max_value,
    )

    return f"""
    <Placemark>
      <styleUrl>#{style_id}</styleUrl>
      <description>{description}</description>
      <Point>
        <altitudeMode>clampToGround</altitudeMode>
        <coordinates>{x:.8f},{y:.8f},0</coordinates>
      </Point>
    </Placemark>""".rstrip()


def build_document(df: pd.DataFrame, color_min: float, color_max: float, icon_scale: float, bins: int) -> str:
    style_defs, style_ids = make_style_map(bins=bins, icon_scale=icon_scale)
    global_min_value = float(df["Value"].min())
    global_max_value = float(df["Value"].max())

    placemarks = []
    for point_id, series in df.groupby("ID", sort=True):
        ordered = series.sort_values("DateParsed").reset_index(drop=True)
        placemarks.append(
            build_placemark(
                str(point_id),
                ordered,
                color_min,
                color_max,
                style_ids,
                global_min_value=global_min_value,
                global_max_value=global_max_value,
            )
        )

    north = df["Y"].max()
    south = df["Y"].min()
    east = df["X"].max()
    west = df["X"].min()
    center_x = (east + west) / 2
    center_y = (north + south) / 2

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>Série temporal de deslocamentos</name>
    <LookAt>
      <longitude>{center_x:.8f}</longitude>
      <latitude>{center_y:.8f}</latitude>
      <range>900</range>
      <tilt>0</tilt>
      <heading>0</heading>
    </LookAt>
    <ScreenOverlay id="legend">
      <name>Legenda</name>
      <Icon>
        <href>label.png</href>
      </Icon>
      <overlayXY x="0" y="0" xunits="fraction" yunits="fraction"/>
      <screenXY x="20" y="20" xunits="pixels" yunits="pixels"/>
      <size x="360" y="96" xunits="pixels" yunits="pixels"/>
    </ScreenOverlay>
    <Region>
      <LatLonAltBox>
        <north>{north:.8f}</north>
        <south>{south:.8f}</south>
        <east>{east:.8f}</east>
        <west>{west:.8f}</west>
      </LatLonAltBox>
    </Region>
{style_defs}
{chr(10).join(placemarks)}
  </Document>
</kml>
"""


def validate_columns(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"CSV sem as colunas obrigatórias: {missing_text}")


def load_dataframe(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate_columns(df, ("ID", "X", "Y", "Date", "Value"))
    df = df.copy()
    df["X"] = pd.to_numeric(df["X"], errors="coerce")
    df["Y"] = pd.to_numeric(df["Y"], errors="coerce")
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df["DateParsed"] = pd.to_datetime(df["Date"].astype(str), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["ID", "X", "Y", "Value", "DateParsed"]).reset_index(drop=True)
    df["DateLabel"] = df["DateParsed"].dt.strftime("%Y-%m-%d")
    return df


def write_kmz(output_path: Path, document: str, legend_png: bytes) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("doc.kml", document.encode("utf-8"))
        zf.writestr("label.png", legend_png)


def main() -> None:
    args = parse_args()
    input_csv = args.input_csv
    output_kmz = args.output or input_csv.with_suffix(".kmz")

    df = load_dataframe(input_csv)
    if df.empty:
        raise ValueError("Nenhuma linha válida foi encontrada no CSV.")

    document = build_document(
        df=df,
        color_min=args.color_min,
        color_max=args.color_max,
        icon_scale=args.icon_scale,
        bins=args.bins,
    )
    legend_png = make_legend_png(color_min=args.color_min, color_max=args.color_max)
    write_kmz(output_kmz, document, legend_png)

    point_count = df["ID"].nunique()
    row_count = len(df)
    print(f"KMZ gerado com sucesso: {output_kmz}")
    print(f"Pontos: {point_count}")
    print(f"Leituras válidas: {row_count}")
    print(f"Escala de cor: {args.color_min} a {args.color_max} mm")


if __name__ == "__main__":
    main()
