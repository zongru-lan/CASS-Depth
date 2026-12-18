from PIL import Image, ImageDraw, ImageFont


from project_paths import PPT_ASSETS


OUT = PPT_ASSETS / "tables"
OUT.mkdir(parents=True, exist_ok=True)

FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

BLUE = "#123A7A"
BLUE_DARK = "#0B2C66"
BLUE_LIGHT = "#EAF2FF"
BLUE_PALE = "#F5F8FF"
GRID = "#B8C4D6"
TEXT = "#161A24"
MUTED = "#5C6678"
ACCENT = "#E04B4B"
WHITE = "#FFFFFF"
BG = "#FBFCFF"


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def text_size(draw, text, fnt):
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


def draw_center(draw, xyxy, text, fnt, fill=TEXT):
    x1, y1, x2, y2 = xyxy
    w, h = text_size(draw, text, fnt)
    draw.text((x1 + (x2 - x1 - w) / 2, y1 + (y2 - y1 - h) / 2 - 2), text, font=fnt, fill=fill)


def draw_left(draw, xyxy, text, fnt, fill=TEXT, pad=28):
    x1, y1, x2, y2 = xyxy
    _, h = text_size(draw, text, fnt)
    draw.text((x1 + pad, y1 + (y2 - y1 - h) / 2 - 2), text, font=fnt, fill=fill)


def rounded_rect(draw, xyxy, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(xyxy, radius=radius, fill=fill, outline=outline, width=width)


def make_table(
    title,
    subtitle,
    headers,
    rows,
    col_widths,
    output,
    best_cells=None,
    highlight_rows=None,
    note=None,
    scale=2,
):
    best_cells = best_cells or set()
    highlight_rows = highlight_rows or set()
    margin = 70 * scale
    title_h = 104 * scale
    subtitle_h = 48 * scale if subtitle else 0
    row_h = 78 * scale
    head_h = 82 * scale
    note_h = 70 * scale if note else 0
    table_w = sum(w * scale for w in col_widths)
    w = table_w + margin * 2
    h = margin + title_h + subtitle_h + head_h + row_h * len(rows) + note_h + margin

    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    title_font = font(34 * scale, True)
    sub_font = font(18 * scale, False)
    head_font = font(22 * scale, True)
    body_font = font(22 * scale, False)
    body_bold = font(22 * scale, True)
    note_font = font(18 * scale, False)

    draw.text((margin, margin - 8 * scale), title, font=title_font, fill=BLUE_DARK)
    if subtitle:
        draw.text((margin, margin + 54 * scale), subtitle, font=sub_font, fill=MUTED)

    x0 = margin
    y0 = margin + title_h + subtitle_h
    rounded_rect(draw, (x0, y0, x0 + table_w, y0 + head_h + row_h * len(rows)), 18 * scale, WHITE, GRID, 2 * scale)

    # Header background
    rounded_rect(draw, (x0, y0, x0 + table_w, y0 + head_h), 18 * scale, BLUE_DARK)
    draw.rectangle((x0, y0 + head_h - 20 * scale, x0 + table_w, y0 + head_h), fill=BLUE_DARK)

    # Column positions
    xs = [x0]
    for cw in col_widths:
        xs.append(xs[-1] + cw * scale)

    # Grid and header labels
    for c, header in enumerate(headers):
        x1, x2 = xs[c], xs[c + 1]
        if c > 0:
            draw.line((x1, y0, x1, y0 + head_h + row_h * len(rows)), fill=GRID, width=2 * scale)
        draw_center(draw, (x1, y0, x2, y0 + head_h), header, head_font, WHITE)

    # Rows
    for r, row in enumerate(rows):
        y1 = y0 + head_h + r * row_h
        y2 = y1 + row_h
        fill = BLUE_LIGHT if r in highlight_rows else (WHITE if r % 2 == 0 else BLUE_PALE)
        draw.rectangle((x0, y1, x0 + table_w, y2), fill=fill)
        draw.line((x0, y1, x0 + table_w, y1), fill=GRID, width=2 * scale)
        for c, value in enumerate(row):
            x1, x2 = xs[c], xs[c + 1]
            is_best = (r, c) in best_cells
            f = body_bold if is_best or r in highlight_rows else body_font
            color = ACCENT if is_best else (BLUE_DARK if r in highlight_rows else TEXT)
            if c == 0:
                draw_left(draw, (x1, y1, x2, y2), value, f, color, pad=28 * scale)
            else:
                draw_center(draw, (x1, y1, x2, y2), value, f, color)

    # Outer border lines over row fills
    draw.rounded_rectangle((x0, y0, x0 + table_w, y0 + head_h + row_h * len(rows)), radius=18 * scale, outline=GRID, width=2 * scale)

    if note:
        ny = y0 + head_h + row_h * len(rows) + 24 * scale
        draw.text((x0, ny), note, font=note_font, fill=MUTED)

    path = OUT / output
    img.save(path, quality=100)
    return path


def paste_card(canvas, box, image_path):
    x, y, w, h = box
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((w, h), Image.Resampling.LANCZOS)
    px = x + (w - img.width) // 2
    py = y + (h - img.height) // 2
    canvas.paste(img, (px, py))


def make_slide(title, subtitle, left_path, right_path, bottom_text, output):
    W, H = 3840, 2160
    img = Image.new("RGB", (W, H), "#F7F9FD")
    draw = ImageDraw.Draw(img)
    title_font = font(78, True)
    sub_font = font(38)
    text_font = font(42, True)
    body_font = font(34)

    # Title marker
    draw.rectangle((130, 110, 152, 250), fill=BLUE_DARK)
    draw.rectangle((165, 110, 188, 250), fill=BLUE)
    draw.text((220, 112), title, font=title_font, fill=BLUE_DARK)
    draw.text((222, 215), subtitle, font=sub_font, fill=MUTED)

    card_y = 360
    card_h = 1240
    card_w = 1690
    gap = 110
    left = (185, card_y, card_w, card_h)
    right = (185 + card_w + gap, card_y, card_w, card_h)
    for x, y, w, h in (left, right):
        rounded_rect(draw, (x, y, x + w, y + h), 34, WHITE, "#D5DDEB", 4)

    paste_card(img, left, left_path)
    paste_card(img, right, right_path)

    # Bottom conclusion card
    bx, by, bw, bh = 185, 1695, 3470, 300
    rounded_rect(draw, (bx, by, bx + bw, by + bh), 28, "#EAF2FF", "#C4D5F2", 3)
    draw.text((bx + 46, by + 42), "结论", font=text_font, fill=BLUE_DARK)
    y = by + 120
    for line in bottom_text:
        draw.text((bx + 58, y), "➢ " + line, font=body_font, fill=TEXT)
        y += 68

    path = OUT / output
    img.save(path, quality=100)
    return path


def main():
    metric = make_table(
        "表 1  米制深度对比（Metric Protocol）",
        "Edge 表示结构边界区域误差；数值越低越好，δ1 越高越好。",
        ["方法", "AbsRel↓", "RMSE↓", "Edge↓", "δ1↑"],
        [
            ["DA-V2-Metric", "0.072", "8.31", "0.295", "0.903"],
            ["DepthPro", "0.067", "5.29", "0.239", "0.942"],
            ["UniDepth", "0.142", "8.39", "0.366", "0.843"],
            ["Ours", "0.089", "6.75", "0.092", "0.925"],
        ],
        [440, 230, 230, 230, 230],
        "01_metric_depth_comparison.png",
        best_cells={(1, 1), (1, 2), (1, 4), (3, 3)},
        highlight_rows={3},
        note="重点：CASS-Depth 的整体精度具有竞争力，且边界误差最低。",
    )

    range_wise = make_table(
        "表 2  不同距离范围 AbsRel 对比",
        "铁路远距离感知关注 60-100m 与 >100m 区间。",
        ["方法", "0-30m↓", "30-60m↓", "60-100m↓", ">100m↓"],
        [
            ["DA-V2-Metric", "0.062", "0.054", "0.077", "0.289"],
            ["DepthPro", "0.067", "0.060", "0.067", "0.084"],
            ["UniDepth", "0.138", "0.154", "0.129", "0.133"],
            ["Ours", "0.107", "0.066", "0.061", "0.107"],
        ],
        [440, 230, 230, 250, 230],
        "02_range_wise_absrel.png",
        best_cells={(0, 1), (0, 2), (1, 4), (3, 3)},
        highlight_rows={3},
        note="重点：Ours 在 60-100m 关键铁路距离段取得最优误差。",
    )

    cass = make_table(
        "表 3  CASS 置信度因子消融",
        "验证局部密度、深度平滑与距离因子的贡献。",
        ["配置", "AbsRel↓", "RMSE↓", "δ1↑"],
        [
            ["无 CASS", "0.075", "6.25", "0.932"],
            ["距离因子", "0.075", "6.19", "0.933"],
            ["密度因子", "0.074", "5.92", "0.934"],
            ["密度 + 平滑", "0.070", "5.79", "0.934"],
            ["完整 CASS", "0.067", "5.64", "0.933"],
        ],
        [520, 250, 250, 250],
        "03_cass_ablation.png",
        best_cells={(4, 1), (4, 2), (2, 3), (3, 3)},
        highlight_rows={4},
        note="重点：密度与平滑因子贡献明显，完整 CASS 效果最好。",
    )

    stageb = make_table(
        "表 4  Stage B 损失项消融",
        "验证尺度恢复、边界保持与远距离监督设计。",
        ["配置", "AbsRel↓", "RMSE↓", "Far↓", "Edge↓"],
        [
            ["Sparse metric only", "0.090", "6.75", "0.110", "0.118"],
            ["+ Grad. consistency", "0.090", "6.76", "0.110", "0.096"],
            ["+ Range-aware weight", "0.090", "6.74", "0.107", "0.095"],
            ["All combined", "0.089", "6.75", "0.107", "0.092"],
        ],
        [560, 220, 220, 220, 220],
        "04_stageb_ablation.png",
        best_cells={(3, 1), (2, 2), (2, 3), (3, 3), (3, 4)},
        highlight_rows={3},
        note="重点：梯度一致性降低边界误差，范围感知监督改善远距离尺度。",
    )

    page1 = make_slide(
        "结果分析：米制深度性能与距离分段表现",
        "总体精度保持竞争力，边界区域与铁路关键距离段表现突出。",
        metric,
        range_wise,
        [
            "CASS-Depth 在米制深度估计上保持竞争性表现，δ1 达到 0.925。",
            "相比大模型基线，CASS-Depth 的边界误差最低，Edge AbsRel 降至 0.092。",
            "在 60-100m 铁路关键距离段取得最优 AbsRel，适合远距离铁路感知。",
        ],
        "page1_metric_and_range.png",
    )

    page2 = make_slide(
        "结果分析：消融实验证明关键模块有效",
        "CASS 解决稀疏监督质量问题，Stage B 平衡尺度恢复与结构保持。",
        cass,
        stageb,
        [
            "CASS 中密度与平滑因子贡献明显，说明抑制孤立点和边界错投点十分关键。",
            "Stage B 的梯度一致性主要降低边界误差，保护轨道与站台边缘结构。",
            "范围感知监督改善远距离尺度恢复，多项约束组合后效果最佳。",
        ],
        "page2_ablation_analysis.png",
    )

    for path in [metric, range_wise, cass, stageb, page1, page2]:
        print(path)


if __name__ == "__main__":
    main()
