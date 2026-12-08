"""Render the blog's diagrams as PNGs using Pillow."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parent
SCALE = 2
BACKGROUND = "#121212"
SURFACE = "#191c20"
INK = "#e6edf3"
LINE = "#939ba3"
GRAY = "#202327"
BLUE = "#293e57"
GREEN = "#294735"
GOLD = "#5c4b23"
ORANGE = "#643f2b"
BLUE_LINE = "#8cb8ec"
GREEN_LINE = "#8fce9a"
FONT = Path("/usr/share/fonts/truetype/dejavu")


class Diagram:
    def __init__(self, width, height):
        self.image = Image.new("RGB", (width * SCALE, height * SCALE), BACKGROUND)
        self.draw = ImageDraw.Draw(self.image)

    def box(self, bounds, fill=SURFACE, outline=LINE, width=2):
        self.draw.rectangle(
            tuple(round(v * SCALE) for v in bounds),
            fill=fill, outline=outline, width=width * SCALE,
        )

    def text(self, x, y, value, size=22, bold=False, color=INK, anchor="mm"):
        font = ImageFont.truetype(
            str(FONT / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),
            size * SCALE,
        )
        self.draw.multiline_text(
            (x * SCALE, y * SCALE), value, font=font, fill=color,
            anchor=anchor, align="center", spacing=5 * SCALE,
        )

    def arrow(self, points, color=LINE, width=3):
        points = [(x * SCALE, y * SCALE) for x, y in points]
        self.draw.line(points, fill=color, width=width * SCALE)
        x, y = points[-1]
        dx, dy = x - points[-2][0], y - points[-2][1]
        length = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / length, dy / length
        head, half = 11 * SCALE, 5 * SCALE
        self.draw.polygon(
            [(x, y), (x - head * ux - half * uy, y - head * uy + half * ux),
             (x - head * ux + half * uy, y - head * uy - half * ux)],
            fill=color,
        )

    def dashed_box(self, bounds):
        x0, y0, x1, y1 = bounds
        for x in range(x0, x1, 16):
            self.draw.line([(x * SCALE, y0 * SCALE), (min(x + 9, x1) * SCALE, y0 * SCALE)], fill=LINE, width=2 * SCALE)
            self.draw.line([(x * SCALE, y1 * SCALE), (min(x + 9, x1) * SCALE, y1 * SCALE)], fill=LINE, width=2 * SCALE)
        for y in range(y0, y1, 16):
            self.draw.line([(x0 * SCALE, y * SCALE), (x0 * SCALE, min(y + 9, y1) * SCALE)], fill=LINE, width=2 * SCALE)
            self.draw.line([(x1 * SCALE, y * SCALE), (x1 * SCALE, min(y + 9, y1) * SCALE)], fill=LINE, width=2 * SCALE)

    def save(self, filename):
        self.image.save(OUT / filename, optimize=True)


def hierarchy():
    d = Diagram(1440, 920)
    d.text(720, 40, "MI455X: workgroups, local storage, and cluster cooperation", 28, True)
    d.box((28, 78, 1412, 882), GRAY)
    d.box((66, 110, 1374, 170), BLUE)
    d.text(720, 140, "HBM / global memory", 26)
    d.box((66, 224, 1374, 284), BLUE)
    d.text(720, 254, "Shared L2 cache", 26)
    d.arrow([(720, 173), (720, 220)])
    d.text(925, 196, "HBM supplies L2", 19)
    d.arrow([(532, 286), (532, 330)])
    d.arrow([(1210, 286), (1210, 330)])
    d.arrow([(125, 330), (125, 286)], GREEN_LINE)
    d.text(320, 309, "Requests combine before accessing L2", 19, color=GREEN_LINE)
    d.text(810, 309, "Multicast reduces L2 -> SE traffic", 20)
    d.box((54, 340, 1010, 836))
    d.text(532, 374, "Shader Engine 0", 26, True)
    d.dashed_box((70, 410, 994, 815))
    d.text(532, 438, "One workgroup cluster (n <= 16)", 24, True)
    for x, member in ((94, "0"), (676, "n - 1")):
        d.box((x, 472, x + 288, 795))
        d.text(x + 144, 497, f"WGP / workgroup {member}", 20, True)
        for s in range(4):
            sx, sy = x + 14 + (s % 2) * 132, 523 + (s // 2) * 91
            d.box((sx, sy, sx + 128, sy + 82), GRAY)
            d.text(sx + 64, sy + 16, f"SIMD32 {s}", 17)
            d.box((sx + 5, sy + 31, sx + 123, sy + 52), GOLD, width=1)
            d.text(sx + 64, sy + 41, "WMMA / VALU", 14)
            d.box((sx + 5, sy + 57, sx + 123, sy + 76), BLUE, width=1)
            d.text(sx + 64, sy + 66, "VGPRs", 14)
        d.box((x + 14, 724, x + 128, 773), ORANGE)
        d.text(x + 71, 748, "TDM", 21)
        d.box((x + 164, 724, x + 274, 773), BLUE)
        d.text(x + 219, 748, "Local LDS", 18)
        d.arrow([(x + 131, 748), (x + 160, 748)], width=2)
    d.text(532, 603, "...", 48, True)
    d.text(532, 660, "Up to 16\nworkgroups", 24)
    d.box((1042, 340, 1386, 836))
    d.text(1214, 374, "Another Shader Engine", 22, True)
    for y, name in ((410, "Cluster B"), (628, "Cluster C")):
        d.dashed_box((1062, y, 1366, y + 185))
        d.text(1214, y + 35, name, 24, True)
        d.text(1214, y + 108, "Workgroups with\nlocal LDS / TDM", 21)
    d.text(720, 858, "A cluster stays within one Shader Engine; other clusters can execute on other Shader Engines.", 20)
    d.text(720, 900, "Each cluster member runs on a different WGP and keeps its own local LDS allocation.", 18)
    d.save("01-device-hierarchy.png")


def tile_reuse():
    d = Diagram(1380, 910)
    d.text(690, 40, "One K step of GEMM in a 4 x 4 workgroup cluster", 28, True)
    d.text(690, 83, "C[m,n] += A[m,k] @ B[k,n]    |    K tile = 64", 23)
    gx, gy, cw, ch = 282, 238, 236, 120
    d.text(754, 123, "N: four output-tile columns", 20)
    for col in range(4):
        x = gx + col * cw
        d.box((x + 12, 151, x + cw - 12, 210), BLUE,
              BLUE_LINE if col == 1 else LINE)
        d.text(x + cw / 2, 180, f"B{col}: 64 x 256", 21, bold=col == 1)
        if col == 1:
            d.arrow([(x + cw / 2, 213), (x + cw / 2, gy - 6)], BLUE_LINE)
    for row in range(4):
        y = gy + row * ch
        d.box((42, y + 29, 246, y + 91), GREEN,
              GREEN_LINE if row == 2 else LINE)
        d.text(144, y + 60, f"A{row}: 256 x 64", 21, bold=row == 2)
        if row == 2:
            d.arrow([(249, y + 60), (gx - 6, y + 60)], GREEN_LINE)
        for col in range(4):
            x = gx + col * cw
            fill = GREEN if row == 2 else BLUE if col == 1 else GRAY
            d.box((x + 5, y + 5, x + cw - 5, y + ch - 5), fill)
            if row == 2 and col == 1:
                d.box((x + 5, y + 5, x + cw - 5, y + 38), BLUE, width=1)
            d.text(x + cw / 2, y + 58, f"C{row},{col}  /  WG {row + 4 * col}", 22, True)
            d.text(x + cw / 2, y + 88, "256 x 256 output tile", 18)
    d.text(754, 747, "1024 x 1024 logical output tile; 16 distinct workgroup output tiles", 21)
    d.box((42, 789, 647, 859), GREEN, GREEN_LINE)
    d.text(344, 824, "A2 reuse: WG 2, 6, 10, 14 (one row)", 22, True)
    d.box((673, 789, 1278, 859), BLUE, BLUE_LINE)
    d.text(976, 824, "B1 reuse: WG 4, 5, 6, 7 (one column)", 22, True)
    d.text(690, 887, "Each input tile is reused by four workgroups and delivered to each workgroup's local LDS.", 18)
    d.save("02-cluster-tile-reuse.png")


def dataflow():
    d = Diagram(1380, 575)
    d.text(690, 40, "GEMM input path within each workgroup", 28, True)
    d.text(690, 84, "Repeat for successive K tiles; accumulate C in FP32", 23)
    boxes = [
        ((40, 152, 310, 325), BLUE, "Input tiles", "A: 256 x 64\nB: 64 x 256", "Global memory"),
        ((382, 152, 652, 325), BLUE, "Local LDS", "Replicated inputs\nfor this workgroup", "Buffered tiles"),
        ((724, 152, 994, 325), BLUE, "Operand registers", "WMMA operand\nlayouts", "VGPRs"),
        ((1066, 152, 1336, 325), GOLD, "WMMA", "C += A @ B\nFP32 accumulation", "256 x 256 output"),
    ]
    for bounds, fill, title, body, footer in boxes:
        x0, y0, x1, y1 = bounds
        d.box(bounds, fill)
        d.text((x0 + x1) / 2, y0 + 32, title, 22, True)
        d.text((x0 + x1) / 2, y0 + 94, body, 20)
        d.text((x0 + x1) / 2, y1 - 22, footer, 18)
    for start, label, color in [(310, "TDM", "#e9a36e"), (652, "LDS read", LINE), (994, "Compute", LINE)]:
        d.arrow([(start + 4, 239), (start + 68, 239)], color)
        d.text(start + 36, 358, label, 18)
    d.box((40, 405, 652, 478), ORANGE)
    d.text(346, 442, "Multicast can combine matching input requests\nfrom workgroups in the cluster.", 21)
    d.box((724, 405, 1336, 478), GRAY)
    d.text(1030, 442, "Each workgroup performs its own\nLDS reads and matrix computation.", 21)
    d.text(690, 525, "Wait for required TDM loads before consuming a tile; finish readers before reusing its buffer.", 20)
    d.save("03-gemm-dataflow.png")


def multicast_masks():
    d = Diagram(1440, 800)
    d.text(720, 38, "From operand replication to multicast masks", 28, True)
    d.text(720, 82, "Example: workgroup 6 at output-tile coordinates (M, N) = (2, 1)", 23)
    d.text(203, 132, "1. Vary the free ID bits", 22, True)
    d.text(644, 132, "2. Find the sharing group", 22, True)
    d.text(1161, 132, "3. Set the multicast mask", 22, True)

    current_wg = 6
    operands = [
        ("A", 170, (2, 3), GREEN, GREEN_LINE, "M = 2; N varies"),
        ("B", 466, (0, 1), BLUE, BLUE_LINE, "N = 1; M varies"),
    ]
    for operand, top, free_bits, fill, accent, coordinates in operands:
        free_mask = sum(1 << bit for bit in free_bits)
        members = [wg for wg in range(16) if (wg & ~free_mask) == (current_wg & ~free_mask)]
        multicast_mask = sum(1 << wg for wg in members)

        d.box((32, top, 374, top + 268))
        d.box((434, top, 854, top + 268))
        d.box((914, top, 1408, top + 268))
        d.text(203, top + 28, f"{operand} operand: {coordinates}", 21, True, accent)
        d.text(203, top + 65, "Workgroup-ID bits", 18)
        for index, bit in enumerate(reversed(range(4))):
            x = 96 + index * 72
            is_free = bit in free_bits
            d.text(x, top + 95, f"b{bit} ({'N' if bit >= 2 else 'M'})", 16)
            d.box((x - 30, top + 114, x + 30, top + 160), fill if is_free else GRAY,
                  accent if is_free else LINE)
            d.text(x, top + 137, "*" if is_free else str((current_wg >> bit) & 1), 27, True)
        d.text(203, top + 196, "* = free bit (0 or 1)", 20, color=accent)
        d.text(203, top + 236, "A zero layout basis makes a bit free.", 17)

        d.text(644, top + 28, f"Same {operand} tile in four workgroups", 20, True, accent)
        grid_x, grid_y, cell_w, cell_h = 499, top + 73, 72, 42
        for col in range(4):
            d.text(grid_x + (col + 0.5) * cell_w, grid_y - 17, f"N={col}", 15)
        for row in range(4):
            d.text(grid_x - 32, grid_y + (row + 0.5) * cell_h, f"M={row}", 15)
            for col in range(4):
                wg = row + 4 * col
                x, y = grid_x + col * cell_w, grid_y + row * cell_h
                d.box((x + 3, y + 3, x + cell_w - 3, y + cell_h - 3),
                      fill if wg in members else GRAY,
                      INK if wg == current_wg else accent if wg in members else LINE,
                      width=3 if wg == current_wg else 1)
                d.text(x + cell_w / 2, y + cell_h / 2, str(wg), 20, wg in members)
        d.text(644, top + 253, "Cell labels are workgroup IDs.", 16)

        d.text(1161, top + 28, "One bit per workgroup", 21, True)
        for index, wg in enumerate(reversed(range(16))):
            x = 961 + index * 25
            is_member = bool(multicast_mask & (1 << wg))
            d.text(x + 12.5, top + 87, str(wg), 14, color=accent if is_member else LINE)
            d.box((x + 1, top + 109, x + 24, top + 151),
                  fill if is_member else GRAY, accent if is_member else LINE, width=1)
            d.text(x + 12.5, top + 130, str(int(is_member)), 19, is_member)
        d.text(1161, top + 191, f"0x{multicast_mask:04x}", 31, True, accent)
        d.text(1161, top + 236, "Workgroups: " + ", ".join(map(str, members)), 20)
        d.arrow([(385, top + 134), (423, top + 134)], accent)
        d.arrow([(865, top + 134), (903, top + 134)], accent)

    d.text(720, 773, "Workgroup 6 (white outline) belongs to both groups; each member keeps its own copy in local LDS.", 21)
    d.save("04-layout-to-multicast-mask.png")


def multicast_teaser():
    """Show the multicast response path to four members of the 4x4 cluster."""
    d = Diagram(1440, 900)
    d.text(720, 82, "Multicast on MI455X", 58, True)
    d.text(720, 148, "Triton Gluon  /  Workgroup clusters", 27, color=LINE)

    def operand_tile(x, y, cell=16, gap=4):
        # Identical cell patterns indicate copies of the same operand tile.
        for row in range(3):
            for col in range(4):
                left, top = x + col * (cell + gap), y + row * (cell + gap)
                d.box((left, top, left + cell, top + cell),
                      GREEN_LINE if (row + col) % 3 == 0 else GREEN,
                      GREEN_LINE, width=1)

    # The L2 response crosses the SE boundary once, then fans out inside it.
    d.box((515, 220, 925, 348), BLUE, BLUE_LINE)
    d.text(592, 264, "L2", 37, True)
    d.text(650, 308, "Shared operand tile", 20)
    operand_tile(805, 249)

    d.box((62, 403, 1378, 790), SURFACE, LINE)
    d.text(100, 438, "Shader Engine", 25, True, anchor="lm")
    d.text(1338, 438, "Four recipients in one cluster", 21, color=LINE, anchor="rm")

    d.arrow([(720, 351), (720, 498)], GREEN_LINE, width=5)
    d.text(915, 377, "One combined response", 22, color=GREEN_LINE)

    centers = [235, 558, 881, 1204]
    d.draw.line([(centers[0] * SCALE, 504 * SCALE),
                 (centers[-1] * SCALE, 504 * SCALE)], fill=GREEN_LINE, width=5 * SCALE)
    for center, wg in zip(centers, (0, 4, 8, 12)):
        d.arrow([(center, 506), (center, 557)], GREEN_LINE, width=4)
        d.box((center - 126, 564, center + 126, 748), BLUE, BLUE_LINE)
        d.text(center, 596, f"Workgroup {wg}", 24, True)
        operand_tile(center - 38, 622)
        d.text(center, 719, "Local LDS", 22)

    d.text(720, 842, "One shared transfer.  Four local copies.", 30, True, color=GREEN_LINE)
    d.save("00-multicast-teaser.png")


if __name__ == "__main__":
    multicast_teaser()
    hierarchy()
    tile_reuse()
    dataflow()
    multicast_masks()
