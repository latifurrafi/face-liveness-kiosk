"""Write the two diagrams as editable draw.io files in docs/, with numbers from results/, and export them."""
import json
import shutil
import subprocess
from html import escape

from src.common import RESULTS, ROOT

DOCS, PAPER = ROOT / "docs", ROOT / "paper" / "figures"
DRAWIO = shutil.which("draw.io") or "/Applications/draw.io.app/Contents/MacOS/draw.io"
BLUE, RED, GREEN, INK, MID = "#0072B2", "#D55E00", "#009E73", "#222222", "#6E6E6E"  # Okabe and Ito, safe for colour-blind readers
KIND = {"trained": ("#DCEAF5", BLUE), "frozen": ("#ECECEC", "#6E6E6E"), "fixed": ("#FFFFFF", "#6E6E6E"), "reject": ("#FBE6D9", RED), "accept": ("#DFF1EA", GREEN),
        "group": ("none", "#9A9A9A"), "none": ("none", "none")}
i = lambda t: f"<i>{t}</i>"
sub = lambda a, b: f"<i>{a}</i><sub>{b}</sub>"


class Diagram:
    def __init__(self, name):
        self.name, self.cells, self.n = name, [], 2

    def node(self, x, y, w, h, text="", kind="fixed", size=17, shape="rounded=1;arcSize=6;absoluteArcSize=1;", extra=""):
        fill, stroke = KIND[kind]
        key = f"n{self.n}"; self.n += 1
        style = f"{shape}html=1;whiteSpace=wrap;fontFamily=Times New Roman;fontSize={size};fontColor={INK};fillColor={fill};strokeColor={stroke};strokeWidth=1.4;spacing=2;{extra}"
        self.cells.append(f'<mxCell id="{key}" value="{escape(text, True)}" style="{style}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return key

    def label(self, x, y, w, h, text, size=15, align="center", colour=INK, extra=""):
        return self.node(x, y, w, h, text, "none", size, "text;", f"align={align};verticalAlign=middle;fontColor={colour};spacing=0;{extra}")

    def edge(self, points, colour=INK, dash=False, head=True, width=1.4):
        key = f"e{self.n}"; self.n += 1
        (x0, y0), *mid, (x1, y1) = points
        style = f"html=1;rounded=0;endArrow={'blockThin' if head else 'none'};endFill=1;endSize=5;strokeColor={colour};strokeWidth={width};{'dashed=1;dashPattern=5 4;' if dash else ''}"
        way = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in mid)
        self.cells.append(f'<mxCell id="{key}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{x0}" y="{y0}" as="sourcePoint"/><mxPoint x="{x1}" y="{y1}" as="targetPoint"/>'
                          f'<Array as="points">{way}</Array></mxGeometry></mxCell>')

    def save(self):
        source = DOCS / f"{self.name}.drawio"
        source.write_text(f'<mxfile><diagram name="{self.name}"><mxGraphModel grid="1" gridSize="10" page="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{"".join(self.cells)}</root></mxGraphModel></diagram></mxfile>')
        exports = [["png", "-s", "2", "-b", "10", "-o", str(DOCS / f"{self.name}.png")]] + [["pdf", "--crop", "-o", str(PAPER / f"{self.name}.pdf")]] * PAPER.is_dir()
        for kind in exports:
            subprocess.run([DRAWIO, "-x", "-f", *kind, str(source)], check=True, capture_output=True, timeout=60)


def architecture():
    d = Diagram("architecture")
    # camera frame with a schematic face, its box and five landmarks
    d.label(0, 42, 104, 24, "Input frame"); d.node(0, 68, 104, 104, "", "fixed", shape="rounded=0;")
    d.node(22, 128, 60, 44, "", "frozen", shape="ellipse;", extra="strokeColor=none;fillColor=#D9D9D9;")
    d.node(33, 80, 38, 54, "", "frozen", shape="ellipse;", extra="fillColor=#C9C9C9;strokeColor=none;")
    d.node(27, 76, 50, 62, "", "none", shape="rounded=0;", extra=f"strokeColor={RED};strokeWidth=1.6;")
    for x, y in ((44, 100), (60, 100), (52, 110), (46, 121), (58, 121)):
        d.node(x - 2, y - 2, 4, 4, "", "none", shape="ellipse;", extra=f"fillColor={BLUE};strokeColor=none;")
    d.node(144, 82, 92, 76, "YuNet<br>detector", "frozen"); d.edge([(104, 120), (144, 120)])
    d.label(140, 160, 100, 40, f"box, five<br>landmarks", 14, colour=MID)
    # liveness
    d.node(268, 0, 832, 258, "", "group", shape="rounded=0;", extra="dashed=1;dashPattern=6 4;")
    d.label(278, 4, 420, 24, "<b>Presentation-attack detection</b>", 16, "left")
    d.edge([(236, 120), (254, 120)], head=False)
    ys = (34, 90, 146, 202)
    rows = (("crop 1.4 × box", None, "MobileNetV3-Small", "face"), ("crop 2.1 × box", None, "MobileNetV3-Small", "wide"), ("HSV, YCbCr", "LBP histograms, 1,770-D", "SVM", "LBP"), ("grey level", "FFT statistics, 42-D", "SVM", "FFT"))
    d.edge([(254, ys[0] + 21), (254, ys[3] + 21)], head=False)
    for y, (source, feature, model, z) in zip(ys, rows):
        d.edge([(254, y + 21), (284, y + 21)]); d.node(284, y, 122, 42, source); d.edge([(406, y + 21), (430, y + 21)])
        if feature:
            d.node(430, y, 192, 42, feature); d.edge([(622, y + 21), (646, y + 21)]); d.node(646, y, 84, 42, model, "trained")
        else:
            d.node(430, y, 300, 42, model, "trained")
        d.edge([(730, y + 21), (790, y + 21)]); d.label(732, y - 2, 52, 22, sub("z", z), 15)
    d.node(790, 34, 124, 210, f"Logistic<br>fusion<br><br>{i('P')} = {i('σ')}({i('b')} +<br>Σ<sub><i>k</i></sub> {sub('w', '<i>k</i>')}{sub('z', '<i>k</i>')})", "trained")
    d.edge([(914, 139), (944, 139)]); d.node(944, 92, 138, 94, f"{i('P')} ≥ {i('t')}* ?", "fixed", shape="rhombus;")
    d.edge([(1013, 92), (1013, 58)], RED); d.node(950, 18, 126, 40, "Reject: attack", "reject"); d.label(1018, 64, 30, 22, "no", 15, "left", RED)
    # identification, from right to left
    d.node(0, 290, 1100, 176, "", "group", shape="rounded=0;", extra="dashed=1;dashPattern=6 4;"); d.label(10, 294, 420, 24, "<b>Open-set identification</b>", 16, "left")
    d.edge([(1013, 186), (1013, 326)], GREEN); d.label(1018, 196, 34, 22, "yes", 15, "left", GREEN)
    d.edge([(190, 202), (190, 274), (950, 274), (950, 326)], MID, True); d.label(560, 263, 90, 22, "landmarks", 14, colour=MID, extra="labelBackgroundColor=#FFFFFF;")
    d.node(926, 326, 158, 58, "Five-point alignment,<br>112 × 112"); d.edge([(926, 355), (888, 355)])
    d.node(712, 326, 176, 58, f"ResNet-50, ArcFace,<br><b>x</b> ∈ ℝ<sup>512</sup>", "frozen"); d.edge([(712, 355), (674, 355)])
    d.node(488, 326, 186, 58, f"Cosine similarity,<br>{i('s')}* = max<sub><i>i</i></sub> {i('s')}(<b>x</b>, <b>g</b><sub><i>i</i></sub>)"); d.edge([(488, 355), (446, 355)])
    d.node(516, 412, 130, 46, "encrypted gallery", "fixed", 15, "shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=7;"); d.edge([(581, 412), (581, 384)])
    d.node(316, 312, 130, 86, f"{i('s')}* ≥ {i('τ')} ?", "fixed", shape="rhombus;")
    d.edge([(316, 355), (212, 355)], GREEN); d.label(256, 332, 34, 22, "yes", 15, colour=GREEN); d.node(20, 326, 192, 58, "Attendance record:<br>ID, time, two scores", "accept")
    d.edge([(381, 398), (381, 420)], RED); d.label(388, 398, 30, 20, "no", 15, "left", RED); d.node(316, 420, 130, 36, "Unknown person", "reject", 16)
    for x, kind, text in ((706, "trained", "trained here"), (826, "frozen", "pretrained"), (938, "fixed", "fixed computation")):
        d.node(x, 429, 22, 16, "", kind); d.label(x + 28, 426, 130, 22, text, 15, "left")
    d.save()


def protocol():
    cnn, pad = json.loads((RESULTS / "pad_training_cnn.json").read_text()), json.loads((RESULTS / "pad.json").read_text())
    d = Diagram("protocol")
    for x, w, t in ((0, 158, "Source"), (192, 142, "Partition"), (368, 162, "Purpose")):
        d.label(x, 0, w, 22, f"<b>{t}</b>", 16)
    d.node(0, 28, 158, 112, "CelebA-Spoof,<br>official training list<br><font style='font-size:14px'>(three people shared with the test list removed)</font>")
    for y, a, b, c in ((28, "Fitting", f"{cnn['fit_people']:,} people", "fine-tune networks,<br>fit SVMs"), (90, "Validation", f"{cnn['val_people']} people", f"fusion weights,<br>threshold {i('t')}*")):
        d.edge([(158, y + 25), (192, y + 25)]); d.node(192, y, 142, 50, f"{a}<br>{b}", "trained"); d.edge([(334, y + 25), (368, y + 25)]); d.node(368, y, 162, 50, c, "trained")
    d.edge([(0, 160), (530, 160)], "#9A9A9A", True, False); d.label(150, 149, 230, 22, "model and threshold frozen", 15, colour=MID, extra="labelBackgroundColor=#FFFFFF;fontStyle=2;")
    for y, a, b, c in ((180, "CelebA-Spoof,<br>official test list", f"Test<br>{pad['celeba']['people']} people", "criterion A3,<br>intra-dataset"), (242, "LCC-FASD,<br>evaluation set", f"Test<br>{pad['lcc']['images']:,} images", "criterion A4,<br>cross-dataset")):
        d.node(0, y, 158, 50, a); d.edge([(158, y + 25), (192, y + 25)]); d.node(192, y, 142, 50, b, "accept"); d.edge([(334, y + 25), (368, y + 25)]); d.node(368, y, 162, 50, c, "accept")
    d.save()


if __name__ == "__main__":
    architecture(), protocol()
