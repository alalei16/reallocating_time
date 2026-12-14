from pathlib import Path
from datetime import datetime
import argparse
import json
import re
import math
import os
import platform
import shutil
import tempfile

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

VERSION = "2.5.0"
HERE = Path(__file__).resolve().parent
OUTPUT_DIR = (HERE.parent if HERE.name == "code" else HERE) / "Fig"
FIGURE_NAME = "Fig1"
PNG_DPI = 600
FONT = "DejaVu Sans"
TRANSPARENT = False
DESIGN = dict(neighbours=(6,15), panels=3, baseline="symbolic")
TIKZ = r"""\begin{tikzpicture}[x=1cm,y=1cm,font=\small,>=stealth]
\definecolor{contactink}{HTML}{18364F}
\definecolor{contactone}{HTML}{215998}
\definecolor{contacttwo}{HTML}{006F65}
\definecolor{contactout}{HTML}{964819}
\color{contactink}
\path[use as bounding box] (0,0) rectangle (16,10.0);
\node[anchor=west,font=\bfseries] at (0,9.72) {(a) Where does withdrawn contact time go?};
\node[anchor=east] at (16,9.72) {Same person in both layers};
\node[contactone,font=\small\bfseries] at (2.35,9.00) {Layer 1: higher hazard};
\node[contacttwo,font=\small\bfseries] at (13.65,9.00) {Layer 2: lower hazard};
\foreach \ang in {90,150,...,390}{
  \draw[contactone,line width=1.55pt] (2.35,7.12) -- ++(\ang:1.29)
      node[circle,draw=contactone,fill=contactone!13,minimum size=9pt,inner sep=0pt,line width=.7pt] {};
}
\foreach \ang in {90,114,...,426}{
  \draw[contacttwo,line width=.73pt] (13.65,7.12) -- ++(\ang:1.29)
      node[circle,draw=contacttwo,fill=contacttwo!15,minimum size=9pt,inner sep=0pt,line width=.7pt] {};
}
\foreach \cx in {2.35,13.65}{
 \filldraw[fill=contactink,draw=white,line width=.8pt] (\cx,7.12) circle (.30);
 \fill[white] (\cx,7.21) circle (.087);
 \fill[white,rounded corners=1.5pt] (\cx-.15,6.96) rectangle (\cx+.15,7.095);
}
\node at (8,8.64) {$D(\rho^I)=(a-m)H(\rho^I)$};
\draw[->,contactone,line width=1.2pt] (4.05,7.12) -- (7.82,7.12)
 node[midway,above=6pt,font=\small\bfseries] {Withdrawn}
 node[midway,below=4pt] {$D(\rho^I)$};
\draw[->,contacttwo,line width=1.2pt] (8.15,7.12) -- (11.95,7.12)
 node[midway,above=6pt,font=\small\bfseries] {Transferred}
 node[midway,below=4pt] {$qD(\rho^I)$};
\fill (8,7.12) circle (.10);
\draw[->,contactout,line width=1.1pt] (8,6.97) -- (8,5.97);
\node[contactout,font=\small\bfseries] at (8,5.64) {Outside both settings};
\node[contactout] at (8,5.14) {$\alpha_{\rm out}=(1-q)D(\rho^I)$};
\node[contactone] at (2.35,5.14) {$\alpha_1=a-D(\rho^I)$};
\node[contacttwo] at (13.65,5.14) {$\alpha_2=1-a+qD(\rho^I)$};
\draw[contactink!32] (0,4.64) -- (16,4.64) (8.00,4.36) -- (8.00,.12);
\node[anchor=west,font=\bfseries] at (0,4.12) {(b) Transmission contributions};
\node at (4,3.34) {Layer capacity at full allocation \quad $B_\ell=\beta_\ell k_\ell$};
\node[contactone,font=\small\bfseries] at (2,2.55) {Removed};
\node[contacttwo,font=\small\bfseries] at (6,2.55) {Added};
\node[contactone] at (2,1.99) {$B_1D(\rho^I)$};
\node[contacttwo] at (6,1.99) {$qB_2D(\rho^I)$};
\draw[contactink!32] (.35,1.49) -- (7.65,1.49);
\node at (4,.84) {$\beta(\rho^I)=B_0+M D(\rho^I)$};
\node[anchor=west,font=\bfseries] at (8.22,4.12) {(c) Infection and recovery};
\fill[contactone] (9.00,2.29) circle (.55);
\fill[contactout] (15.02,2.29) circle (.55);
\node[white,font=\large] at (9.00,2.29) {$\rho^S$};
\node[white,font=\large] at (15.02,2.29) {$\rho^I$};
\draw[->,line width=1pt] (9.58,2.48) to[bend left=19] (14.44,2.48);
\draw[->,line width=1pt] (14.44,2.10) to[bend left=19] (9.58,2.10);
\node at (12.01,3.49) {Infection \quad $\rho^S\rho^I\beta(\rho^I)$};
\node at (12.01,1.07) {Recovery \quad $\mu\rho^I$};
\node at (12.01,.39) {$\rho^I\longrightarrow D(\rho^I)\longrightarrow\beta(\rho^I)$};
\end{tikzpicture}"""
TEX_DOCUMENT = (r"""\documentclass[10pt,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,tikz}
\begin{document}
\sffamily
""" + TIKZ + "\n" + r"""\end{document}
""")
COLORS = {k: "#" + v for k, v in re.findall(
    r"\\definecolor\{(\w+)\}\{HTML\}\{(\w+)\}", TIKZ)}
COLORS["white"] = "#ffffff"
INK, BLUE, TEAL, COPPER = (COLORS["contact" + name] for name in ("ink", "one", "two", "out"))


def tint(color, fraction):
    return tuple(1 - fraction * (1 - c) for c in matplotlib.colors.to_rgb(color))


def draw():
    fig = plt.figure(figsize=(16 / 2.54, 10 / 2.54), dpi=144)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 16), ylim=(0, 10))
    ax.set_axis_off()

    def dot(x, y, r, fill, edge="none", lw=0):
        ax.add_patch(Circle((x, y), r, facecolor=fill, edgecolor=edge,
                            linewidth=lw, zorder=2))

    def arrow(start, end, color, width, bend=0):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
                    shrinkA=0, shrinkB=0, color=color, linewidth=width,
                    connectionstyle=f"arc3,rad={bend}"))

    def label(x, y, text, color=INK, bold=False, anchor="center", size=8.3):
        ax.text(x, y, text.replace(r"\quad ", "   "), ha=anchor, va="center",
                fontsize=size, color=color, weight="bold" if bold else "normal", zorder=4)

    for x, n, color, width, strength in zip((2.35, 13.65), DESIGN["neighbours"],
                                            (BLUE, TEAL), (1.55, .73), (.13, .15)):
        for j in range(n):
            angle = math.radians(90 + 360 * j / n)
            u, v = x + 1.29 * math.cos(angle), 7.12 + 1.29 * math.sin(angle)
            ax.plot([x, u], [7.12, v], color=color, lw=width, zorder=1)
            dot(u, v, 4.5 * 2.54 / 72.27, tint(color, strength), color, .7)
        dot(x, 7.12, .30, INK, "white", .8)
        dot(x, 7.21, .087, "white")
        ax.add_patch(FancyBboxPatch((x - .15, 6.96), .30, .135,
                     boxstyle="round,pad=0,rounding_size=.052", color="white", lw=0, zorder=3))

    dot(8, 7.12, .10, INK)
    arrow((4.05, 7.12), (7.82, 7.12), BLUE, 1.2)
    arrow((8.15, 7.12), (11.95, 7.12), TEAL, 1.2)
    arrow((8, 6.97), (8, 5.97), COPPER, 1.1)
    for x0, y0, x1, y1 in [(0, 4.64, 16, 4.64), (8, 4.36, 8, .12), (.35, 1.49, 7.65, 1.49)]:
        ax.plot([x0, x1], [y0, y1], color=tint(INK, .32), lw=.4)
    dot(9, 2.29, .55, BLUE)
    dot(15.02, 2.29, .55, COPPER)
    arrow((9.58, 2.48), (14.44, 2.48), INK, 1, -.17)
    arrow((14.44, 2.10), (9.58, 2.10), INK, 1, -.17)

    nodes = re.findall(r"^\\node(?:\[([^]]*)\])? at \(([\d.]+),([\d.]+)\) \{(.*)\};$",
                       TIKZ, re.MULTILINE)
    if len(nodes) != TIKZ.count(r"\node"):
        raise ValueError("Unparsed manuscript label")
    for options, x, y, text in nodes:
        color = COLORS.get(options.split(",")[0], INK)
        anchor = "left" if "west" in options else "right" if "east" in options else "center"
        x = float(x) + {"left": .11, "right": -.11, "center": 0}[anchor]
        size = 12 if "large" in options else 9.4 if text.startswith("$") else 8.25
        label(x, float(y), text, color, "bfseries" in options, anchor, size)
    flow = re.findall(r"^ node\[midway,.*?\] \{(.*)\};?$", TIKZ, re.MULTILINE)
    if len(flow) != 4:
        raise ValueError("Expected four time-allocation labels")
    for x, c, title, formula in [(5.935, BLUE, *flow[:2]), (10.05, TEAL, *flow[2:])]:
        label(x, 7.57, title, c, True)
        label(x, 6.70, formula, c, size=9.4)
    return fig


def render(folder,face,dpi=PNG_DPI,transparent=TRANSPARENT):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    with plt.rc_context({"font.family":face,"mathtext.fontset":"cm",
                         "pdf.fonttype":42,"ps.fonttype":42,"savefig.bbox":None}):
        fig=draw()
        try:
            fig.canvas.draw()
            renderer=fig.canvas.get_renderer()
            boxes=[]
            for txt in fig.axes[0].texts:
                box=txt.get_window_extent(renderer)
                if not fig.bbox.contains(*box.min) or not fig.bbox.contains(*box.max):
                    raise ValueError("Clipped: "+txt.get_text())
                if any(box.overlaps(b) for b in boxes):
                    raise ValueError("Overlapping label: "+txt.get_text())
                boxes.append(box)
            for ext in ("pdf","eps","png"):
                file=folder/f"{FIGURE_NAME}.{ext}"
                fig.savefig(file,dpi=dpi,transparent=transparent and ext!="eps")
                if file.stat().st_size<1000:
                    raise IOError(str(file))
            (folder / "Fig1_TikZ.tex").write_text(TEX_DOCUMENT, encoding="utf-8")
            return dict(panels=DESIGN["panels"],labels_checked=len(boxes),baseline="symbolic")
        finally:
            plt.close(fig)


def publish(images, target, report):
    target=Path(target)
    target.mkdir(parents=True,exist_ok=True)
    backup=Path(report)/("previous_Fig_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        stage=Path(tmp)
        changed=[]
        for name,src in images.items():
            dst=target/name
            if dst.is_file() and dst.read_bytes()==src.read_bytes():
                continue
            shutil.copyfile(src,stage/name)
            if (stage/name).read_bytes()!=src.read_bytes():
                raise IOError(f"Copy check failed: {name}")
            if dst.exists():
                backup.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(dst,backup/name)
            changed.append(name)
        done=[]
        try:
            for name in changed:
                (stage/name).replace(target/name)
                done.append(name)
        except Exception:
            for name in reversed(done):
                if (backup/name).is_file():
                    shutil.copyfile(backup/name,target/name)
                else:
                    (target/name).unlink(missing_ok=True)
            raise


def main():
    if (HERE/"run_all.py").exists() and (HERE/"settings.py").exists():
        from run_all import main as run
        run(0)
        return
    ap=argparse.ArgumentParser(description='Fig1 双层 SIS 模型与时间补偿 / Two-layer SIS and compensatory contact time.\n目的：展示时间去向、传播能力的得失和感染反馈。Trace time use and transmission feedback.\n确定性矢量图，无随机数。独立运行只依赖 Matplotlib。\n')
    ap.add_argument("--fig-dir",type=Path,default=OUTPUT_DIR)
    ap.add_argument("--out",type=Path,default=HERE/"result")
    ap.add_argument("--mode",choices=("smoke","full"),default="full")
    ap.add_argument("--no-sync",action="store_true")
    args=ap.parse_args()
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder=args.out/Path(__file__).stem/stamp
    folder.mkdir(parents=True,exist_ok=False)
    face=FONT
    try:
        font_manager.findfont(face,fallback_to_default=False)
    except ValueError:
        face=font_manager.FontProperties(fname=font_manager.findfont(
            font_manager.FontProperties(family=["DejaVu Sans"]))).get_name()
        print(f"WARNING 未找到 {FONT}，替用 {face}")
    config=dict(version=VERSION,mode=args.mode,design=DESIGN,font=face,dpi=PNG_DPI,
                python=platform.python_version(),matplotlib=matplotlib.__version__,run_id=stamp)
    (folder/"config.json").write_text(json.dumps(config,indent=2),encoding="utf8")
    try:
        values=render(folder,face)
        if not args.no_sync and args.mode=="full":
            publish({p.name:p for p in folder.glob(f"{FIGURE_NAME}.*")},args.fig_dir,folder)
        status=dict(state="PASS",checks=values)
    except Exception as err:
        status=dict(state="FAIL",error=repr(err))
        raise
    finally:
        (folder/"status.json").write_text(json.dumps(status,indent=2),encoding="utf8")
        print(folder,status)


if __name__=="__main__":
    main()
