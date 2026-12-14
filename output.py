import os, csv, json, time, itertools, math, hashlib
from pathlib import Path
from datetime import datetime
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import settings as cfg

OUT = Path(os.environ.get("SIS_OUTPUT", Path(__file__).resolve().parent / "result"))
BLUE, RED, GREEN = "#1f617e", "#b84e36", "#368468"


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with (OUT / "log.txt").open("a", encoding="utf8") as f:
        print(line, file=f)


def configure():
    try:
        font_manager.findfont(cfg.FONT, fallback_to_default=False)
        face = cfg.FONT
    except ValueError:
        face = font_manager.FontProperties(
            fname=font_manager.findfont(
                font_manager.FontProperties(family=["Liberation Serif", "DejaVu Serif"])
            )
        ).get_name()
        log(f"WARNING 未找到 {cfg.FONT}，替用 {face}")
    plt.rcParams.update(
        {
            "font.family": face,
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 110,
            "legend.frameon": False,
            "axes.formatter.limits": (-3, 4),
        }
    )
    return face


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    tmp.replace(path)


def table(name, rows):
    path = OUT / (name + ".csv")
    tmp = path.with_suffix(".part")
    it = iter(rows)
    first = next(it)
    n = missing = 0
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(first))
        w.writeheader()
        it = itertools.chain([first], it)
        while batch := list(itertools.islice(it, 512)):
            for row in batch:
                if row.keys() != first.keys():
                    raise ValueError("inconsistent columns")
                for key, x in row.items():
                    if (
                        x is None
                        and key in ("I_at_min", "R_at_min")
                        and row["interior_minima"] == 0
                    ):
                        continue
                    if isinstance(x, str):
                        continue
                    if not math.isfinite(x):
                        if key == "acf" and math.isnan(x):
                            missing += 1
                            continue
                        raise FloatingPointError((name, n, key, x))
                n += 1
            w.writerows(batch)
    tmp.replace(path)
    log(f"{name} rows={n} undefined_ACF={missing}")


def panel_titles(number, fig):
    titles = cfg.PANEL_TITLES.get(number, ())
    if len(fig.axes)==1 and not titles:
        return
    if len(fig.axes)!=len(titles):
        raise ValueError(f"Fig{number}: mismatch in panel count")
    fig.canvas.draw()
    has_offset = any(ax.yaxis.get_offset_text().get_text() for ax in fig.axes)
    for k, (ax, title) in enumerate(zip(fig.axes, titles)):
        label = f"({chr(97+k)})  {title}"
        ax.set_title(label, loc="left", pad=19 if has_offset else 8,
                     fontsize=cfg.PANEL_SIZE, fontweight="bold", color=cfg.PANEL_COLOR)
    log(f"Fig{number} panels: {titles}")


def save(name, fig):
    number = cfg.FIGURE_IDS[12][0] if name == "E07_PA" else cfg.FIGURE_IDS[int(name[1:])][0]
    try:
        panel_titles(number, fig)
        fig.tight_layout(pad=1.15, h_pad=1.45, w_pad=1.45)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            title = ax.get_title(loc="left")
            if title:
                art = next(txt for txt in ax.get_children()
                           if isinstance(txt, matplotlib.text.Text) and txt.get_text()==title)
                box = art.get_window_extent(renderer)
                offset = ax.yaxis.get_offset_text()
                if box.x0 < -1 or box.x1 > fig.bbox.x1+1 or box.y1 > fig.bbox.y1+1:
                    raise ValueError(f"Fig{number} title clipped: {title}")
                if offset.get_text() and offset.get_visible() and box.overlaps(offset.get_window_extent(renderer)):
                    raise ValueError(f"Fig{number} title overlaps axis offset")
        for suffix in ("png", "pdf", "eps"):
            target = OUT / f"Fig{number}.{suffix}"
            tmp = target.with_suffix(".part")
            try:
                fig.savefig(tmp, format=suffix, dpi=cfg.DPI,
                            transparent=cfg.TRANSPARENT and suffix != "eps")
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
    finally:
        plt.close(fig)
