"""Redraw the architecture diagram that opens each notebook: finished boxes in colour, the rest grey.

Run from anywhere:  uv run python scripts/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch

INK, GREY = "#333333", "#b5b5b5"
PINK, YELLOW, ORANGE, BLUE, PURPLE = "#fbe3fb", "#fdfccf", "#ffe3bf", "#d6f0fc", "#dedaff"
ENC, DEC = 2.6, 6.8                                    # x centres of the two columns

# name: (label, x, y, height, colour)
BOXES = {
    "emb_in": ("Input\nEmbedding", ENC, 0.9, 0.8, PINK),
    "emb_out": ("Output\nEmbedding", DEC, 0.9, 0.8, PINK),
    "enc_att": ("Multi-Head\nAttention", ENC, 3.5, 0.8, PINK),
    "enc_norm1": ("Add & Norm", ENC, 4.2, 0.45, YELLOW),
    "enc_ff": ("Feed Forward", ENC, 5.6, 0.45, ORANGE),
    "enc_norm2": ("Add & Norm", ENC, 6.1, 0.45, YELLOW),
    "dec_att": ("Masked Multi-\nHead Attention", DEC, 3.5, 0.8, PINK),
    "dec_norm1": ("Add & Norm", DEC, 4.2, 0.45, YELLOW),
    "cross_att": ("Multi-Head\nAttention", DEC, 5.6, 0.8, PINK),
    "dec_norm2": ("Add & Norm", DEC, 6.3, 0.45, YELLOW),
    "dec_ff": ("Feed Forward", DEC, 7.5, 0.45, ORANGE),
    "dec_norm3": ("Add & Norm", DEC, 8.0, 0.45, YELLOW),
    "linear": ("Linear", DEC, 9.1, 0.5, BLUE),
    "softmax": ("Softmax", DEC, 9.95, 0.5, PURPLE),
}
WIDTH = 2.1


def draw(done, now, path):
    """`done` and `now` are sets of box names, plus "pos" for both positional encodings."""
    fig, ax = plt.subplots(figsize=(6.4, 7.2))

    def arrow(*points):
        ax.plot(*zip(*points[:-1]), c=INK, lw=1.1, zorder=1, solid_joinstyle="round")
        ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, shrinkA=0, shrinkB=0))

    for x, bottom, top, label, tx in [(ENC, 2.45, 6.6, "Encoder\nlayer", 0.25), (DEC, 2.45, 8.5, "Decoder\nlayer", 9.1)]:
        ax.add_patch(FancyBboxPatch((x - 1.5, bottom), 3, top - bottom, boxstyle="round,pad=0,rounding_size=0.12", fc="#f4f8f2", ec=INK, lw=0.8, zorder=0))
        ax.text(tx, (bottom + top) / 2 - 0.2, label, ha="center", va="center", fontsize=10)

    for name, (label, x, y, h, colour) in BOXES.items():
        lit = name in done or name in now
        ax.add_patch(FancyBboxPatch((x - WIDTH / 2, y - h / 2), WIDTH, h, boxstyle="round,pad=0,rounding_size=0.08", zorder=3,
                                    fc=colour if lit else "#f3f3f3", ec="#c62828" if name in now else INK if lit else GREY, lw=2.8 if name in now else 1))
        ax.text(x, y, label, ha="center", va="center", fontsize=9.5, color=INK if lit else "#777777", zorder=4)

    for x, side in [(ENC, -1), (DEC, 1)]:                # input, embedding, position, then up into the layer
        lit = "pos" in done or "pos" in now
        colour = "#c62828" if "pos" in now else INK if lit else GREY
        ax.add_patch(Circle((x, 1.95), 0.18, fc="white", ec=INK, zorder=3))
        ax.text(x, 1.94, "+", ha="center", va="center", fontsize=13, zorder=4)
        ax.add_patch(Circle((x + side * 0.8, 1.95), 0.27, fc="white", ec=colour, lw=1.4, zorder=3))
        wave = np.linspace(-1, 1, 41)
        ax.plot(x + side * 0.8 + 0.22 * wave, 1.95 + 0.1 * np.sin(np.pi * wave), c=colour, lw=1.4, zorder=4)
        ax.plot([x + side * 0.18, x + side * 0.53], [1.95, 1.95], c=INK, lw=1.1)
        ax.text(x + side * 1.2, 1.95, "Positional\nEncoding", ha="right" if side < 0 else "left", va="center", fontsize=9, color=INK if lit else "#777777")
        arrow((x, 0.05), (x, 0.5))
        arrow((x, 1.3), (x, 1.77))
        arrow((x, 2.13), (x, 3.1))
        arrow((x, 2.8), (x - 0.65, 2.8), (x - 0.65, 3.1))
        arrow((x, 2.8), (x + 0.65, 2.8), (x + 0.65, 3.1))
        arrow((x, 2.62), (x + side * 1.28, 2.62), (x + side * 1.28, 4.2), (x + side * 1.05, 4.2))

    arrow((ENC, 4.42), (ENC, 5.37))                      # encoder: up to feed-forward, with its bypass
    arrow((ENC, 4.85), (ENC - 1.28, 4.85), (ENC - 1.28, 6.1), (ENC - 1.05, 6.1))
    arrow((ENC, 6.32), (ENC, 6.95), (4.7, 6.95), (4.7, 4.85), (DEC - 0.65, 4.85), (DEC - 0.65, 5.2))   # encoder output: K and V
    arrow((DEC - 0.65, 4.85), (DEC, 4.85), (DEC, 5.2))
    arrow((DEC, 4.42), (DEC, 4.68), (DEC + 0.65, 4.68), (DEC + 0.65, 5.2))                             # decoder: Q
    arrow((DEC + 0.65, 4.68), (DEC + 1.28, 4.68), (DEC + 1.28, 6.3), (DEC + 1.05, 6.3))
    arrow((DEC, 6.52), (DEC, 7.27))
    arrow((DEC, 6.88), (DEC + 1.28, 6.88), (DEC + 1.28, 8.0), (DEC + 1.05, 8.0))
    arrow((DEC, 8.22), (DEC, 8.85))
    arrow((DEC, 9.35), (DEC, 9.7))
    arrow((DEC, 10.2), (DEC, 10.55))
    ax.text(DEC, 10.75, "Output probabilities", ha="center", fontsize=10)
    ax.text(ENC, -0.15, "Inputs", ha="center", fontsize=10)
    ax.text(DEC, -0.15, "Outputs (shifted right)", ha="center", fontsize=10)
    ax.set(xlim=(-0.4, 9.8), ylim=(-0.3, 11.05))
    ax.axis("off")
    fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


EMBED = {"emb_in", "emb_out"}
ATTENTION = {"enc_att", "dec_att", "cross_att"}
ADD_NORM_FF = {"enc_norm1", "enc_ff", "enc_norm2", "dec_norm1", "dec_norm2", "dec_ff", "dec_norm3"}
PROGRESS = {                                             # notebook: (finished boxes, today's boxes)
    "01": ({*BOXES, "pos"}, set()),                      # the destination
    "02": (set(), EMBED),
    "03": (EMBED, {"pos"}),
    "04": ({*EMBED, "pos"}, {"enc_att", "dec_att", "cross_att"}),
    "05": ({*EMBED, "pos"}, {"enc_att"}),
    "06": ({*EMBED, "pos", "enc_att"}, {"dec_att"}),
    "07": ({*EMBED, "pos"}, {"enc_att", "dec_att"}),
    "08": ({*EMBED, "pos", "enc_att", "dec_att"}, {"cross_att"}),
    "09": ({*EMBED, "pos", *ATTENTION}, ADD_NORM_FF),
    "10": ({*EMBED, "pos"}, {*ATTENTION, *ADD_NORM_FF}),
    "11": ({*EMBED, "pos", *ATTENTION, *ADD_NORM_FF}, {"linear", "softmax"}),
    "12": ({*BOXES, "pos"}, ATTENTION),
    "13": ({*BOXES, "pos"}, {*BOXES}),
    "14": ({*BOXES, "pos"}, set()),
    "15": ({*BOXES, "pos"}, set()),
}

images = Path(__file__).resolve().parent.parent / "docs" / "images"
for number, (done, now) in PROGRESS.items():
    draw(done, now, images / f"progress_{number}.png")
    print(f"wrote docs/images/progress_{number}.png")
