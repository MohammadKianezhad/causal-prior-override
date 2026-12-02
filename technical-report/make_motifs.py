"""Render small, clean schematic DAGs for each causal motif (for the design table).
Output: report/figures/motif_<name>.png   (transparent, tight)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OBS = "#2C5F8A"     # observed node fill
TXT = "white"
UNOBS_EC = "#8A94A6"  # unobserved (dashed) node edge

# name -> (positions {node:(x,y)}, edges [(src,dst)], unobserved set)
MOTIFS = {
    "chain":      ({"X": (0, 0), "M": (1, 0), "Y": (2, 0)},
                   [("X", "M"), ("M", "Y")], set()),
    "fork":       ({"Z": (1, 1), "X": (0, 0), "Y": (2, 0)},
                   [("Z", "X"), ("Z", "Y")], set()),
    "collider":   ({"X": (0, 1), "Y": (2, 1), "Z": (1, 0)},
                   [("X", "Z"), ("Y", "Z")], set()),
    "confounder": ({"Z": (1, 1), "X": (0, 0), "Y": (2, 0)},
                   [("Z", "X"), ("Z", "Y"), ("X", "Y")], set()),
    "mediator":   ({"X": (0, 0), "M": (1, 1), "Y": (2, 0)},
                   [("X", "M"), ("M", "Y"), ("X", "Y")], set()),
    "instrumental_variable": ({"Z": (0, 0), "X": (1, 0), "Y": (2, 0), "U": (1.5, 1)},
                   [("Z", "X"), ("X", "Y"), ("U", "X"), ("U", "Y")], {"U"}),
    "front_door": ({"X": (0, 0), "M": (1, 0), "Y": (2, 0), "U": (1, 1)},
                   [("X", "M"), ("M", "Y"), ("U", "X"), ("U", "Y")], {"U"}),
    "m_bias":     ({"U1": (0, 1), "U2": (2, 1), "X": (0, 0), "M": (1, 0), "Y": (2, 0)},
                   [("U1", "X"), ("U1", "M"), ("U2", "M"), ("U2", "Y")], {"U1", "U2"}),
    "diamond":    ({"X": (0, 0.5), "A": (1, 1), "B": (1, 0), "Y": (2, 0.5)},
                   [("X", "A"), ("X", "B"), ("A", "Y"), ("B", "Y")], set()),
}

R = 0.30  # node radius (data units)


def render(name, pos, edges, unobs):
    fig, ax = plt.subplots(figsize=(1.9, 1.35))
    for src, dst in edges:
        ax.annotate("", xy=pos[dst], xytext=pos[src],
                    arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.6,
                                    shrinkA=13, shrinkB=13,
                                    connectionstyle="arc3,rad=0"))
    for node, (x, y) in pos.items():
        if node in unobs:
            c = plt.Circle((x, y), R, facecolor="white", edgecolor=UNOBS_EC,
                           lw=1.6, ls=(0, (3, 2)), zorder=3)
            tc = UNOBS_EC
        else:
            c = plt.Circle((x, y), R, facecolor=OBS, edgecolor="none", zorder=3)
            tc = TXT
        ax.add_patch(c)
        ax.text(x, y, node, ha="center", va="center", color=tc,
                fontsize=11, fontweight="bold", zorder=4)
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.5, max(xs) + 0.5)
    ax.set_ylim(min(ys) - 0.5, max(ys) + 0.5)
    ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(f"figures/motif_{name}.png", dpi=200, transparent=True,
                bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    for name, (pos, edges, unobs) in MOTIFS.items():
        render(name, pos, edges, unobs)
    print("rendered", len(MOTIFS), "motif schematics to figures/")
