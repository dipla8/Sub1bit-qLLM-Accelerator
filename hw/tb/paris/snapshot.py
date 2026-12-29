"""Draws the state of the simulated device just before a token is chosen (called by paris.py)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

INK, SOFT, GRID, BASE, BLUE, ORANGE, PALE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230", "#cce3fd"
GLYPHS = set(font_manager.get_font(font_manager.findfont("DejaVu Sans")).get_charmap())


def show(s, n=18):
    """A token's text in quotes; characters the font does not have as \\u codes."""
    s = "".join(c if ord(c) in GLYPHS else c.encode("unicode_escape").decode() for c in repr(s)[1:-1])
    return "“" + (s if len(s) <= n else s[:n - 1] + "…") + "”"


def _axes(ax, title, note):
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=24)
    ax.text(0, 1, note, transform=ax.transAxes, fontsize=9, color=SOFT, va="bottom", ha="left",
            bbox={"fc": "none", "ec": "none", "pad": 3})
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(colors=SOFT, labelsize=9, length=0)
    ax.set_axisbelow(True)


def draw(info, lens, txt, path):
    top, nl, pick = info["pick"]["cand"][:10], info["nl"], info["pick"]
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(14, 10.4), dpi=130, facecolor="white")
    gs = fig.add_gridspec(3, 2, left=.13, right=.965, top=.845, bottom=.045, hspace=.62, wspace=.24, height_ratios=[1.25, .85, .85])
    p = info["prompt"]
    fig.text(.035, .955, "Next token after " + show(p if len(p) < 60 else "…" + p[-58:], 62), fontsize=17, fontweight="bold", color=INK)
    fig.text(.035, .925, f"Simulated accelerator at clock cycle {pick['cycle']:,} ({pick['cycle'] / info['mhz'] / 1000:.1f} ms at "
             f"{info['mhz']} MHz), one cycle before the choice leaves the lm_head", fontsize=10.5, color=SOFT)

    # ---- candidates
    ax = fig.add_subplot(gs[0, 0])
    pr = [100 * x for x in lens["p"]]
    ax.barh(range(len(top)), pr, height=.62, color=[BLUE] + [PALE] * (len(top) - 1))
    ax.set_yticks(range(len(top)), [f"{show(txt.text(c['id']))}  {c['logit']:.2f}" for c in top])
    ax.invert_yaxis()
    ax.set_xlim(0, max(pr) * 1.15)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    for i, v in enumerate(pr):
        ax.text(v + max(pr) * .012, i, f"{v:.1f}%" if v >= .05 else "<0.1%", va="center", fontsize=9, color=INK)
    _axes(ax, "The 10 best candidates", "number = the hardware's score; bar = probability over the whole vocabulary")
    ax.tick_params(axis="y", labelsize=10, labelcolor=INK)

    # ---- the winner through the layers
    ax = fig.add_subplot(gs[0, 1])
    rk, x = [r[0] for r in lens["rank"]], range(1, nl + 1)
    ax.plot(x, rk, color=BLUE, lw=2, solid_capstyle="round", marker="o", ms=5, mec="white", mew=1)
    ax.set_yscale("log")
    hi = max(max(rk), 10)
    ax.set_ylim(hi * 1.8, .7)
    tk = [t for t in (1, 10, 100, 1000, 10000, 100000) if t <= hi * 1.8]
    ax.set_yticks(tk, [f"{t:,}" for t in tk])
    ax.minorticks_off()
    ax.set_xlim(.4, nl + .6)
    ax.set_xticks([t for t in range(1, nl + 1) if t == 1 or t == nl or (t % 5 == 0 and nl - t > 1)])
    ax.set_xlabel("after layer", fontsize=9, color=SOFT)
    ax.grid(axis="y", color=GRID, lw=.8)
    _axes(ax, f"How {show(txt.text(top[0]['id']))} rises through the layers",
          "its place in the ranking if the lm_head were applied after each layer (1 = best; computed in software)")

    # ---- cycles
    ax = fig.add_subplot(gs[1, :])
    tk = info["tokens"][-10:]
    y = range(len(tk))
    lay, lm = [t["layers"] / 1000 for t in tk], [t["lm"] / 1000 for t in tk]
    ax.barh(y, lay, height=.6, color=BLUE, label=f"{nl} layers")
    ax.barh(y, lm, left=lay, height=.6, color=ORANGE, edgecolor="white", lw=1.5, label="lm_head (scores the vocabulary)")
    ax.set_yticks(y, [show(t["name"][1:-1]) for t in tk])
    ax.invert_yaxis()
    ax.set_xlim(0, max(a + b for a, b in zip(lay, lm)) * 1.09)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}K")
    ax.grid(axis="x", color=GRID, lw=.8)
    for i, (a, b) in enumerate(zip(lay, lm)):
        ax.text(a + b + max(lay) * .01, i, f"{(a + b):,.0f}K", va="center", fontsize=9, color=INK)
    _axes(ax, "Clock cycles spent on each token", "a prompt token only goes through the layers; the first one also waits for the on-chip weights to load")
    ax.tick_params(axis="y", labelsize=10, labelcolor=INK)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False, fontsize=9, labelcolor=SOFT, handlelength=1, handleheight=1)

    # ---- device state
    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")
    ax.set_title("State of the device", loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=24)
    n = info["pos"] + 1
    note = (f"KV cache: {n} of {info['pmax']:,} positions filled in each of the {nl} layers  |  layer engine: idle  |  "
            f"lm_head: all {info['nv']:,} rows scored, {len(pick['cand'])} finalists rescored exactly")
    ax.text(0, 1, note, transform=ax.transAxes, fontsize=9, color=SOFT, va="bottom", bbox={"fc": "none", "ec": "none", "pad": 3})
    mb = lambda w: f"{w * 64 / 1e6:,.1f} MB"  # noqa: E731
    rows = []
    for c, w, k, a, wr in pick["ddr"]:
        b = next((x for x in pick["cand"] if x["ch"] == c), None)
        rows.append([f"DDR channel {c}", mb(w), mb(k), mb(a), mb(wr), f"{100 * (w + k + a + wr) / (.755 * pick['cycle']):.0f}%",
                     f"{show(txt.text(b['id']), 14)}  {b['logit']:.2f}" + ("   ◄ best" if b is top[0] else "") if b else "-"])
    t = ax.table(rows, colLabels=["", "weights read", "KV cache read", "lm_head and tables read", "KV cache written",
                                  "bandwidth used", "best word of the channel"],
                 cellLoc="right", bbox=[0, .02, 1, .92], colWidths=[.13, .12, .12, .18, .13, .12, .2])
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    for (r, c), cell in t.get_celld().items():
        cell.visible_edges = "B"
        cell.set_edgecolor(BASE if r == 0 else GRID)
        cell.get_text().set_color(SOFT if r == 0 else INK)
        if c == 0:
            cell.get_text().set_ha("left")
    ok = "every layer so far is bit-identical to the software model" if info["identical"] else "DIFFERS from the software model"
    fig.text(.035, .9, f"Check: {ok}.  New token {info['n']} of {info['of']}.", fontsize=10.5, color=SOFT)
    fig.savefig(path)
    plt.close(fig)
