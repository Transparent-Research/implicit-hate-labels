"""The worked figure, drawn (NEXT.md "Reading the residuals", item 4): one comment through the joint model, as SVG.

Reads the numbers experiments/one_graph_figure.py writes (results/exp5/one_graph_figure*.json; no text) and draws, for
each, three panels on one page:

  1. the graph, drawn once: every own edge (relation -> inventory node; carriage, valence, target type) with the
     pool's weight w(h_e) as a bar to the left (against the vote) or right (toward it);
  2. two readers of it: for rater A and rater B the utility built up as a waterfall from zero: the dimensions' term
     a.x (shared), each edge's term w(h_e) exp(z_j M h_e) (the pool weight after the rater's scaling), the rater's
     axis term z_j . N x_i, the threshold b_j; the sum u_ij against the cutpoint at zero, with the model's P(yes), the
     integrated draw, and the observed vote, so the disagreement is placed on an edge, on the axis or on the threshold;
  3. many readers: the comment's raters in fifths by threshold and by axis position, the model's P(yes) against the
     observed yes share in each fifth (omitted when the comment has fewer than ten raters; the raters are listed).

Static SVG for the reports (report/figures/); light and dark through a prefers-color-scheme block; positive terms
(toward the vote) in the palette's red, negative in its blue, shared terms in gray; text in ink tokens. No comment
text anywhere.

    uv run python experiments/draw_figure.py                      -> report/figures/one_graph_figure_{mhs,wt_attack,miss}.svg
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "report" / "figures"
INPUTS = {"mhs": ROOT / "results" / "exp5" / "one_graph_figure.json",
          "wt_attack": ROOT / "results" / "exp5" / "one_graph_figure_wt_attack.json",
          "miss": ROOT / "results" / "exp5" / "one_graph_figure_miss.json"}
TITLES = {"mhs": "Measuring Hate Speech, a linking comment: 547 of 786 raters say hate",
          "wt_attack": "Wikipedia Talk attack, a divided comment: 17 of 30 workers say attack, two with 100+ ratings shown",
          "miss": "Measuring Hate Speech, a residual-list miss: a slur in a friendly post, 3 of 3 raters say hate"}
CORPUS_LABEL = {"mhs": "MHS", "wikitalk_attack": "Wikipedia Talk attack", "wikitalk_toxicity": "Wikipedia Talk toxicity"}

W = 960
FONT = "system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"
STYLE = """
  .viz { font-family: %s; font-size: 12px; }
  .surface { fill: #fcfcfb; }
  .t1 { fill: #0b0b0b; } .t2 { fill: #52514e; } .t3 { fill: #898781; }
  .title { font-size: 15px; font-weight: 600; }
  .h { font-size: 12px; font-weight: 600; letter-spacing: 0.02em; }
  .num { font-variant-numeric: tabular-nums; }
  .pos { fill: #e34948; } .neg { fill: #2a78d6; } .shared { fill: #a8a69e; }
  .axis { stroke: #c3c2b7; stroke-width: 1; } .cut { stroke: #52514e; stroke-width: 1.5; }
  .ring { stroke: #fcfcfb; stroke-width: 2; }
  .obs { fill: #0b0b0b; } .pred { fill: none; stroke: #0b0b0b; stroke-width: 2; }
  .link { stroke: #c3c2b7; stroke-width: 1; }
  @media (prefers-color-scheme: dark) {
    .surface { fill: #1a1a19; }
    .t1 { fill: #f0efec; } .t2 { fill: #c3c2b7; } .t3 { fill: #898781; }
    .pos { fill: #e66767; } .neg { fill: #3987e5; } .shared { fill: #6b6a64; }
    .axis { stroke: #383835; } .cut { stroke: #c3c2b7; } .ring { stroke: #1a1a19; }
    .obs { fill: #f0efec; } .pred { stroke: #f0efec; } .link { stroke: #383835; }
  }
""" % FONT


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def short(s, n):
    s = str(s)
    return s if len(s) <= n else s[: n - 1].rstrip() + "..."


def fmt(v):
    return f"{v:+.2f}"


class Canvas:
    def __init__(self):
        self.parts = []

    def text(self, x, y, s, cls="t1", anchor="start", extra=""):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}" {extra}>{esc(s)}</text>')

    def rect(self, x, y, w, h, cls, rx=0):
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}"/>')

    def line(self, x1, y1, x2, y2, cls):
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"/>')

    def circle(self, x, y, r, cls):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}"/>')


def bar(c, x0, scale, y, h, v, cls):
    """A horizontal bar from x0 for value v (left when negative), 2px gap kept by the caller's row spacing."""
    w = abs(v) * scale
    x = x0 if v >= 0 else x0 - w
    if w < 1.5:
        c.rect(x0 - 0.75, y, 1.5, h, cls)
    else:
        c.rect(x, y, w, h, cls, rx=2)


def panel_graph(c, fig, y):
    """Panel 1: the edges and the pool's weight."""
    edges = fig["edges"]
    c.text(24, y, "1. The graph, drawn once", "t1 h")
    c.text(24, y + 16, "each own edge: relation -> inventory node; carriage; valence; target type. Bar: the pool's weight w(h), toward the vote (right) or against it (left).", "t2")
    y += 36
    x_bar0 = 790
    ax = fig["a_x"]
    biggest = max([abs(e["w"]) for e in edges] + [abs(ax), 0.3])
    scale = 110 / biggest
    row_h = 22
    c.line(x_bar0, y - 6, x_bar0, y + row_h * (len(edges) + 1), "axis")
    for e in edges:
        c.text(24, y + 11, short(f'{e["relation"]} -> {e["node"]}', 66), "t1")
        c.text(445, y + 11, short(f'{e["carriage"]}; {e["valence"]}; {e["target_type"].replace("_", " ")}', 42), "t3")
        bar(c, x_bar0, scale, y, 12, e["w"], "pos" if e["w"] >= 0 else "neg")
        c.text(x_bar0 + 120, y + 11, fmt(e["w"]), "t2 num")
        y += row_h
    c.text(24, y + 11, "the dimensions, read by the pool: a . x (no edge; shared by every rater)", "t1")
    bar(c, x_bar0, scale, y, 12, ax, "shared")
    c.text(x_bar0 + 120, y + 11, fmt(ax), "t2 num")
    y += row_h
    c.text(24, y + 11, f'unexplained draw per comment, sd {fig["s"]:.2f}; population P(yes) {fig["population_p_yes"]:.2f}; observed yes share {fig["observed_yes_share"]:.2f} of {fig["m"]}', "t2")
    return y + row_h + 10


LABEL_W = 215   # the label column of a waterfall; bars live to its right


def waterfall(c, fig, rater, x0, y, width, scale, zero_off, label):
    """One rater's utility built from zero: a.x, each edge term, the axis term, the threshold; the sum against the
    cutpoint. zero_off is the cutpoint's offset into the bar region, shared by the two raters so the columns compare."""
    edges = fig["edges"]
    key = "term_A" if label == "A" else "term_B"
    steps = [("dimensions a . x", fig["a_x"], "shared")]
    for e in edges:
        steps.append((short(f'{e["relation"]} -> {e["node"]}', 34), e[key], "pos" if e[key] >= 0 else "neg"))
    steps.append(("axis term z . N x", rater["zNx"], "pos" if rater["zNx"] >= 0 else "neg"))
    steps.append(("threshold b", rater["b"], "pos" if rater["b"] >= 0 else "neg"))
    zero_x = x0 + LABEL_W + zero_off
    row_h = 20
    top = y
    c.line(zero_x, top - 4, zero_x, top + row_h * (len(steps) + 1) + 4, "cut")
    run = 0.0
    for name, v, cls in steps:
        c.text(x0, y + 10, name, "t2")
        x_start = zero_x + run * scale
        w = abs(v) * scale
        x = x_start if v >= 0 else x_start - w
        if w < 1.5:
            c.rect(x_start - 0.75, y, 1.5, 11, cls)
        else:
            c.rect(x, y, w, 11, cls, rx=2)
        run += v
        y += row_h
    u = rater["u"]
    c.text(x0, y + 10, f"utility u = {fmt(u)}, against the cutpoint 0", "t1")
    c.line(zero_x + min(0, u) * scale, y + 5.5, zero_x + max(0, u) * scale, y + 5.5, "link")
    c.circle(zero_x + u * scale, y + 5.5, 5, "obs ring")
    y += row_h + 4
    vote = "yes" if rater["vote"] else "no"
    c.text(x0, y + 10, f'P(yes) {rater["p_yes"]:.2f} with the draw integrated; voted {vote}', "t1")
    return y + row_h


def panel_readers(c, fig, y):
    c.text(24, y, "2. Two readers of it", "t1 h")
    c.text(24, y + 16, "the same edges, each term w(h) exp(z M h) after the rater's scaling; then the rater's axis term and threshold. The sum is the utility; the cutpoint is zero.", "t2")
    y += 36
    A, B = fig["rater_A"], fig["rater_B"]
    # the running sum must fit either side of the cutpoint
    def extent(r, key):
        run, lo, hi = 0.0, 0.0, 0.0
        for v in [fig["a_x"]] + [e[key] for e in fig["edges"]] + [r["zNx"], r["b"]]:
            run += v
            lo, hi = min(lo, run), max(hi, run)
        return lo, hi
    lo = min(extent(A, "term_A")[0], extent(B, "term_B")[0], -0.3)
    hi = max(extent(A, "term_A")[1], extent(B, "term_B")[1], 0.3)
    col_w = 440
    bar_w = col_w - LABEL_W - 8
    scale = bar_w / (hi - lo)
    zero_off = -lo * scale
    for label, r, x0 in (("A", A, 24), ("B", B, 24 + col_w + 32)):
        desc = r.get("ideology", "")
        c.text(x0, y + 10, f'Rater {label}: {short(desc, 40)}', "t1 h")
        c.text(x0, y + 26, f'{r["n_train_ratings"]} training ratings, yes rate {r["train_yes_rate"]:.2f}', "t2")
        c.text(x0, y + 40, f'axis z {r["z"]:+.2f} (percentile {fig["z_percentile_" + label]:.2f}); threshold b {r["b"]:+.2f} (percentile {fig["b_percentile_" + label]:.2f})', "t2")
    y += 54
    y_end = max(waterfall(c, fig, A, 24, y, col_w, scale, zero_off, "A"), waterfall(c, fig, B, 24 + col_w + 32, y, col_w, scale, zero_off, "B"))
    return y_end + 12


def panel_many(c, fig, y):
    c.text(24, y, "3. Many readers of the one graph", "t1 h")
    y += 16
    if fig["m"] < 10:
        c.text(24, y, "fewer than ten raters: one row per rater, the model's P(yes) (open ring) against the vote (filled; yes at 1, no at 0)", "t2")
        y += 22
        x0, w = 430, 300
        for t in (0, 0.5, 1):
            c.text(x0 + w * t, y - 2, f"{t:.1f}", "t3 num", anchor="middle")
        for r in sorted(fig["all_raters"], key=lambda r: -r["p_yes"]):
            c.text(24, y + 12, f'rater with {r["n_train"]} training ratings; axis z {r["z"]:+.2f}, threshold b {r["b"]:+.2f}', "t2")
            c.line(x0, y + 8, x0 + w, y + 8, "axis")
            c.line(x0 + w * r["p_yes"], y + 8, x0 + w * (1 if r["vote"] else 0), y + 8, "link")
            c.circle(x0 + w * r["p_yes"], y + 8, 5, "pred")
            c.circle(x0 + w * (1 if r["vote"] else 0), y + 8, 4, "obs ring")
            c.text(x0 + w + 12, y + 12, f'P(yes) {r["p_yes"]:.2f}, voted {"yes" if r["vote"] else "no"}', "t2")
            y += 22
        return y + 10
    c.text(24, y, "the comment's raters in fifths by threshold (left) and by axis position (right): the model's mean P(yes) (open ring) and the observed yes share (filled) in each fifth", "t2")
    y += 20
    for col, x0, name in (("b", 24, "by threshold b, fifths from strict to lenient"), ("z", 24 + 440 + 32, "by axis position z, fifths from low to high")):
        bins = fig["bins"][col]
        c.text(x0, y + 10, name, "t1")
        plot_x, plot_w, plot_y, plot_h = x0 + 36, 360, y + 22, 90
        c.line(plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h, "axis")
        for t in (0, 0.5, 1):
            yy = plot_y + plot_h * (1 - t)
            c.line(plot_x - 4, yy, plot_x, yy, "axis")
            c.text(plot_x - 8, yy + 4, f"{t:.1f}", "t3 num", anchor="end")
        n = len(bins)
        for i, b in enumerate(bins):
            xx = plot_x + plot_w * (i + 0.5) / n
            yp = plot_y + plot_h * (1 - b["p_pred"]); yo = plot_y + plot_h * (1 - b["yes_obs"])
            c.line(xx, yp, xx, yo, "link")
            c.circle(xx, yp, 5, "pred")
            c.circle(xx, yo, 4, "obs ring")
            c.text(xx, plot_y + plot_h + 14, f'{b[col + "_mean"]:+.2f}', "t3 num", anchor="middle")
            c.text(xx, plot_y + plot_h + 26, f'n {b["n"]}', "t3 num", anchor="middle")
    return y + 150


def draw(fig, title):
    c = Canvas()
    y = 30
    c.text(24, y, title, "t1 title")
    corpus = CORPUS_LABEL.get(fig.get("corpus", "mhs"), fig.get("corpus", "mhs"))
    c.text(24, y + 18, f'{corpus}, comment {fig["comment"]}, held out on seed {fig["seed"]}; model {fig["config"]}.', "t2")
    c.text(24, y + 32, "Terms in utility units; red toward the vote, blue against, gray shared by all raters.", "t2")
    y += 58
    y = panel_graph(c, fig, y)
    y = panel_readers(c, fig, y)
    y = panel_many(c, fig, y)
    legend_y = y + 6
    c.rect(24, legend_y, 12, 12, "pos", rx=2); c.text(42, legend_y + 10, "toward the vote", "t2")
    c.rect(150, legend_y, 12, 12, "neg", rx=2); c.text(168, legend_y + 10, "against the vote", "t2")
    c.rect(280, legend_y, 12, 12, "shared", rx=2); c.text(298, legend_y + 10, "shared by every rater (the dimensions)", "t2")
    c.circle(548, legend_y + 6, 5, "pred"); c.text(560, legend_y + 10, "model P(yes)", "t2")
    c.circle(660, legend_y + 6, 4, "obs ring"); c.text(672, legend_y + 10, "observed", "t2")
    height = legend_y + 30
    body = "\n".join(c.parts)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" '
            f'aria-label="{esc(title)}">\n<style>{STYLE}</style>\n<rect width="{W}" height="{height}" class="surface"/>\n'
            f'<g class="viz">\n{body}\n</g>\n</svg>\n')


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(INPUTS)
    for name in names:
        path = INPUTS[name]
        if not path.exists():
            print(f"{path} missing; skipped"); continue
        fig = json.loads(path.read_text())
        svg = draw(fig, TITLES[name])
        out = FIGURES / f"one_graph_figure_{name}.svg"
        out.write_text(svg)
        print(f"wrote {out} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
