#!/usr/bin/env python3
"""Draw the home-page "chip floorplan": one block per chip-design domain, block area proportional
to the number of papers in that domain. Writes the SVG into index.html between the
<!-- floorplan:start --> and <!-- floorplan:end --> markers.

Usage:  python tools/floorplan.py          (edit DOMAINS below, then rerun)
"""
from pathlib import Path

# (id, label, detail, papers): counts from the vault's Statistics note
DOMAINS = [
    ("rtl", "RTL design", "front-end · HLS · debug", 43),
    ("tools", "EDA tools", "assistants · Q&A · scripting", 16),
    ("int", "Integration", "SoC · repo-level · cross-flow", 13),
    ("fv", "Formal", "FV · SVA", 12),
    ("dv", "Verification", "design · security", 11),
    ("be", "Back end", "physical · timing · DRC", 9),
]

# Nets between blocks, following the design flow (spec in, check, feedback, layout, tools).
# Pins and routes are computed from the block positions, so they follow any change in counts.
NETS = [
    ("rtl", "dv"), ("dv", "rtl"), ("rtl", "fv"), ("fv", "rtl"), ("rtl", "be"),
    ("tools", "rtl"), ("rtl", "tools"), ("tools", "be"), ("int", "rtl"), ("int", "dv"), ("fv", "dv"), ("be", "int"),
]
# IO nets: (pad-ring side, block, position along the block's edge 0..1, direction "in" or "out")
IO_NETS = [
    ("top", "rtl", .3, "in"), ("left", "rtl", .45, "in"), ("top", "int", .5, "in"),
    ("right", "be", .5, "out"), ("right", "be", .8, "out"), ("bottom", "tools", .7, "out"),
    ("right", "fv", .4, "in"), ("left", "tools", .5, "in"),
]

W, H = 720, 480            # die size (viewBox)
PAD_D = 24                 # size of the corner cells
CORE = 36                  # core inset from the die edge
GAP = 18                   # routing channel between blocks (room for ~4 tracks)


def split(items, x, y, w, h, out):
    """Recursive bisection treemap: halves by paper count, cut across the longer side."""
    if len(items) == 1:
        out.append((items[0], x, y, w, h))
        return
    tot = sum(i[3] for i in items)
    best, acc = 1, 0
    for k in range(1, len(items)):
        acc += items[k - 1][3]
        if abs(tot / 2 - acc) < abs(tot / 2 - sum(i[3] for i in items[:best])):
            best = k
    a, b = items[:best], items[best:]
    fa = sum(i[3] for i in a) / tot
    if w >= h:
        wa = (w - GAP) * fa
        split(a, x, y, wa, h, out)
        split(b, x + wa + GAP, y, w - wa - GAP, h, out)
    else:
        ha = (h - GAP) * fa
        split(a, x, y, w, ha, out)
        split(b, x, y + ha + GAP, w, h - ha - GAP, out)


def f(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


CLEAR = 3                  # min distance from a wire to a block edge


def route(blocks, start, goal, used):
    """Manhattan A* on a 1px grid through the channels, with a turn penalty and a penalty for
    running on top of earlier wires (so parallel nets take neighbouring tracks)."""
    import heapq
    def free(x, y):
        if not (CORE - 9 <= x <= W - CORE + 9 and CORE - 9 <= y <= H - CORE + 9):
            return False
        for (bx, by, bw, bh) in blocks:
            if bx - CLEAR < x < bx + bw + CLEAR and by - CLEAR < y < by + bh + CLEAR:
                return False
        return True
    DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    sx, sy = start; gx, gy = goal
    h = lambda x, y: abs(x - gx) + abs(y - gy)
    pq = [(h(sx, sy), 0, sx, sy, -1)]
    best = {(sx, sy, -1): 0}
    prev = {}
    while pq:
        _, g, x, y, d = heapq.heappop(pq)
        if (x, y) == (gx, gy):
            path, k = [(x, y)], (x, y, d)
            while k in prev:
                k = prev[k]; path.append(k[:2])
            return path[::-1]
        if g > best.get((x, y, d), 1e18):
            continue
        for nd, (dx, dy) in enumerate(DIRS):
            nx, ny = x + dx, y + dy
            if (nx, ny) != (gx, gy) and not free(nx, ny):
                continue
            c = g + 1 + (12 if d not in (-1, nd) else 0) + used.get((nx, ny), 0)
            k = (nx, ny, nd)
            if c < best.get(k, 1e18):
                best[k] = c; prev[k] = (x, y, d)
                heapq.heappush(pq, (c + h(nx, ny), c, nx, ny, nd))
    raise RuntimeError(f"no route {start} -> {goal}")


def corners(path):
    """Keep only the points where the route turns."""
    out = [path[0]]
    for a, b, c in zip(path, path[1:], path[2:]):
        if (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1]):
            out.append(b)
    out.append(path[-1])
    return out


def side_towards(r, q):
    """Edge of block r that faces block q (by centre offset, normalised by size)."""
    (x, y, w, h), (qx, qy, qw, qh) = r, q
    dx = (qx + qw / 2) - (x + w / 2); dy = (qy + qh / 2) - (y + h / 2)
    if abs(dx) / (w + qw) >= abs(dy) / (h + qh):
        return "right" if dx > 0 else "left"
    return "bottom" if dy > 0 else "top"


def edge_point(r, side, t):
    """Point on block edge `side` at fraction t, plus the point just outside it (in the channel)."""
    x, y, w, h = r
    if side in ("top", "bottom"):
        px = round(x + 8 + (w - 16) * t); py = y if side == "top" else y + h
        return (px, round(py)), (px, round(py - CLEAR - 2 if side == "top" else py + CLEAR + 2))
    py = round(y + 8 + (h - 16) * t); px = x if side == "left" else x + w
    return (round(px), py), (round(px - CLEAR - 2 if side == "left" else px + CLEAR + 2), py)


def svg():
    o = []
    o.append(f'<svg class="diagram die" viewBox="-4 -4 {W + 8} {H + 8}" role="img" '
             f'aria-labelledby="die-t"><title id="die-t">Chip floorplan: papers per chip-design domain. ' +
             ", ".join(f"{d[1]} {d[3]}" for d in DOMAINS) + ".</title>")
    o.append('<defs><pattern id="die-rows" width="6" height="6" patternUnits="userSpaceOnUse">'
             '<path d="M0 .5H6" class="die-row"/></pattern></defs>')
    # die + seal ring
    o.append(f'<rect class="die-edge" x="0" y="0" width="{W}" height="{H}"/>')
    o.append(f'<rect class="die-seal" x="5" y="5" width="{W - 10}" height="{H - 10}"/>')
    # IO pad ring: corner cells + evenly spaced pads with bond pads
    c = PAD_D
    for cx, cy in [(10, 10), (W - 10 - c + 6, 10), (10, H - 10 - c + 6), (W - 10 - c + 6, H - 10 - c + 6)]:
        o.append(f'<rect class="die-corner" x="{f(cx)}" y="{f(cy)}" width="{c - 6}" height="{c - 6}"/>')
    pw, pl, step = 9, 15, 16     # pad width, pad length (depth), pitch
    centres = {}
    def pads(n0, n1, horiz, fixed, inward):
        n = int((n1 - n0) // step)
        off = n0 + ((n1 - n0) - n * step) / 2 + (step - pw) / 2
        side = ("top" if inward > 0 else "bottom") if horiz else ("left" if inward > 0 else "right")
        centres[side] = [off + i * step + pw / 2 for i in range(n)]
        for i in range(n):
            p = off + i * step
            if horiz:
                yy = fixed if inward > 0 else fixed - pl
                o.append(f'<rect class="die-pad" x="{f(p)}" y="{f(yy)}" width="{pw}" height="{pl}"/>')
                by = yy + 3 if inward > 0 else yy + pl - 9
                o.append(f'<rect class="die-bond" x="{f(p + 2)}" y="{f(by)}" width="{pw - 4}" height="6"/>')
            else:
                xx = fixed if inward > 0 else fixed - pl
                o.append(f'<rect class="die-pad" x="{f(xx)}" y="{f(p)}" width="{pl}" height="{pw}"/>')
                bx = xx + 3 if inward > 0 else xx + pl - 9
                o.append(f'<rect class="die-bond" x="{f(bx)}" y="{f(p + 2)}" width="6" height="{pw - 4}"/>')
    pads(10 + c, W - 10 - c, True, 10, 1)
    pads(10 + c, W - 10 - c, True, H - 10, -1)
    pads(10 + c, H - 10 - c, False, 10, 1)
    pads(10 + c, H - 10 - c, False, W - 10, -1)
    # power ring (VDD / VSS) around the core
    for inset in (CORE - 8, CORE - 4.5):
        o.append(f'<rect class="die-power" x="{inset}" y="{inset}" width="{W - 2 * inset}" height="{H - 2 * inset}"/>')
    # blocks
    out = []
    split(DOMAINS, CORE, CORE, W - 2 * CORE, H - 2 * CORE - 12, out)   # 12px strip at the bottom for the die marking
    for (did, label, detail, n), x, y, w, h in out:
        o.append(f'<g class="die-blk" data-domain="{did}">')
        o.append(f'<rect class="die-blk-box" x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}"/>')
        o.append(f'<rect class="die-blk-rows" x="{f(x + 4)}" y="{f(y + 4)}" width="{f(w - 8)}" height="{f(h - 8)}" fill="url(#die-rows)"/>')
        big = 34 if w * h > 40000 else 24
        o.append(f'<text class="die-n" x="{f(x + 12)}" y="{f(y + 12 + big * .8)}" style="font-size:{big}px">{n}</text>')
        o.append(f'<text class="die-name" x="{f(x + 12)}" y="{f(y + 22 + big)}">{label}</text>')
        lines = [detail] if w > 190 else detail.split(" · ")   # narrow blocks: one item per line
        for k, line in enumerate(lines):
            o.append(f'<text class="die-detail" x="{f(x + 12)}" y="{f(y + 37 + big + k * 14)}">{line}</text>')
        o.append('</g>')
    # ---- routing: block-to-block nets through the channels, IO nets straight to the pad ring ----
    rect = {b[0][0]: (b[1], b[2], b[3], b[4]) for b in out}
    obst = list(rect.values())
    ends = {}                                   # (block, side) -> list of (net index, sort key)
    for i, (a, b) in enumerate(NETS):
        for me, other in ((a, b), (b, a)):
            sd = side_towards(rect[me], rect[other])
            r2 = rect[other]
            key = r2[0] + r2[2] / 2 if sd in ("top", "bottom") else r2[1] + r2[3] / 2
            ends.setdefault((me, sd), []).append((i, key, me == a))
    pin = {}                                    # (net index, is_source) -> (edge point, channel point)
    for (blk, sd), lst in ends.items():
        lst.sort(key=lambda e: (e[1], e[0]))
        for k, (i, _, src) in enumerate(lst):
            pin[(i, src)] = edge_point(rect[blk], sd, (k + 1) / (len(lst) + 1))
    used, wires = {}, []
    for i, (a, b) in enumerate(NETS):
        (pa, ca), (pb, cb) = pin[(i, True)], pin[(i, False)]
        path = [pa] + route(obst, ca, cb, used) + [pb]
        for (x, y) in path:                     # keep later nets >= 3px away (separate tracks)
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    used[(x + dx, y + dy)] = used.get((x + dx, y + dy), 0) + (8 if dx == dy == 0 else 4)
        wires.append((f"{a}-{b}", a, b, corners(path)))
    for side, blk, t, direction in IO_NETS:
        x, y, w, h = rect[blk]
        ring = {"top": 10 + pl, "bottom": H - 10 - pl, "left": 10 + pl, "right": W - 10 - pl}[side]
        if side in ("top", "bottom"):
            want = x + w * t
            c = min((c for c in centres[side] if x + 6 < c < x + w - 6), key=lambda c: abs(c - want))
            pts = [(c, ring), (c, y if side == "top" else y + h)]
        else:
            want = y + h * t
            c = min((c for c in centres[side] if y + 6 < c < y + h - 6), key=lambda c: abs(c - want))
            pts = [(ring, c), (x if side == "left" else x + w, c)]
        if direction == "out":
            pts = pts[::-1]
        a, b = (f"io-{side}", blk) if direction == "in" else (blk, f"io-{side}")
        wires.append((f"{a}-{b}", a, b, pts))
    o.append('<g class="die-wires">')
    for wid, a, b, pts in wires:
        d = "M" + " L".join(f"{f(px)} {f(py)}" for px, py in pts)
        o.append(f'<path class="die-wire" id="w-{wid}" data-from="{a}" data-to="{b}" d="{d}"/>')
    o.append('</g><g class="die-pins">')
    for wid, a, b, pts in wires:
        for (px, py), blk in ((pts[0], a), (pts[-1], b)):
            if not blk.startswith("io"):
                o.append(f'<rect class="die-pin" data-blk="{blk}" x="{f(px - 2)}" y="{f(py - 2)}" width="4" height="4"/>')
    o.append('</g>')
    # die marking, like the text etched in a real die corner
    tot = sum(d[3] for d in DOMAINS)
    o.append(f'<text class="die-mark" x="{W - CORE - 4}" y="{H - CORE + 4}" text-anchor="end">'
             f'AGENTIC-AI-CD · {tot} PAPERS · REV 2026</text>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    page = Path(__file__).resolve().parent.parent / "index.html"
    s = page.read_text(encoding="utf-8")
    a, b = "<!-- floorplan:start -->", "<!-- floorplan:end -->"
    i, j = s.index(a) + len(a), s.index(b)
    page.write_text(s[:i] + "\n" + svg() + "\n" + s[j:], encoding="utf-8")
    print("floorplan written:", ", ".join(f"{d[1]} {d[3]}" for d in DOMAINS))


if __name__ == "__main__":
    main()
