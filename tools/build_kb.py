#!/usr/bin/env python3
"""Build the website knowledge base from an Obsidian vault.

Only notes whose frontmatter says `publish: true` are included. Links pointing at
unpublished notes become plain text, so private notes never appear in the graph
and their contents never leave your machine.

Usage:
    python tools/build_kb.py <vault_dir> [--out kb/data.js]
    python tools/build_kb.py <vault_dir> --graph-only [--exclude FOLDER ...]

--graph-only publishes the shape of a private vault and nothing else: every note's
title and the links between notes. No note text, tags, frontmatter, folder names,
file paths or attachments are written. Notes with `graph: false` in their
frontmatter, and anything under an --exclude folder, are left out entirely
(links to them are dropped too).

Supports: [[Note]], [[Note|alias]], [[Note#Heading]], ![[Note]] embeds (as links),
aliases: in frontmatter, tags (frontmatter + inline #tags), ==highlights==, %%comments%%.
"""
import argparse
import datetime
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote

SKIP_DIRS = {".obsidian", ".trash", ".git", "node_modules"}
FM_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)
LINK_RE = re.compile(r"(!?)\[\[([^\[\]\n]+?)\]\]")
COMMENT_RE = re.compile(r"%%.*?%%", re.S)
HILITE_RE = re.compile(r"==(?=\S)(.+?)(?<=\S)==")
CODE_RE = re.compile(r"(```.*?```|~~~.*?~~~|`[^`\n]*`)", re.S)
TAG_RE = re.compile(r"(?<![\w/#&])#([A-Za-z][\w/-]*)")
FILE_EMBED_RE = re.compile(r"\.(png|jpe?g|gif|svg|webp|bmp|pdf|mp4|webm|mp3|wav|canvas|excalidraw)$", re.I)


def parse_frontmatter(text):
    """Minimal YAML subset: `key: value`, `key: [a, b]`, and `key:` followed by `- item` lines."""
    m = FM_RE.match(text)
    if not m:
        return {}, text
    meta, key = {}, None
    for line in m.group(1).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        item = re.match(r"\s*-\s+(.*)", line)
        if item and key is not None:
            if not isinstance(meta.get(key), list):
                meta[key] = []
            meta[key].append(item.group(1).strip().strip("'\""))
            continue
        kv = re.match(r"([A-Za-z0-9_-]+)\s*:\s*(.*)", line)
        if kv:
            key, val = kv.group(1).lower(), kv.group(2).strip()
            if val.startswith("[") and val.endswith("]"):
                meta[key] = [v.strip().strip("'\"") for v in val[1:-1].split(",") if v.strip()]
            elif val == "":
                meta[key] = []
            else:
                meta[key] = val.strip("'\"")
    return meta, text[m.end():]


def truthy(v):
    return str(v).strip().lower() in {"true", "yes", "1"}


def as_list(v):
    if isinstance(v, list):
        return v
    return [v] if v else []


def build_graph_only(vault, out, exclude):
    """Titles + links only. Note text is read locally to find [[links]] and is never written."""
    excl = [Path(e.strip("/\\")).parts for e in exclude]
    notes = {}
    for p in sorted(vault.rglob("*.md")):
        rel = p.relative_to(vault).parts
        if any(part in SKIP_DIRS for part in rel):
            continue
        if any(rel[:len(e)] == e for e in excl):
            continue
        meta, body = parse_frontmatter(p.read_text(encoding="utf-8", errors="replace"))
        if str(meta.get("graph", "")).strip().lower() in {"false", "no", "0"}:
            continue
        nid = p.stem
        if nid in notes:
            print(f"warning: duplicate note name '{nid}'; keeping the first", file=sys.stderr)
            continue
        notes[nid] = {"meta": meta, "body": body}

    resolve = {}
    for nid, n in notes.items():
        resolve.setdefault(nid.lower(), nid)
        for a in as_list(n["meta"].get("aliases") or n["meta"].get("alias")):
            resolve.setdefault(str(a).lower(), nid)

    links = set()
    for nid, n in notes.items():
        text = CODE_RE.sub("", COMMENT_RE.sub("", n["body"]))
        for m in LINK_RE.finditer(text):
            name = m.group(2).partition("|")[0].partition("#")[0].strip().split("/")[-1]
            if name.lower().endswith(".md"):
                name = name[:-3]
            tid = resolve.get(name.lower())
            if tid and tid != nid:
                links.add(tuple(sorted((nid, tid))))  # undirected: link direction is not published

    # Short canvas label from the file name ("ChipNeMo – Domain-Adapted …" -> "ChipNeMo");
    # names that would collide keep the start of their subtitle so they stay distinct.
    short = {nid: nid.split(" – ", 1)[0] if " – " in nid and str(n["meta"].get("type", "")).strip('"') == "paper" else nid
             for nid, n in notes.items()}
    count = {}
    for v in short.values():
        count[v] = count.get(v, 0) + 1
    for nid, v in short.items():
        if count[v] > 1 and " – " in nid:
            words = nid.split(" – ", 1)[1].split()
            short[nid] = v + " – " + " ".join(words[:4]) + ("…" if len(words) > 4 else "")
    # Colour groups from the vault's Obsidian graph settings ("tag:#pillar-a" -> colour).
    # Only a group number and the colour are published, never the tag names.
    groups = []
    try:
        cfg = json.loads((vault / ".obsidian" / "graph.json").read_text(encoding="utf-8"))
        for g in cfg.get("colorGroups", []):
            m = re.fullmatch(r"\s*tag:#?([\w/-]+)\s*", g.get("query", ""))
            if m:
                groups.append((m.group(1).lower(), "#%06x" % int(g["color"]["rgb"])))
    except (OSError, ValueError, KeyError, TypeError):
        pass

    def group_of(n):
        tags = {str(t).lstrip("#").lower() for t in as_list(n["meta"].get("tags"))}
        tags |= {t.lower() for t in TAG_RE.findall(CODE_RE.sub("", COMMENT_RE.sub("", n["body"])))}
        for i, (tag, _) in enumerate(groups):   # first matching group wins, as in Obsidian
            if tag in tags or any(t.startswith(tag + "/") for t in tags):
                return i
        return None

    nodes = []
    for nid, n in notes.items():
        node = {"id": nid, "title": str(n["meta"].get("title") or nid), "label": short[nid], "tags": []}
        g = group_of(n)
        if g is not None:
            node["g"] = g
        # Paper notes: publish the paper's own public link (frontmatter `link:`), nothing else.
        link = str(n["meta"].get("link", "")).strip()
        if str(n["meta"].get("type", "")).strip('"') == "paper" and re.fullmatch(r"https://[^\s\"'<>]+", link):
            node["url"] = link
        nodes.append(node)
    data = {
        "generated": datetime.date.today().isoformat(),
        "graphOnly": True,
        "colors": [c for _, c in groups],
        "nodes": nodes,
        "links": [{"source": a, "target": b} for a, b in sorted(links)],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "// Generated by tools/build_kb.py --graph-only. Titles and links only. Do not edit by hand.\n"
        "window.KB = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"graph only: {len(nodes)} titles, {len(links)} links -> {out} (no note text written)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vault", help="path to the Obsidian vault folder")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "kb" / "data.js"))
    ap.add_argument("--graph-only", action="store_true",
                    help="publish only note titles and links (no note text), for a private vault")
    ap.add_argument("--exclude", action="append", default=[], metavar="FOLDER",
                    help="with --graph-only: leave out notes under this vault folder (repeatable)")
    args = ap.parse_args()

    vault = Path(args.vault).expanduser().resolve()
    if not vault.is_dir():
        sys.exit(f"Not a directory: {vault}")
    if args.graph_only:
        return build_graph_only(vault, Path(args.out), args.exclude)

    # 1. Collect published notes
    notes, private = {}, 0
    for p in sorted(vault.rglob("*.md")):
        if any(part in SKIP_DIRS for part in p.relative_to(vault).parts):
            continue
        meta, body = parse_frontmatter(p.read_text(encoding="utf-8", errors="replace"))
        if not truthy(meta.get("publish", "")):
            private += 1
            continue
        nid = p.stem
        if nid in notes:
            print(f"warning: duplicate note name '{nid}' ({p}); keeping the first", file=sys.stderr)
            continue
        notes[nid] = {"meta": meta, "body": body}

    # 2. Link resolution table (case-insensitive names + aliases), published notes only
    resolve = {}
    for nid, n in notes.items():
        resolve.setdefault(nid.lower(), nid)
        for a in as_list(n["meta"].get("aliases") or n["meta"].get("alias")):
            resolve.setdefault(str(a).lower(), nid)

    # 3. Rewrite bodies, collect links + tags
    links, nodes, out_notes = set(), [], {}
    stats = {"dropped": 0, "files": 0}

    for nid, n in notes.items():
        tags = {str(t).lstrip("#") for t in as_list(n["meta"].get("tags"))}

        def render_link(m):
            embed, inner = m.group(1), m.group(2)
            target, _, alias = inner.partition("|")
            name, _, heading = target.partition("#")
            name = name.strip().split("/")[-1]
            if name.lower().endswith(".md"):
                name = name[:-3]
            heading = heading.lstrip("^").strip()
            label = (alias.strip() or (f"{name} › {heading}" if name and heading else name or heading))
            if embed and FILE_EMBED_RE.search(name):
                stats["files"] += 1
                return "*(embedded file not published)*"
            tid = resolve.get(name.lower()) if name else nid
            if tid is None:
                stats["dropped"] += 1
                return label  # unpublished or missing: plain text, no node, no edge
            if tid != nid:
                links.add((nid, tid))
            return f"[{label}](#n={quote(tid, safe='')})"

        body = COMMENT_RE.sub("", n["body"])
        parts = CODE_RE.split(body)  # odd indices are code: leave untouched
        for i in range(0, len(parts), 2):
            seg = parts[i]
            tags.update(TAG_RE.findall(seg))
            seg = LINK_RE.sub(render_link, seg)
            seg = HILITE_RE.sub(r"<mark>\1</mark>", seg)
            parts[i] = seg

        out_notes[nid] = "".join(parts).strip() + "\n"
        nodes.append({"id": nid, "title": str(n["meta"].get("title") or nid), "tags": sorted(t for t in tags if t)})

    data = {
        "generated": datetime.date.today().isoformat(),
        "nodes": nodes,
        "links": [{"source": a, "target": b} for a, b in sorted(links)],
        "notes": out_notes,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "// Generated by tools/build_kb.py. Do not edit by hand.\n"
        "window.KB = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"published {len(nodes)} notes, {len(links)} links -> {out}")
    print(f"skipped {private} unpublished notes; {stats['dropped']} links to them became plain text"
          + (f"; {stats['files']} file embeds omitted" if stats["files"] else ""))


if __name__ == "__main__":
    main()
