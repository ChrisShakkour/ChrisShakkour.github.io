# ChrisShakkour.github.io

Personal research site: agentic AI for chip design. Live at https://chrisshakkour.github.io

Design: black & white, typeset like a technical paper. Diagrams are the main visual
element and are drawn in with anime.js as they scroll into view.

## Structure

```
index.html               home (about): intro + photo slot, research map (KB graph preview), timeline, bios
projects/index.html      project list
about/index.html         redirect to the home page (keeps old links working)
assets/js/timeline.js    to-scale industry/academia timeline (entries use data-start / data-end)
assets/js/agent-demo.js  home "agent" demo: prompt typed in, code streamed back (text lives in index.html)
assets/js/floorplan.js   signals firing on the home chip floorplan
tools/floorplan.py       draws the floorplan SVG into index.html (papers per domain, routed nets); edit counts there
projects/example.html    template for a paper-style project write-up (copy per project)
assets/css/site.css      the whole design system (tokens, layout, figures, tables, print)
assets/css/styles.css    alternative visual styles (Blueprint, Silicon, Distill)
assets/js/boot.js        sets style + light/dark before first paint, loads style fonts
assets/js/main.js        style switcher, theme toggle, scroll reveals, nav highlighting, reading progress,
                         footer view count (GoatCounter: chrisshakkour.goatcounter.com)
assets/js/diagrams.js    anime.js diagram choreography + knowledge-graph preview
assets/favicon.svg       chip icon
.nojekyll                serve files as-is (no Jekyll build)
```

## Drawing diagrams

Every figure is inline SVG using one shared vocabulary:

| Class / attribute        | Meaning                                         |
|--------------------------|-------------------------------------------------|
| `box`, `box s1`, `box s2` | block: white / light-gray / mid-gray fill       |
| `wire`, `wire dashed`    | connection: primary / secondary flow            |
| `dot`                    | junction                                        |
| `text`, `text.mono`      | serif label / monospace annotation              |
| `d-stroke`               | animated: drawn in                              |
| `d-fade`                 | animated: fades in                              |
| `data-step="N"`          | animation order; same N = together              |
| `<svg data-draw>`        | enable choreography for this figure             |
| `<circle class="pulse" data-along="#path">` | token that travels a path after drawing |

Colors come from CSS variables, so every diagram works in light and dark mode
automatically. Tables are numbered automatically; figures are not.

Motion respects `prefers-reduced-motion`, and every figure renders complete without JavaScript.

## Visual styles

The site uses the **Distill** style, with Inter for all text (JetBrains Mono only in code
blocks). It is fixed in `boot.js` (`DEFAULT`), and the style switcher is hidden. The other
styles below are kept in `styles.css`: to offer them again, set `list: STYLES` in `boot.js`.

| Style | Feel |
|---|---|
| `paper` (default) | black & white technical paper |
| `blueprint` | engineering drawing: Plex type, line grid, title block, accent wiring |
| `silicon` | die shot in ivory and luxury gold (onyx in dark mode), homepage floorplan |
| `distill` | research article: Inter UI, colour encodes agent roles |

Diagram boxes can carry `role-a` (agent/planner), `role-b` (generation), `role-c`
(verification) or `role-d` (debug/feedback). Paper ignores them; Distill colours them.
To settle on one style: set it as the default in `boot.js`, or delete the others
from `styles.css` and the list in `boot.js`, and remove the `<select class="style-select">`.

## Preview locally

```
python -m http.server 8000
```

Then visit http://localhost:8000. Opening `index.html` directly also works.

## Publish

```
git add . && git commit -m "Update site" && git push
```

## Knowledge base (Obsidian-style graph)

`/kb` is a graph view of an Obsidian vault: physics layout, drag nodes, scroll to zoom,
hover to highlight neighbours, click to open a note (with backlinks and a local graph),
search (`Ctrl+K`, also matches `#tags`), and a **Forces** panel like Obsidian's.
The site currently shows the **graph only** of the private vault
`Agentic-Ai-For-Chip-Design` (titles and links, no note text). Rebuild it after changing the vault:

```
python tools/build_kb.py ../Agentic-Ai-For-Chip-Design --graph-only --exclude README.md
```

`--graph-only` writes each note's title and the links between notes, nothing else: no note
text, tags, frontmatter, folder names, file paths or attachments. Add `graph: false` to a
note's frontmatter (or `--exclude <folder>`) to leave it out entirely.
Node colours follow the vault's Obsidian colour groups (`tag:#…` queries in
`.obsidian/graph.json`); only a group number and its colour are published, not the tag.
Paper notes (`type: paper`) also publish their `link:` URL (https only), shown as
"Read the paper" in the note pane. Notes with no links are hidden by default (Forces → Show orphans). Check the titles
before pushing: a title is public even when the note is not.

To publish full notes instead:

1. In Obsidian, add `publish: true` to the frontmatter of each note you want public.
2. Build:
   ```
   python tools/build_kb.py "C:/path/to/your/vault"
   ```
3. Commit and push `kb/data.js`.

Privacy: only `publish: true` notes are included. Links to unpublished notes become
plain text, so they create no node or edge, and their contents never leave your machine.
Note that the repo is public: anything in `kb/data.js` is readable on GitHub.

`tools/sample-vault/` holds placeholder notes for trying out the full-note mode.

Files: `kb/index.html` (page), `kb/data.js` (generated), `assets/js/kb-graph.js`
(graph engine), `assets/js/kb.js` (note pane, search, routing), `tools/build_kb.py`.

## To do

- Replace placeholders (name, abstract, projects, publications, links).
- Publish real notes from a vault and delete `tools/sample-vault/`.
