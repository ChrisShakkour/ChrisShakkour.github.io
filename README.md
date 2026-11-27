# ChrisShakkour.github.io

Personal research site: agentic AI for chip design. Live at https://chrisshakkour.github.io

Design: black & white, typeset like a technical paper. Diagrams are the main visual
element and are drawn in with anime.js as they scroll into view.

## Structure

```
index.html               home: front matter, Figure 1, work, publications, KB, about, contact
projects/example.html    template for a paper-style project write-up (copy per project)
assets/css/site.css      the whole design system (tokens, layout, figures, tables, print)
assets/js/main.js        theme toggle, scroll reveals, nav highlighting, reading progress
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
automatically. Figures and tables are numbered automatically.

Motion respects `prefers-reduced-motion`, and every figure renders complete without JavaScript.

## Preview locally

```
python -m http.server 8000
```

Then visit http://localhost:8000. Opening `index.html` directly also works.

## Publish

```
git add . && git commit -m "Update site" && git push
```

## To do

- Replace placeholders (name, abstract, projects, publications, links).
- `kb/` is linked from the Knowledge Base section; set up Quartz there (see plan).
