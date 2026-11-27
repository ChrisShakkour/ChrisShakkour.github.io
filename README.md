# ChrisShakkour.github.io

Personal website, served by GitHub Pages at https://chrisshakkour.github.io

## Structure

```
index.html              page content (HTML)
css/base.css            layout shared by all themes
css/themes/*.css        one file per visual style (colors, fonts, extras)
js/theme-switcher.js    the temporary theme picker
.nojekyll               tells GitHub to serve files as-is (no Jekyll build)
```

## Preview locally

Open `index.html` in a browser, or run a local server:

```
python -m http.server 8000
```

Then visit http://localhost:8000

## Publish

```
git add .
git commit -m "Update site"
git push
```

GitHub Pages redeploys automatically within a minute or so.

## Making a new theme

Copy any file in `css/themes/`, change the variables, and add an
`<option>` for it in the theme picker in `index.html`.

When you've picked a final theme, point the `<link id="theme-css">` at it and
delete the `.theme-picker` block and the script tag.
