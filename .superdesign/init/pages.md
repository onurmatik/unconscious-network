# Page Dependency Trees

## Landing Page

- `templates/maps/index.html`
  - Extends `templates/base.html`
  - Uses `static/maps/graph.js`
  - Uses Lucide icons initialized in `templates/base.html`
  - Consumes context from `maps.views.index`:
    - `latest_maps` (five cards ordered by latest published version)

## Detail Page

- `templates/maps/detail.html`
  - Extends `templates/base.html`
  - Uses `static/maps/graph.js`
  - Consumes graph JSON via Django `json_script`

## New Map Page

- `templates/maps/new.html`
  - Extends `templates/base.html`
  - Uses shared form/input/button styling.

## Methodology Page

- `templates/maps/methodology.html`
  - Extends `templates/base.html`
  - Explains the contextual embedding, set-centering, all-pairs angular-distance, and classical MDS pipeline.
  - Uses a responsive all-pairs SVG figure, restrained mathematical notation, and implementation caveats.

## Auth Pages

- `templates/registration/login.html`
- `templates/users/signup.html`
  - Extend `templates/base.html`
  - Use shared form styling.
