# Page Dependency Trees

## Landing Page

- `templates/maps/index.html`
  - Extends `templates/base.html`
  - Uses `static/maps/graph.js`
  - Uses Lucide icons initialized in `templates/base.html`
  - Consumes context from `maps.views.index`:
    - `featured_version`
    - `editorial_selection`
    - `recent_maps`

## Detail Page

- `templates/maps/detail.html`
  - Extends `templates/base.html`
  - Uses `static/maps/graph.js`
  - Consumes graph JSON via Django `json_script`

## New Map Page

- `templates/maps/new.html`
  - Extends `templates/base.html`
  - Uses shared form/input/button styling.

## Auth Pages

- `templates/registration/login.html`
- `templates/users/signup.html`
  - Extend `templates/base.html`
  - Use shared form styling.
