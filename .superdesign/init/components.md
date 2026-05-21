# UI Components Inventory

## Shared Shell

- `templates/base.html`
  - Sticky global navigation with brand, atlas/create/about links, search affordance, and auth/account controls.
  - Global message alerts.
  - Footer with brand, product statement, and utility links.

## Landing Components

- `templates/maps/index.html`
  - Map of the Day section.
  - Large graph artifact panel with legend, fit control, similarity slider, and bottom action bar.
  - Recent Explorations card grid.
  - Create New Map CTA.

## Graph Renderer

- `static/maps/graph.js`
  - D3 force graph renderer for landing and detail pages.
  - Supports edge filtering, fit-to-view, node hover styling, and optional legend injection.

## Forms

- `templates/maps/new.html`
  - New map title field, concept textarea, AI expansion checkbox, generate/cancel actions.
- `templates/registration/login.html`
  - Login form.
- `templates/users/signup.html`
  - Signup form rendered from Django form fields.
