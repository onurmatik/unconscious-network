# UI Components Inventory

## Shared Shell

- `templates/base.html`
  - Sticky global navigation with the two-line `Unconscious Network` / `Mapping our collective unconscious` brand lockup, atlas/create/methodology links, search affordance, and auth/account controls.
  - Global message alerts.
  - Footer with the same two-line brand lockup, product statement, and utility links.

## Landing Components

- `templates/maps/index.html`
  - Latest Published Maps section with a responsive two-plus-three card grid.
  - Real static graph previews with closest-pair or anchor-proximity summaries.
  - Create New Map CTA.

## Graph Renderer

- `static/maps/graph.js`
  - D3 force graph renderer for landing and detail pages.
  - Supports a non-interactive landing mode plus fit-to-view, node detail, and optional legend behavior on detail pages.

## Forms

- `templates/maps/new.html`
  - New map title field, concept textarea, AI expansion checkbox, generate/cancel actions.
- `templates/registration/login.html`
  - Login form.
- `templates/users/signup.html`
  - Signup form rendered from Django form fields.
