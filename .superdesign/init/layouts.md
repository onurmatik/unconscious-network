# Layout Components

## Base Template

Path: `templates/base.html`

The app uses a Django base template with Tailwind CDN, Lucide icons, D3, shared graph script, global CSS tokens, a sticky header, message area, content block, and footer.

The refined landing implementation uses:

- Switzer interface typography.
- Gambetta serif display typography.
- Light base background `#FBFBF9`.
- Sticky translucent header with `backdrop-blur-md`.
- Compact two-line brand lockups in the shared header and footer.
- Landing content begins directly with the published-map grid; there is no introductory title strip.
- Full-width footer with constrained `max-w-[1440px]` content.

No separate React layout components exist.
