# Unconscious Network Design System

## Product Context

Unconscious Network is a light-first semantic atlas at `unconscious.network`. The landing page must feel like the product itself: the five latest published maps rendered as readable artifacts, followed by a direct path to create a new map.

The brand lockup is always two lines: `Unconscious Network` and `Mapping our collective unconscious`.

## Typography

- Sans: Switzer for interface text, metadata, controls, labels.
- Serif: Gambetta for brand text, primary headings, and artifact titles.
- Headings should be composed and editorial, not oversized marketing hero text.

## Color Tokens

- Base background: `#FBFBF9`
- Surface: `#FFFFFF`
- Primary text: `#1C1917`
- Secondary text: `#57534E`
- Border: `#E7E5E4`
- Cluster indigo: `#818CF8`, bg `#EEF2FF`, text `#3730A3`
- Cluster rose: `#FB7185`, bg `#FFF1F2`, text `#9F1239`
- Cluster teal: `#2DD4BF`, bg `#F0FDFA`, text `#115E59`
- Cluster amber: `#FCD34D`, bg `#FFFBEB`, text `#92400E`

## Layout Patterns

- Sticky translucent top nav with the compact two-line brand lockup left, atlas/create/methodology links centered on desktop, account actions right.
- Main content max width: `1440px`, horizontal padding `24px`, vertical rhythm `64px`.
- Landing starts directly with the five-map editorial grid, without an introductory heading strip or marketing hero: two half-width cards followed by three one-third-width cards on desktop.
- Landing graph surfaces are white bordered panels with a subtle grid and real, static network previews.
- Landing cards have no graph controls or region legend. Their compact insight block shows either closest pairs or anchor proximity.

## Component Rules

- Primary buttons use stone-900 background, white text, and subdued hover.
- Secondary buttons use white surfaces with stone borders.
- Forms use white inputs, stone borders, and teal focus accents.
- Icons use Lucide. Brand icon is the network graph mark.

## Graph Treatment

- Graph labels must remain readable on the landing surface.
- Clusters are encoded with node color and a compact legend.
- Relationship strength is encoded through line width and opacity.
- Landing previews are non-interactive. Full map pages may retain secondary fit-to-view controls.
