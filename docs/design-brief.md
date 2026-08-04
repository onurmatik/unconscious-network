# Design Brief: Collective Unconscious Network Atlas

## Product Summary

Unconscious Network Atlas is a web app at `unconscious.network` that turns user-defined words or concept sets into semantic network maps using AI embeddings. The product visualizes how concepts relate to each other according to AI, creating public, shareable maps that together form an atlas of our collective unconscious.

The product language is English and the target audience is international.

## Core Experience

- The first screen is a landing page, but it should behave like the product, not a marketing splash.
- The primary landing artifact is the latest five published maps: two half-width cards followed by three one-third-width cards on desktop.
- The landing begins directly with those map cards, without an introductory title or explanatory strip.
- Landing map cards are read-only interpretation surfaces. Their job is to communicate the graph and its strongest concept proximity at a glance.
- Each landing card opens the permanent public version for the full reading experience.
- Users should immediately understand that public maps are durable artifacts, readable by everyone, and editable only through forking.
- Creation is still prominent: users should be able to start a new map from the atlas view without feeling sent to a separate marketing page.
- A user enters words or concepts, optionally enables AI expansion, generates a graph, reads clusters and pairwise proximity, and can share or revisit the saved map.
- The interface should support both casual exploration and careful inspection of semantic distances.

## Read-Only Map View Corrections

- Do not design the read-only map as a node-by-node inspection workflow. Clicking individual nodes, opening node detail panels, or presenting "explore this node" actions is not the core behavior.
- The important read-only information is the whole-map structure: visible clusters, distance between concepts, and how concepts group into semantic regions.
- A read-only viewer should be able to understand "what belongs together" and "what sits apart" without clicking anything.
- Landing previews are static: no zoom, pan, fit control, node interaction, or popover. Full map pages can retain lightweight map-level interaction.
- Avoid UI chrome that competes with the graph. Landing cards do not show graph controls or inspector panels.
- Avoid treating the graph as a faded atmospheric background. Labels, cluster shape, and proximity must remain readable.
- Prefer visual encodings that make clusters obvious: cluster color, subtle region boundaries, node size, or group labels. Landing cards do not need a regions legend.
- Browse should preserve the original read-only map. Edit should be labeled or explained as fork behavior, such as "Fork & Edit" or "Edit a Copy", when needed to avoid implying mutation of the original.
- Landing cards show closest pairs, or anchor proximity when the owner has a
  public default lens. Personal viewer lenses never appear on landing or social
  surfaces.
- Map Detail has an accessible grouped lens selector with `No anchor`, public
  `Map anchors`, and signed-in `My anchors`. Owners manage public/default
  lenses; viewers may add and delete only their private lenses.
- Anchor creation belongs only in Map Detail. The new-map form contains no
  anchor field, and each fresh visit starts at the owner default or lensless
  view rather than remembering a personal selection.
- The new-map creation form follows the latest-map grid as a clearly separate section.

## Functional Context

- V1 map size: roughly 10-80 nodes.
- Maps are public and persistent.
- Map owners can edit their own maps.
- Other users can browse maps read-only or choose Edit to fork a map into their own version.
- UI must include:
  - Landing page with the five latest published maps.
  - Public atlas or recent maps browsing view.
  - New map creation entry point.
  - Concept input area.
  - Optional AI expansion toggle.
  - Graph visualization.
  - Node detail panel only where it supports an editing or deeper analysis workflow; it is not a primary element of the read-only landing/detail view.
  - Fit-to-view graph control.
  - Shareable map URL.
  - Browse action for public maps.
  - Edit action that clearly means fork when the viewer is not the owner.

## Design Constraints

- Start with a light-first interface.
- Do not define the final visual tone here; the designer should explore that separately.
- Avoid a generic SaaS dashboard feel and avoid a pure marketing landing page.
- Use the locked two-line brand `Unconscious Network` / `Mapping our collective unconscious` in navigation, authentication, email, and footer lockups.
- Use `unconscious.network` as the domain name where a URL or domain is useful.
- The graph is the core artifact; surrounding UI should help users inspect, filter, compare, and share it without overwhelming the visualization.
- Copy should be clear, international, and non-localized. Avoid Turkey-specific references, idioms, or culturally narrow metaphors.

## UX Priorities

- Make the atlas understandable within seconds: users should grasp that each map represents AI-derived semantic relationships between concepts.
- Make landing previews feel informative, not decorative, while keeping interaction on the destination map page.
- Make Browse versus Edit unambiguous: Browse reads the original; Edit creates or opens a forked editable copy.
- Make clusters and proximity readable before any click or hover.
- Keep graph controls secondary. The design should not imply that the main task is zooming, selecting a node, or opening a detail drawer.
- Make map creation low-friction: paste terms, toggle expansion if desired, generate.
- Make graph reading legible: node labels, clusters, and concept proximity should be easy to understand.
- Make saved maps feel like durable artifacts, not temporary outputs.
- Design responsive states for desktop and mobile, with special attention to graph readability on smaller screens.

## Open For Designer Exploration

- Visual tone and art direction.
- Color palette beyond the light-first requirement.
- Typography.
- Motion style for graph generation and interaction.
- Landing composition around the two-plus-three latest-map grid.
- Atlas browsing layout beyond the latest maps.
- Cluster labeling and visual treatment for semantic regions.
- Empty, loading, and error states.
