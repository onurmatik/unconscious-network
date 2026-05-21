# Design Brief: Collective Unconscious Network Atlas

## Product Summary

Unconscious Network Atlas is a web app at `unconscious.network` that turns user-defined words or concept sets into semantic network maps using AI embeddings. The product visualizes how concepts relate to each other according to AI, creating public, shareable maps that together form an atlas of our collective unconscious.

The product language is English and the target audience is international.

## Core Experience

- The first screen is a landing page, but it should behave like the product, not a marketing splash.
- The primary landing artifact is "Map of the Day": one selected public map shown large, using a map detail view treatment rather than a small preview card.
- The Map of the Day is primarily a read-only interpretation surface. Its job is to communicate the map's semantic clusters, concept proximity, and relationship density at a glance.
- The Map of the Day should include two clear actions:
  - Browse: open/read the public map.
  - Edit: fork the map into the current user's own editable version.
- Users should immediately understand that public maps are durable artifacts, readable by everyone, and editable only through forking.
- Creation is still prominent: users should be able to start a new map from the atlas view without feeling sent to a separate marketing page.
- A user enters words or concepts, optionally enables AI expansion, generates a graph, reads clusters and relationships, and can share or revisit the saved map.
- The interface should support both casual exploration and careful inspection of semantic relationships.

## Read-Only Map View Corrections

- Do not design the read-only map as a node-by-node inspection workflow. Clicking individual nodes, opening node detail panels, or presenting "explore this node" actions is not the core behavior.
- The important read-only information is the whole-map structure: visible clusters, distance between concepts, stronger/weaker relationships, and how concepts group into semantic regions.
- A read-only viewer should be able to understand "what belongs together" and "what sits apart" without clicking anything.
- If interaction is included, keep it lightweight and map-level: pan, zoom, fit-to-view, hover labels, and relationship-strength filtering are acceptable when they clarify the topology.
- Avoid UI chrome that competes with the graph. Floating zoom cards, large control panels, or inspector panels should not become the visual focus of Map of the Day.
- Avoid treating the graph as a faded atmospheric background. Labels, cluster shape, and proximity must remain readable.
- Prefer visual encodings that make clusters obvious: cluster color, subtle region boundaries, edge weight, node size, group labels, or a compact legend.
- Browse should preserve the original read-only map. Edit should be labeled or explained as fork behavior, such as "Fork & Edit" or "Edit a Copy", when needed to avoid implying mutation of the original.
- The new-map creation form should not cover or visually interrupt the featured map. If it appears on the landing page, it should be clearly secondary to Map of the Day or placed in a separate section.

## Functional Context

- V1 map size: roughly 10-80 nodes.
- Maps are public and persistent.
- Map owners can edit their own maps.
- Other users can browse maps read-only or choose Edit to fork a map into their own version.
- UI must include:
  - Landing page with large Map of the Day.
  - Public atlas or recent maps browsing view.
  - New map creation entry point.
  - Concept input area.
  - Optional AI expansion toggle.
  - Graph visualization.
  - Node detail panel only where it supports an editing or deeper analysis workflow; it is not a primary element of the read-only landing/detail view.
  - Similarity or edge filter.
  - Shareable map URL.
  - Browse action for public maps.
  - Edit action that clearly means fork when the viewer is not the owner.

## Design Constraints

- Start with a light-first interface.
- Do not define the final visual tone here; the designer should explore that separately.
- Avoid a generic SaaS dashboard feel and avoid a pure marketing landing page.
- Use `unconscious.network` as the domain name in brand/navigation/footer contexts where a domain is useful.
- Branding may reference the collective unconscious directly, with lines such as "atlas of our collective unconscious" as directional copy rather than final locked wording.
- The graph is the core artifact; surrounding UI should help users inspect, filter, compare, and share it without overwhelming the visualization.
- Copy should be clear, international, and non-localized. Avoid Turkey-specific references, idioms, or culturally narrow metaphors.

## UX Priorities

- Make the atlas understandable within seconds: users should grasp that each map represents AI-derived semantic relationships between concepts.
- Make Map of the Day feel inspectable, not decorative; it should invite interaction with the actual graph.
- Make Browse versus Edit unambiguous: Browse reads the original; Edit creates or opens a forked editable copy.
- Make clusters and proximity readable before any click or hover.
- Keep graph controls secondary. The design should not imply that the main task is zooming, selecting a node, or opening a detail drawer.
- Make map creation low-friction: paste terms, toggle expansion if desired, generate.
- Make graph reading legible: node labels, clusters, edge strength, and similarity filters should be easy to understand.
- Make saved maps feel like durable artifacts, not temporary outputs.
- Design responsive states for desktop and mobile, with special attention to graph readability on smaller screens.

## Open For Designer Exploration

- Visual tone and art direction.
- Color palette beyond the light-first requirement.
- Typography.
- Motion style for graph generation and interaction.
- Landing composition around Map of the Day.
- Atlas browsing layout beyond the featured map.
- Cluster labeling and visual treatment for semantic regions.
- Empty, loading, and error states.
