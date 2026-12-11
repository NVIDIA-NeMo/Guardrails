# README diagrams

The root README uses PNG exports so the same diagrams display on GitHub and PyPI.
Edit the Mermaid sources for content and `layout.json` for presentation, then
regenerate the images instead of editing the PNGs.

- `check-content.mmd` and `generate-responses.mmd` adapt the integration flows
  introduced by Tim Gasser in PR #2611 to the README's integration headings.
- `gateway-system-context.png` is exported directly from the **System Context**
  Mermaid block in `docs/run-rails/using-gateway/architecture/index.mdx`.
  The export preserves every node, label, arrow direction, and connection,
  using explicit presentation coordinates. The architecture page remains its
  source of truth.
- The original `../guardrails-check-mode.png` and `../guardrails-proxy-mode.png`
  are intentionally retained as design references. They are no longer embedded
  because their mode labels and combined API coverage do not match the README.

With Node.js and `rsvg-convert` (librsvg) installed, run from the repository root:

```sh
node docs/_static/images/readme/render.mjs
```

Commit source changes and regenerated PNGs together. Rendering is an authoring
step, not a package-build requirement. The exporter reads the small Mermaid
subset used by these diagrams, validates that the layout includes every node
and connection, and checks that text wrapping preserves all label content.
Unsupported Mermaid statements fail rather than being silently omitted.

The SVG and PNG exports share fixed coordinates, typography, rounded boxes,
and connector styling. No live diagram-rendering service is required.
