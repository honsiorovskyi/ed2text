# ed2text

Describe your Excalidraw diagrams as text that an LLM can actually understand.

```bash
# One-shot, no install
uvx --from git+https://github.com/honsiorovskyi/ed2text ed2text my-diagram.excalidraw

# Install as a CLI tool for current user
uv tool install git+https://github.com/honsiorovskyi/ed2text
```

No dependencies, just Python 3.10+.

## What it does

You draw boxes and arrows in Excalidraw.  `ed2text` reads the `.excalidraw`
JSON and prints a human-readable description of the diagram: which boxes
connect to which, what the arrows say, and how the whole thing is structured.

**Before** (raw JSON) — coordinates, opaque IDs, no visible structure:
```json
{"type":"arrow","startBinding":{"elementId":"abc123"},"endBinding":{"elementId":"def456"},...}
```

**After** (`ed2text`) — readable flow, indented to show the path:
```
"web-app" (rectangle)
  → "api-gateway" (rectangle)
    → "auth-service" (rectangle)  [via "check-permissions"]
      → "database" (rectangle, green)  [thick, green]
```

Arrows become indentation.  Labels, colours, and line styles are preserved as
readable tags.  Groups of connected shapes are detected automatically and
presented as separate flows.

## Usage

```bash
# From a file
ed2text diagram.excalidraw

# From stdin
cat scene.json | ed2text

# Pipe to an LLM
ed2text diagram.excalidraw | llm "summarise this architecture"
```

## Bigger example

A diagram with five groups of boxes connected by thick amber arrows:

```
## Scene: 5 groups ("Phase 0", "Phase B", "Phase A", "Phase C", "Phase D")

### Group connections

  "Phase 0" → "Phase B"  [thick, amber]
  "Phase 0" → "Phase A"  [thick, amber]
  "Phase A" → "Phase C"  [thick, amber]
  "Phase C" → "Phase D"  [thick, amber]

### "Phase 0" (DAG, 10 nodes, 2 entries, 5 exits)

Entry point 1:
"web-app" (rectangle)
  → "api-gateway" (rectangle)
    → "auth-service" (rectangle)  [via "check-permissions"]
      → "cache" (rectangle)  [via "lookup"]
      → "store" (rectangle, green)  [green]
        → "database" (rectangle, green)  [thick, green]
    ...
```

First you see the big picture (which groups connect to which), then the
detail inside each group.  Cycles, self-loops, and convergence points are
annotated automatically.

## Smart heuristics

Excalidraw diagrams are often "sloppy" — arrows don't snap perfectly, text
sits inside a box without a formal binding, big labels float near a group of
shapes.  `ed2text` handles this with five heuristics, all on by default:

| Heuristic | What it fixes | Turn off with |
|-----------|--------------|---------------|
| **Proximity** | Arrows that didn't snap to a shape — guesses the target from geometry | `--no-proximity` |
| **Visual containment** | Text sitting inside a rectangle without being formally bound — uses it as the shape's label | `--no-visual-containment` |
| **Group detection** | Long arrows between clusters of shapes — shows them as group-level connections | `--no-groups` |
| **Group labels** | Big standalone text near a cluster — uses it as the group name | `--no-group-labels` |
| **Annotations** | Coloured commentary arrows — separates them from the real flow | `--no-annotations` |

Turn them all off at once with `--no-heuristics` for a raw, bindings-only
description.

## Tuning

Each heuristic has optional parameters for fine-tuning:

```bash
# Proximity: how arrow endpoints are resolved
ed2text -m auto diagram.excalidraw          # (default) cross-check bindings vs geometry
ed2text -m fallback diagram.excalidraw      # trust bindings, guess only when missing
ed2text -m proximity diagram.excalidraw     # ignore bindings, geometry only
ed2text --no-proximity diagram.excalidraw   # bindings only, no guessing

# Proximity sensitivity
ed2text -t 80 diagram.excalidraw            # look further for candidates (default: 50px)
ed2text -a 50 diagram.excalidraw            # wider ambiguity window (default: 30px)

# Group detection
ed2text -g 300 diagram.excalidraw           # tighter group bbox matching (default: 500px)
ed2text --group-label-min-size 60 diagram.excalidraw  # smaller text as group labels (default: 80px)
```

## Output reference

### Sections

| Section | When it appears |
|---------|----------------|
| **Scene header** | Always — component/group count |
| **Group connections** | When inter-group arrows exist |
| **Component flow** | One per connected component — indented tree from entry points |
| **Annotations** | Commentary text separated from real entry points |
| **Standalone elements** | Shapes/text not connected by arrows, with proximity hints |
| **Partial connections** | Arrows with one unresolved end |

### How nodes look

```
"label text" [shortId] (shape, style, colour, fill)
```

Labels are full text, never truncated.  Hex colours become readable names
(`#e03131` → `red`, `#f08c00` → `amber`).  Styles are semantic: `dashed`,
`thick`, not raw CSS values.

### How edges look

```
→ "target" [id]  [via "arrow label", dashed, thick, red, guessed]
```

`guessed` means the endpoint was resolved by proximity, not an explicit
Excalidraw binding.

## Full CLI

```
usage: ed2text [-h] [-I] [--id-short-len N] [--no-proximity] [-m MODE]
               [-t PX] [-a PX] [--no-visual-containment] [--no-groups]
               [-g PX] [--no-group-labels] [--group-label-min-size PX]
               [--no-annotations] [--no-heuristics]
               [file]
```

Run `ed2text --help` for full details.

## License

[GNU Affero General Public License v3.0](LICENSE)
