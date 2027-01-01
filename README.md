# Perceptual Grade

Install the extension ZIP with **Install from Disk** in Blender's Extensions
preferences. In the Shader Editor or Compositor, choose **Add → Color → Grade**
and connect scene-linear RGB. Choose an existing Grade or click **New Grade**.
Select the node, press **N**, and open **Perceptual Grade** to edit the Grade.
Open its [Gizmo](docs/GIZMO_DESIGN.md) above Linear or click the pencil on the
node. Clicking another node's pencil selects it and moves the Gizmo to it.
Click the highlighted pencil to close the Gizmo. Each sidebar section has its
own reset arrow, including when collapsed.

The supported scene working spaces are Linear Rec.709, Linear Rec.2020 and
ACEScg. Perceptual Grade automatically adapts the scene white to D65 for
grading and converts it back for output. Leave ACEScg at its usual ACES white.

Blender and the [Resolve DCTL](../perceptual-grade-dctl/README.md)
implement [PG 0.1.4](../../libraries/perceptual-grade-lut-fit/src/pg014_reference.py).
The product version remains 0.2.0. This is a breaking model change with no
automatic conversion of earlier settings or animation paths.
Buck includes the [control specification](../../libraries/perceptual-grade-lut-fit/src/pg014_spec.py)
in the extension. Blender evaluates the Grade with native Shader and Compositor
nodes. The extension needs no fitter, training images or private LUTs at runtime.

- Use a **Grade** datablock to share the same 60 numeric controls across nodes.
  Right-click a Grade node and choose **Convert to Node-Owned Grade** for
  [independent settings and animation](#animated-grades).
- Use **Grade Stack** to compose forward and inverse entries. Each entry
  processes open color. The Stack samples the composition into a LUT, so its
  interpolated result can differ slightly from a direct Grade.
- Each node owns Gamut Compression, three Output sliders and Clip Negative. They apply once
  in scene RGB, including on an empty Stack or an unlinked Grade.

This is an alpha extension. Back up projects before upgrading. Controls,
animation paths and saved settings can change without migration. See the
[bilingual User Manual and English Technical Report](https://rei277hz.github.io/perceptual-grade/)
for workflows and implementation details. For links to source files, open
[this guide in the repository](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/README.md).

## Grading controls

The [kernel](docs/kernel/README.md) runs Linear → Warp Hue and Density →
Tone → Regional Saturation → Black Level → Toning → Saturation → Warp
Exposure → Output. Warp Exposure uses the final hue of the open Grade.
Between the Linear and Output stages the Grade works in a signed extension
of ACES 2 JMh. Lightness J is 100 at reference white. Each color has
colorfulness M and hue h. The chart preserves nonzero M even at J = 0.

### Linear

**Exposure** ranges from −6 to +6 stops. At +1 it doubles linear RGB.
Set the source white with its CIE x/y coordinates or drag a neutral target
in the [Linear vectorscope](docs/GIZMO_DESIGN.md#linear-vectorscope).
**Balance**, **Spread** and **Heading** adjust the Cyan–Red and Yellow–Blue
axes of the Linear matrix. Their references are the red and blue primaries
of the 75% Rec.709 color bars. With the other controls reset, +1 Balance
halves the luminance of that primary at any exposure, leaving the other
primary and D65 unchanged. Dragging up on the red or blue balance rail
brightens that side by lowering its Balance value.

Spread and Heading scale and rotate linear Cb/Cr at fixed luminance.
At +100% Spread the reference chroma doubles. At −100% the direction
collapses to white and prevents inverse grading. The scope handles start
at the 75% targets and show the current control settings. The measured
trace also reflects signal encoding and the later stages of the Grade.
Existing grades with edited axes can render differently. Blender now
uses the same Balance sign as the DCTL for both axes.

### Warp

The six anchors are Red, Yellow, Green, Cyan, Blue and Magenta at 30°, 90°,
150°, 210°, 270° and 330°. In the [Warp scope](docs/GIZMO_DESIGN.md#warp-saturation-scope),
drag a vertex of the hexagon to edit an anchor. Each diamond on a spoke
edits the transition to the next hue. Pull the Red–Yellow diamond inward
to desaturate orange while leaving Red and Yellow unchanged. The diamond
starts at half the reset primary radius. Its distance from neutral shows
Midpoint Density, independent of the two primary density settings.

| Control | Range | Effect |
| --- | --- | --- |
| Hue | ±180° | Rotate the anchor while keeping the six destinations in circular order. |
| Density | −95% to +150% | Scale saturation while preserving J² + 50 M. |
| Midpoint Hue | ±90% | Shift the midpoint by this fraction of half the destination gap. |
| Midpoint Density | ±1 stop | Adjust the geometric mean of the two neighboring gains. |
| Exposure | ±2 stops | Interpolate stops between the six fixed hues using the final hue. |
| Exposure · Protect Gray | 0.008–1.5 | Set the raw saturation `M / \|J\|` at which half the interpolated Exposure applies. |

Hue follows a monotone rational quadratic spline. Density gain varies
linearly on each side of a midpoint. On a positive-lightness color, raising
Density increases colorfulness and lowers J. Hue alone leaves J unchanged.
This compensation applies only to Warp. **Exposure · Protect Gray** defaults
to 0.25 and affects only the six Warp Exposure controls. Raise it to protect
more low-saturation colors. Neutrals receive zero Warp Exposure.

### Tone and Black Level

The sidebar follows the curve from Black Level to Input Highlights EV.
Midtone Contrast follows Input Midtones EV. White Contrast
controls the slope at 203 nits, below the 1,000-nit Highlights anchor.

Drag the diamond or the curve between black and Midtones vertically to
adjust **Toe Lift EV**. Drag up to lighten the shadows and down to deepen
them. Moving one sixth of the plot height changes the setting by 1 EV.
The floor and the curve from Midtones upward stay fixed. A +1 EV
edit halves the input luminance that maps to the Toe destination.

Drag Midtones horizontally to change its input and vertically to change
contrast. White moves vertically and Highlights moves horizontally. For
Midtones and Highlights, +1 input EV doubles the source nits.

| Anchor | Destination in nits | Source range in nits | Slope control |
| --- | ---: | ---: | --- |
| Toe | 203 × 2⁻¹²·⁵ | 0.00125–50 | Automatic |
| Midtones | 36.54 | 0.1–202.4 | Midtone Contrast |
| White | 203 | 203 | White Contrast |
| Highlights | 1,000 | 203.6–10,000 | Fixed by the spline |

The first two inputs must stay at least 0.1 J apart. Both contrast
controls span ±3 stops. +1 doubles the local slope. Drag the background
horizontally for Exposure or the curve's left endpoint vertically for
**Black Level**. As Black Level rises from 0 to about 30.77 J its
influence extends from 35 to 45 J. Both axes show 0 to 1,000 equivalent
nits, spaced in J. Reset on the Tone page leaves Linear Exposure unchanged.

### Toning and Appearance

On the Warp page, drag the outline of any Toning ring to adjust its a/b
offset. From largest to smallest the rings are blue for Shadows and Low
Midtones, cyan for Midtones, and ivory for White and Highlights. Hover to
see the tone name. Hold the ring to isolate its lightness band in the
trace and release to see all tones again.

Shadows, Low Midtones, Midtones and White sit at −9.5, −5.25, −2 and 0 EV
relative to 203 nits.
Highlights sits at 1,000 nits. The color offset fades smoothly to zero at
black and continues linearly beyond Highlights.

Toning Shadows still peaks at 0.280 nits. PG 0.1.4 retains all open Grade
landmarks from PG 0.1.3.

Appearance Distribution shows raw JMh saturation `M / |J|` from 0 to ∞.
Use the two regional handles to adjust Shadow Saturation and Highlight
Saturation independently by up to two stops either way. At full effect,
+1 stop doubles M while preserving hue and lightness J. Shadow Saturation
also acts on signed colors at J = 0. True black remains black.
This adjustment precedes Black Level and Toning. The contours show regional
and global saturation together. The measured trace includes later edits.
Use either contrast handle to change Saturation Contrast from 0.1 to 4
around the raw pivot of 0.54. Drag the background to adjust global
Saturation by up to three stops in either direction.
Reset on this page restores Tone, Black Level and Appearance.

The Gizmo compresses the horizontal scale for display only. The Grade
uses the raw saturation pivot directly.

### Output

Each node applies [Output](docs/kernel/OUTPUT.md) once in the scene gamut.
**Gamut Compression** is on by default. It brings intense colors toward the working gamut.
The three sliders dim and retain their settings when compression is off. Clip
Negative remains available separately. These node settings are independent
of a shared Grade. Changing them leaves the Stack LUT intact and invalidates
an earlier bake.

| Control | Default | Effect |
| --- | ---: | --- |
| Gamut Compression | On | Turn off to bypass compression without changing the sliders. |
| Protection | 0.85 | Leave colors up to this fraction of local gamut capacity unchanged. Range 0 to 0.99. |
| Compression Reach | 1 | At 0, bypass compression. At 0.5, map 120% of capacity to the boundary. At 1, bring even extreme colors within the sampled capacity. |
| Compression Density | 0 | From −0.6 to +1. Positive values darken compressed colors with positive lightness. Negative values brighten them. Zero preserves signed lightness. |
| Clip Negative | Off | Clamp any remaining negative RGB channels to zero. |

Compression uses **relative chroma**. The available chroma depends on hue and
lightness. Increasing Compression Reach reduces or preserves the fraction
used. At the default Protection and full travel, a boundary color uses
about 93.42% of capacity. Density changes lightness while keeping that
fraction at the new lightness, so brightening can increase absolute chroma.
Negative lightness stays negative. Use Clip Negative if a downstream
operation requires nonnegative channels.

Use **Affected Only** to inspect pixels changed by compression or clipping
in the CIE xy plot. Unchanged pixels appear black. The display preserves
alpha and returns to normal for baking, saving and rendering.

## Preparation and publication

Preparation derives a complete kernel from one frozen settings snapshot.
Each Grade has two [parameter banks](docs/kernel/COLOR_TABLES.md), each a
512 × 1 RGBA32F image containing spline coefficients, matrices, stage
flags and grading controls. Shader and Compositor nodes sharing a Grade
use the same banks. Publication validates the inactive bank before
switching the selector. File-load reconciliation checks the bindings,
reader markers, selector and kernel schema.

The private preparation loop retains one active preparation and one latest
pending settings snapshot for each shared Grade. Publications process one source
per timer turn. Renders, bakes, interface locks, and active compositor evaluation
defer ordinary bank writes. Render preflight reconciles the exact current Grade
before allowing rendering to continue.

A clock in the Node Editor header indicates that a Grade in the current
tree is showing a temporary preview or waiting for the compositor.
Only the exact current kernel is ready for rendering. Render reconciliation joins
preparations asynchronously, then installs and validates kernels on the main thread.
Preparation never waits for graph installation. Current failures produce a visible
error and magenta output with alpha preserved. File load, working-space changes,
and Grade reassignment fence obsolete source subscriptions and reconcile kernels.
Shutdown withdraws pending demand and waits for active physical work to retire.

## Baking Grade Output

Shared Grade and Grade Stack nodes expose a Bake control in both Shader and
Compositor trees. A bake captures the current native node-tree result into a
managed packed 32-bit float RGBA Image and switches the node to that reader.
Use Bake switches between the live output and the bound Image. A valid Image
stays available when the Grade, Stack, render engine, or source changes. The
node displays a warning with the reason when the bake may be outdated. A
managed Image may be selected by multiple nodes, so a rebake updates every
reader of that Image.

While a bake is queued or running, the node shows its phase and elapsed
minutes and seconds. Click **Cancel Bake** in the same place to withdraw it.
The button stays disabled while the worker stops or the image is being
published or restored. A new bake can start once the previous request ends.

The generated wrapper connects only the selected live or baked branch. This
keeps the inactive Grade kernel or Image reader out of compositor and shader
evaluation while preserving the same public node sockets. Existing wrappers
with both branches connected are normalized during reconciliation.

Bakes created before source Image identity was verified remain usable and show
a warning until a successful rebake verifies their captured sources.

Shader Image and UV bakes run on Cycles CPU in a private copy of the scene.
You can request either bake directly in EEVEE. Switching the scene engine or
Cycles device keeps a current Shader bake current and lets a pending bake
finish. A pointwise graph with one still Image source uses the Image route and
evaluates one output pixel per source texel. A value-only graph produces a 1x1
Image.
Linked coordinates, surface-dependent nodes, an upstream managed UV bake, or
multiple source Images use the UV route and require a mesh with a
non-overlapping render UV map.

Compositor bakes use Blender's full-precision CPU compositor and retain its
output dimensions. A constant uses the scene canvas at the render resolution
percentage. If its pixel dimensions change, a pending constant bake is
discarded. An existing bake stays usable with a canvas-size warning that
clears when its dimensions match again. For Render Layers inputs, the scene's
chosen render engine produces the pixels supplied to the compositor.

The Shader Vector input controls only baked sampling. When unlinked, it uses
the recorded bake UV map (or the active render UV map for Image bakes).
Blender evaluates Grade parameters through the native Grade tree and Grade
Stack parameters through its full 65³ LUT. Per-Node Grades have no Bake control.

Bake rejects UDIM/tiled Images, movie or sequence sources, multiview or
multilayer data, Shader to RGB, movie-clip and mask inputs, linked or animated
cache/Alembic geometry, missing UVs, degenerate or overlapping UV islands,
unsupported group occurrences, and dimensions outside the bounded pixel
budget. Apply unsupported modifiers before a UV bake, including Array, Mirror,
Subdivision, Geometry Nodes, Armature, Curve, Lattice, and Displace. The supported
unapplied modifiers are Cast, Corrective Smooth, Laplacian Smooth, Normal Edit,
Simple Deform, Smooth, Warp, Wave, and Weighted Normal. Requests are serialized through one
helper lane and capture a frozen click-time snapshot; an edit, frame change, or
invalidated source discards the in-flight result rather than publishing stale
pixels.

Bake freshness uses small graph/settings digests, cheap Image metadata, and
per-ID change generations for referenced Images, Meshes, and Objects. The
metadata includes dimensions, channels, color/alpha modes, packed status and
size, plus external-file device, inode,
size, mtime, and ctime facts when available. Source pixels, packed/external
Image bytes, and `.blend`, `.npy`, or EXR bake payloads are never hashed.
Accepting a request copies each unique source Image once to freeze its
click-time state. Request, publication, and render boundaries compare receipts
and tokens without image-sized hashing. File load and undo rebaseline transient
generations against the saved receipt. Settings warnings clear when their
recorded values return. Detected source updates are recorded on the
receipt, including while Use Bake is off. A successful rebake creates a new
receipt and clears the source warning.

Grade and Grade Stack receipts identify their sockets by public names, so
generated socket identifiers can change during live/wrapper/fallback kernel
recovery without invalidating unchanged settings and connections. Dependency
tracking invalidates on Image updates, Mesh geometry updates, and Object
transform updates. It ignores Object geometry-only or shading notifications
from material/node changes and Mesh shading-only notifications; Mesh data and
Object metadata are observed separately.

Scripts that modify an Image must call
`bpy.ops.perceptual_grade.invalidate_image(image=...)` to notify dependent bakes;
use the operator's `image="Image Name"` argument or the extension's exported
`invalidate_image(image)` Python function. `image.update()` alone is
insufficient. Unnotified pixel changes that preserve cheap metadata can be
missed, including edits made while the add-on is inactive or external-file
replacements with unchanged recorded metadata.

The Technical Report documents the [bake request policy and native evaluation
contracts](../perceptual-grade-book/docs/book/src/development/policies.md#grade-policy.bake),
including queue bounds, signature fencing, publication admission, and rollback.
Keep observable behavior changes consistent with that report and its
[`technical-report-audit.json`](../perceptual-grade-book/technical-report-audit.json)
evidence inventory. The `tests:technical_report_audit` Buck target checks
chapter coverage, policy references and evidence paths. Reviewers must also
compare the prose with the implementation. The audit tooling is build-only.

## Animated Grades

Add a regular Grade node, then right-click it and choose **Convert to Node-Owned
Grade** in either the Shader or Compositor editor. This copies the selected
Grade's 60 controls. An empty Grade node starts with their defaults. The
converted node and the original Grade datablock can then be edited independently.

To return to shared settings, right-click the node and choose **Convert to
Datablock-Owned Grade**. This creates a new Grade datablock from the current frame's
values, including subframe evaluation. The new Grade is static, and the converted
node's Grade keyframes and drivers are removed. Undo restores the animated node.
Converting back to node-owned later starts with the static values and no Grade
animation. Both conversions preserve the node's connections, layout and Output.

Per-Node Grade settings animate on the scene timeline. Hover a numeric control in the
Shader or Compositor sidebar and press `I` to insert a keyframe, or use its right-click
menu. With Blender Auto Key enabled, changed settings are keyed when the slider gesture
ends. The curves belong to the containing Shader or Compositor node tree and appear in
the native Dope Sheet and Graph Editor when that tree is reachable from the scene.
Each Grade node has its own channels in the tree Action. Reusing a material
or node group shares those curves across its users and instances.
During forward or reverse playback, a Per-Node Grade can display a
completed kernel from an earlier frame in the same playback session. The
header clock marks this delay while the node stays visually stable. Stopping playback or
scrubbing requests the exact settings at the selected frame. Native animation
renders require the exact full kernel for every output frame.
Regular Grade and Grade Stack controls do not support keyframes. Output
also stays static on Per-Node Grades. Use Blender's F-curve controls to
choose interpolation and edit keyframes.

Use Blender's **Render Animation** command with Ctrl+F12 or F3 search.
The per-frame render handler prepares and verifies the full Grade
result before Blender continues each frame, for either image-sequence or movie
output. Shader Grade uses the evaluated Grade settings at the output frame's
exact time and holds that Grade fixed across the frame's motion-blur shutter
samples. Scene motion still receives Blender's native motion blur.
Compositor Grade runs once after the
scene render and motion blur, using the exact output-frame time. The render
returns to the starting frame, subframe, and frame range when it finishes or
stops.

## Native interaction checks

The installed motion-blur test compares animated Grade with a static copy made
from the same fractional output time. It checks both Shader and Compositor Grade
while confirming that scene motion still produces visible blur. It runs on each
available EEVEE or Cycles engine. Stable Blender 5.3.1 and LTS Blender 5.2.6
installed targets currently expose EEVEE only. Cycles coverage remains
outstanding.

```sh
buck2 test --remote-only //products/perceptual-grade-blender/tests:installed_motion_blur_conformance //products/perceptual-grade-blender/tests:installed_motion_blur_conformance_lts
```

The native regression pauses a real compositor worker, verifies that both banks
and the selector stay unchanged during the lease, then checks that publication
uses the same two image identities after the reader exits. It also verifies
intermediate Viewer output and final-value convergence during a CPU Compositor
slider drag. The dedicated vectorscope test exercises the Linear balance
rails, Warp transitions, Toning, White Contrast, resetting Highlights to
0 EV, and editing compression on Output.

```sh
buck2 test --remote-only //products/perceptual-grade-blender/tests:vectorscope_native
```

The default native fixtures are 128 × 96. To assess behavior on macOS Metal,
repeat the continuous-drag acceptance run there. The Linux fixtures use
software rendering.

The file-load regression reopens a saved file before real sidebar drags in
Material Preview, EEVEE Rendered, and Compositor. It checks that gesture observers
recover, complete lagging preparations publish during dragging, and release
converges to the final settings. It also covers deferred load recovery and
extension disable/re-enable. These checks cover gesture tracking and parameter
publication. The benchmarks below measure visible changes separately.

```sh
buck2 test --remote-only //products/perceptual-grade-blender/tests:gesture_reload_gui
```

## Performance reports

For a per-setting comparison of the installed Shader and Compositor Grade trees,
build the benchmark from the repository root. Each run ID requests fresh samples.

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:grade_tree_benchmark \
  -c "grade_tree_benchmark.run_id=$(date -u +%s%N)" --out /tmp/pg-grade-tree
```

Open `/tmp/pg-grade-tree/report.md` for node counts by stage and auxiliary
function, helper image sizes, per-setting writes, and edit-to-publication costs
with scheduler waits excluded. The [benchmark guide](docs/performance/grade-tree.md)
describes the workload and how to update the baseline.

Measure full-image evaluation of the installed Grade and a matching passthrough
on five float32 Linear Rec.2020 image sizes, from 1024×1024 to 4096×4096.

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:full_image_grade_timing \
  -c "full_image_grade_timing.run_id=$(date -u +%s%N)" --out /tmp/pg-full-image
```

Open `report.md` for first and warm timings for Eevee Shading and the live
Compositor on CPU full, GPU full, and GPU half. `report.json` includes the
individual trials, output verification, and the execution worker's Blender,
CPU, and llvmpipe configuration. Each case has one first evaluation and three
warm evaluations with fresh input pixels. Timings cover the Eevee render call
or the live Compositor request through completion. The report also includes
the Compositor callback interval. Image setup, Grade preparation, and output
verification occur outside those timings. Set `full_image_grade_timing.profile=smoke`
with `-c` to exercise the same modes at 64×48. Full-image and preview
measurements share a fixed previous model Grade with −0.5 EV Exposure, +0.25 EV
Input Midtones and active Warp Exposure, Toning and Saturation controls.
The reports check that the graded pixels differ from bypassed ones.

Measure interactive preview FPS during native Timeline playback with a static
Per-Node Grade enabled and with the same node muted through Blender's bypass.

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:preview_fps_timing \
  -c "preview_fps_timing.run_id=$(date -u +%s%N)" --out /tmp/pg-preview-fps
```

The benchmark plays numbered float32 Linear Rec.2020 EXRs at 1080p and 4K UHD
with 30 and 60 FPS demand. Each case uses three seconds of warm-up and a
30-second measurement. It covers Material Preview, Eevee Rendered viewport,
and the Compositor Image Editor Viewer on CPU Full, GPU Full, and GPU Auto.
The Linux worker uses a 1920×1080 Xvfb display and Mesa llvmpipe. The report
includes actual preview dimensions, visibly delivered FPS, frame gaps, and
capture limits. Playback includes Blender's sequence loading and decoding. It
also times five complete writes of the inactive Grade helper bank using five
distinct settings snapshots, including numerical preparation, all role payloads,
image packing, signatures, and verification. The report derives a preparation rate
from the p95 bank duration and marks whether it reaches at least half of every
measured Grade playback rate. A rate shortfall remains in the report with its
complete preview matrix for diagnosis. Kernel rebuilding, selector delivery,
and scheduler waiting are outside that duration.
Set `preview_fps_timing.profile=smoke` with `-c` for a short 320×180
check of every preview mode at 30 FPS demand.
Set `preview_fps_timing.profile=focused` to measure only 4K CPU Full and GPU
Full Compositor Viewer playback at 30 and 60 FPS. It retains the 30-second
windows, paired bypassed and Grade-connected cases, and full-bank timing.

The previous model smoke run on Blender 5.3.1 with Mesa llvmpipe confirmed these
distinct source frames per second over four seconds at 320 × 180. The
short windows include scheduling variation. Use the full profile for
resolution and throughput comparisons.

| Mode | Bypassed FPS | Grade FPS |
| --- | ---: | ---: |
| Material Preview | 11.50 | 11.50 |
| Eevee Rendered | 14.00 | 13.50 |
| Compositor CPU Full | 18.25 | 21.25 |
| Compositor GPU Full | 19.25 | 18.25 |
| Compositor GPU Auto | 14.75 | 18.50 |

The full bank took 11.3 ms at p95 across five distinct edits. Its derived
rate of 88.44 preparations per second passed the half-rate check in every
mode.

Measure visible white-point drag updates in Shading Material Preview using
the extension built from this checkout. Supply a fresh run ID for each
independent measurement.

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:white_drag_timing \
  -c "white_drag_timing.run_id=$(date -u +%s%N)" \
  -c "white_drag_timing.revision=$(sl log -r . -T '{node}')" --out /tmp/pg-white-drag
```

The full run uses a static 4K Linear Rec.2020 EXR and a software-rendered
viewport. It records five native drags and two instrumented traces, each
lasting ten seconds. The first valid trace supplies the source whites and
timing for two replay pairs. Each pair runs with the Gizmo open and closed,
alternating order between pairs. Replays submit delayed edits in order and
record actual input times. The FPS window stays fixed even when Blender
falls behind. Add `-c white_drag_timing.profile=smoke`
for one three-second drag, one trace and one replay pair.

Read `report.md` for median and range by mode, release settling and paired
differences (open minus closed). Preview FPS measures intervals between
distinct confirmed X11 pixel updates. Delivery FPS counts those updates over
the whole drag. The schema 2 `report.json` includes the extension hash,
revision, worker, accepted edits, superseded updates, preparation and
publication timings, and pixel evidence. Raw logs and traces are in
`sessions/`. Check `completed` before using a result. Missing final pixels
or a mismatch between replay and trace makes the run incomplete.

To record a white-point drag in your project, select the live Grade in the
Shading workspace and open the Shader Editor sidebar with **N**. In
**Perceptual Grade → Timing Recording**, click **Start Recording**, drag the
white point in the Linear Gizmo, then click **Stop & Save Recording**. The
recording includes Grade and Gizmo timings and the first Blender viewport draw
after publication. For compositor playback, select a compositor Grade in the
Compositor Node Editor and use the same controls while playing the timeline.
That recording includes frame callback cadence, add-on timing spans, any
compositor evaluation callbacks Blender emits, dependency-graph observations,
and the selected Grade's Bake and wrapper state. The frame residual indicates
work outside the measured add-on spans. It does not measure displayed-frame
rate. Compositor recordings include graph topology, node and image
datablock names, labels, image file paths, dimensions, and relevant node settings.
Review these project-specific details before sharing a recording.
If you cancel the save dialog, use **Save Recording** to export the same capture
later.

With a current compositor Grade and valid Bake Image, **Run Compositor Branch
Probe** compares live and baked output with both wrapper branches connected and
with the inactive input disconnected. It replays the same 35-frame range from
the current frame, skips five warm-up frames, records 30 measured frames per
condition, and rotates condition order across three passes. Playback and the
scene frame range are restored when the probe completes or is canceled. The
probe reports whole-compositor evaluation times when Blender emits evaluation
callbacks. Blender does not expose per-node compositor timings through the Python
API, and playback may provide no whole-compositor callbacks. Frame residuals and
dependency-graph observations remain recorded in that case.

Measure Grade preparation, texture upload and node-tree construction for
reset and adjusted Exposure and Input Midtones EV settings.

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:grade_preparation_timing_report --out /tmp/perceptual-grade-preparation
```

Measure installed Grade publications during continuous changes in a Shading
workspace with a sidebar and rendered viewport.

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:grade_update_timing_report --out /tmp/perceptual-grade-updates
```

This report records preparation, publication, UI heartbeat, and viewport draw
rates, plus resource identity checks and final settling. It has no performance
gate. Uploads exceeding 60/s do not by themselves establish visible 60 fps; the
report distinguishes these measurements. The bundled Linux display fixture
uses Mesa llvmpipe, so its GPU work executes on CPU cores.

Use `-c grade_update_timing.viewport=solid` to isolate publication and UI
work. The following regression test requests a native GUI render with a
pending adjustment.

```sh
buck2 test --remote-only //products/perceptual-grade-blender/tests:grade_render_preflight
```

Measure actual Shader slider updates against captured viewport pixels.

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:shader_display_timing_report --out /tmp/pg-shader-display
```

This on-demand benchmark drives the Exposure and Input Midtones EV sidebar widgets and
matches graded swatches in an external X11 capture. It records five fresh Blender
sessions, 100 isolated updates per control per session, and continuous drags.
It also applies synthetic scheduler plot pressure in Grade-only and dependent
Grade Stack fixtures. Those runs measure request replacement and Grade-to-pixel
latency, without calculating a vectorscope. The 100 ms scheduler service turn
does not promise Grade publication or matching pixels within 100 ms. The
[measurement contract](docs/performance/shader-display.md) explains timing
uncertainty and comparison against a compatible external report. Both native
slider tests require successful endpoint calibration and matching pixels from
the independent lut-fit previous model evaluator.

Measure Appearance Distribution's warmed calculation cost separately from its
full update latency.

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:appearance_distribution_timing_report --out /tmp/pg-appearance-calculation
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:appearance_distribution_e2e_timing_report --out /tmp/pg-appearance-e2e
```

The end-to-end report times each Input Midtones EV change through the first draw of
the matching current Appearance Distribution trace. Grade edits use the cached
pre-Grade input capture and bounded GPU evaluation, so the report requires zero
appearance capture jobs after each edit. It compares a Grade-only scene with one
containing a dependent Grade Stack and records source-capture and derived
evaluation timing separately. Capture worker timing spans are recorded in JSON,
and no performance threshold is applied.

The Blender 5.3.1 Linux worker used an AMD EPYC 7763 and Mesa llvmpipe for
the following historical measurements. Calculation includes the cached-pixel
transform, histogram and distribution. Edit-to-draw includes scheduling
and drawing on the software renderer.

| Workload | Samples | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: |
| Calculation, 96 × 64 | 100 | 21.9 | 24.7 |
| Calculation, 512 × 512 | 100 | 373.6 | 456.5 |
| Edit to current plot, Grade alone | 10 | 587.7 | 643.0 |
| Edit to current plot, dependent Stack | 10 | 629.0 | 683.0 |

Measure comparable Compositor dragging against the live Viewer display.

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:compositor_display_timing_report --out /tmp/pg-compositor-display
```

This drag-only benchmark uses a 438 × 841 image, GPU/AUTO Compositor, and the
same controls and timing definitions. Its [measurement contract](docs/performance/compositor-display.md)
describes the workload and how to supply a compatible Compositor report.

Check native timeline playback and exact convergence on stop for Exposure and
Input Midtones EV in the Shader viewport and Compositor Viewer.

```sh
buck2 test --remote-only //products/perceptual-grade-blender/tests:playback_display_native
```

The `shader_playback_timing` and `compositor_playback_timing` targets under
`tools/reports` build JSON reports with visible update rates from playback and
slider drags through the same Grade values.

Check interactive compositor pixels and automatic refresh on the installed
extension with:

```sh
buck2 test --remote-only //products/perceptual-grade-blender/tests:compositor_gui
```

This test uses a varying image and the live Viewer to exercise the GPU
Compositor's half-precision Auto path. It checks signed and HDR colors
against CPU Full using the RGB error
`max(abs(actual - expected)) / (1 + max(abs(expected)))` per pixel.
Alpha is checked separately. GPU Full has a limit of 0.0001. GPU Auto has
a limit of 0.02 within half-float range, with a tighter 0.01 check on
neutral exposure. The test checks out-of-range channels separately because
Auto can clip at ±65,504. Choose **Full** for critical highlight evaluation.

On the PG 0.1.3 Viewer probes, the largest in-range Auto error was 1.24%
in Blender 5.3.1 and 1.74% in 5.2.6 LTS. The 95th percentiles were
0.85% and 0.99% respectively. GPU Full peaked at 0.00050%
or less on both. The steep Highlights test expands a neutral input of
2,048 to about 4.75 million in CPU Full. Auto clipped this to 65,504
on both versions. These are measurements of the tested backends and
settings. They do not bound every GPU or Grade.

Measure continuous Input Midtones EV edits on a three-Grade Stack. The
report tracks preview and full LUT computation, helper submission, and
kernel publication through the final settings.

```sh
buck2 build --remote-only //products/perceptual-grade-blender/tools/reports:stack_lut_timing_report --out /tmp/perceptual-grade-stack-timing
```

## Build and verify

The extension ZIP uses `src/__init__.py` directly as its root entrypoint.
`application.py` composes the host callback router with Grade lifecycle, while
feature packages own Grade, Bake, interaction, and Vectorscope functionality.
Feature-owned runtime code and state-machine policies are packaged alongside
those features. Shared kernel and runtime dependencies remain separate
root-level packages in the archive. See [ARCHITECTURE.md](ARCHITECTURE.md) for
the ownership map and the development path for new feature work.

The `node_templates` Buck target runs the canonical emitters in pinned Blender
5.2.6 and produces `kernel/node_templates.blend` and its runtime index
`kernel/node_templates.json`. Its 12 groups are
Shader and Compositor Grade kernels, one Stack topology per tree type, two
private bake wrappers, and six pending/error fallbacks for the supported
interfaces. Node-owned Grades use the same Grade templates with independent
parameter banks. Working-space-dependent Grade conversion rows and Stack basis
matrices are bound through runtime images alongside Stack LUT pixels and its
resolution configuration. Stack quality selects 33³ or 65³ runtime LUT/config
data without changing template topology. Live kernels and bake Images remain
runtime resources. Missing or incompatible assets produce a visible error and
the existing alpha-preserving magenta output.

The build-only structure report counts nodes and links for each generated
Grade and Stack kernel. The package test also checks pixel-dependent
scalar operations and weighted CPU and GPU costs for both Grade graphs.
These [static estimates](../../tools/ci/README.md#product-builds-proofs-and-tests)
describe the graph before backend optimization.

The installed product and installed tests consume those exact generated
resources. The long graph emitters live under `tools/template_build/` and are
available only to build tools and native emitter tests; they are absent from
the extension ZIP. The runtime keeps numerical preparation, resource loading,
binding, and existing publication policies. Template instantiation executes
inside the existing authorized publication effects and adds no policy machine.

To build just the shared template artifact, run

```sh
buck2 build --remote-only //products/perceptual-grade-blender:node_templates
```

For a policy change, follow the [Grade proof workflow](POLICY.md#working-on-a-grade-proof)
to check one claim and review any changes to the required proof inventory.
Build the ZIP and run the full policy and PG 0.1.4 proof checks from the
repository root. The tests below cover packaging, installed behavior,
numerical agreement with LUT-fit and the standard DCTL parity report.

```sh
buck2 build --remote-only --show-output '//products/perceptual-grade-blender:extension[zip]' \
  //products/perceptual-grade-blender:{verify_policies,pg01_proof}
buck2 test --remote-only --keep-going \
  //products/perceptual-grade-blender/tests:{package,installed,preparation,stack_cpu,dctl_pg01_parity}
```

For downstream development, `:install_workspace` replaces the contents of
the Git worktree at `~/workspace/perceptual-grade`, preserving only `.git`.
Use a dedicated worktree with no files you need to keep. To specify another
worktree, append `-- --destination PATH`.

```sh
buck2 run --remote-only //products/perceptual-grade-blender:install_workspace
```

## Sync the Blender extension downstream

Run the checked-in publisher from the Chromaticity checkout:

```sh
products/perceptual-grade-blender/tools/sync_downstream.sh
```

The script compares Chromaticity's latest GitHub `main` with the source SHA in
the latest downstream sync commit. It rejects an already-synced or divergent
source. It builds from the pinned upstream SHA, derives the package version
from that revision, installs into a temporary downstream clone, creates a
GPG-signed sync commit, and pushes it to downstream `main`. A newer upstream
SHA is recorded even when the resulting extension files are identical.

The script uses `gh` authentication and the GPG key configured in Sapling's
default signing settings. It requires `buck2`, `gh` authenticated as
`rei277hz`, Sapling, Git, GPG, and a terminal for pinentry. It does not use or
modify a separate downstream worktree. Downstream `main` must end at a sync
commit. A manual commit there stops the script for review.
