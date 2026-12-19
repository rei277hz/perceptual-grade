# Perceptual Grade for Blender

Grade and Grade Stack nodes appear in the Shader and Compositor Color Add
menus. Regular Grade nodes apply Linear, Warp, Tone, Adaptance and
Appearance, then decode to signed working RGB. Stack entries operate on
open-range color in either direction. A Grade or Stack node applies its
own Output once, after conversion back to the scene working space.
The Add menus provide one Grade entry. Right-click a Grade node and choose
**Convert to Node-Owned Grade** to give it independent settings and numeric keyframes
in Blender's native animation editors. All variants use the same Grade controls and preparation
model. Output stays editable even without a linked Grade or any Stack entries.

This is an alpha extension. Saved-file compatibility between alpha releases is
not guaranteed, and controls may change or be removed without migration. Back
up projects before upgrading and review older looks afterward.

The [Perceptual Grade handbook](../perceptual-grade-book/README.md) follows the
latest mathematical reference in English and Simplified Chinese, with HTML,
PDF, and EPUB editions. Its bilingual User Manual describes current Next
behavior.

Warp has six hue anchors. **Exposure** ranges from −0.5 to +0.5 stop.
Exact neutrals receive zero stops. At high saturation the response approaches
the full hue-interpolated exposure. **Neutral Protection** sets the
input modCAM16 saturation `C / |J_A|` where half the exposure applies.
This shared setting defaults to 0.25 and ranges from 0.05 to 1.
Raise it to protect more low-saturation colors. All five Warp Gizmo views
and the sidebar edit the same value, `warp_neutral_protection`. Existing
animation paths for the previous slider need to be updated manually.

The Warp panel exposes these controls for selected Stack entries as well.
Older files with exposure stops beyond ±0.5 evaluate at the nearest limit,
including animated frames.

Radial spread ranges from −100% to +150%, and perpendicular spread from −95% to +150%.
Radial hue offset ranges from −180° to +180°, and perpendicular hue offset from
−90° to +90°. Grade edits use certified per-grade limits. Dragging a
perpendicular diamond changes only the selected
anchor's perpendicular spread and hue offset. When the pointer reaches a
limit, the diamond slides along the reachable boundary for as long as it can
follow the drag. Each perpendicular slider adjusts its own value up to the
first limit.

Radial controls may push the immediate neighboring radial hue when required
to preserve invertibility. The maximum push is the selected hue movement times
`clamp(1 + radial spread / 100, 0, 1)`, measured from the drag's starting
settings. The cap is zero at −100% radial spread and reaches one-to-one at 0%
and above. Only the selected anchor and its immediate neighbor can change
shape settings. If this cap cannot preserve invertibility, the selected radial
edit clamps. Retracing unwinds adjustments. Release keeps them and Escape
restores the starting settings. The same rules apply to the Warp sliders.
The reference model proves that all six anchors can independently use ±10% spread,
±12° hue offsets and the full ±0.5-stop range simultaneously. Larger shape settings
are accepted when all six sectors pass the grade-specific certificate.

Tone requires strictly increasing input anchors. Shadows range from 0.01 to 50 nits,
Midtones from 0.1 to 202.4, and Highlights from 203.6 to 10000. White is fixed at 203 nits.
Fit ranges from −2 to +2, and Black Compression from 0 to 10 nits.

Adaptance adds a tint to every color at a given absolute achromatic lightness.
It interpolates the a/b offsets between Shadows, Midtones, White and Highlights.
The offset fades to zero at black and stays constant above Highlights.

Appearance applies Saturation Contrast around Saturation Pivot. Shadow Chroma and Highlight Chroma then apply their
adjustments in stops, weighted by lightness and saturation. Tone Crossover
Width ranges from 0.25× to 2× and defaults to 1×.

The **Appearance** sidebar finishes with three controls for hue-preserving
chroma compression. The settings belong to the Grade and travel with it
through ownership conversion and stacking.

| Control | Default | Range | Effect |
| --- | ---: | --- | --- |
| Chroma Compression Strength | 0 | 0–4 | Raise to compress chroma above the knee. Zero bypasses the shoulder. |
| Saturation Knee | 0.65 | 0–0.95 | Start compression at this point on the Appearance Distribution saturation axis. |
| Compression Slope | 0 | −1 to 1 | Positive values reduce absolute lightness during compression. Negative values raise it. |

Below `|J_A| = 60`, the slope eases smoothly to zero at black. From 60
upward, the selected slope continues through highlights without a cap.
The sidebar stops the slider you are moving when the absolute slope times
the decoded knee reaches 0.90. Check the interpolated values when animating
these controls. An invalid combination puts the Grade in its error state.

**Limit to Gamut** is on by default. In Linear Rec.709, Linear Rec.2020 or
ACEScg, it keeps the largest positive channel and clips negative channels to
zero. A nonpositive peak gives black. Disable it to keep signed RGB.

Raise **Cyan Limit** to soften the red channel as it approaches zero.
**Magenta** controls green and **Yellow** controls blue. Each uses the deficit
`1 − channel / peak`. The three channels can change independently, so hue
and lightness can shift. There is no upper gamut clamp.

| Control | Default | Range | Effect |
| --- | --- | --- | --- |
| Threshold | 0.8 | 0–1 | Deficit where the channel starts to lift |
| Limit | 1 | 1–2 | Deficit where the channel reaches zero |
| Roll-off | 1.2 | 0.5–4 | Shared curve shape. Higher values sharpen the transition. |

With Cyan Limit at 1.25, Cyan Threshold at 0.8 and a peak of 1, red starts
to lift below 0.2 and reaches zero at −0.25. Setting either control to 1
restores hard clipping for that channel.

Output stays on the individual node through Grade selection, unlinking and
ownership conversion. The controls are static even with Auto Key enabled.
Edits leave the shared Grade and Stack LUT unchanged. A bake records the
node's Output settings along with its other dependencies.

The [Output Gizmo](docs/GIZMO_DESIGN.md#output-chromaticity-diagram) plots
colored density on a CIE 1931 xy diagram. Drag the short cyan, magenta or
yellow tick from the working-space white point (Threshold 0) to the triangle
edge (1). Drag the long tick from the edge (Limit 1) to the dashed track's
end (2). The spacing follows the RGB mixture in xy. The outer track shortens to fit. Crowded ticks separate sideways,
with lines pointing back to their true positions.

The right column shows read-only values. Drag the logarithmic **Roll-off**
slider to the right to increase it. The notch marks 1.2. The sidebar and
Gizmo edit the same settings. During a drag, **R** resets the held control
and lets you continue. Release to confirm, or press Escape or right-click
to restore the original value.

**Affected Only** isolates compressed and clipped pixels in the diagram and
the selected node's live preview. With limiting off it shows the original
colors of pixels the stored settings would change. Other preview pixels
appear black with their original alpha. This temporary view starts off.

In Appearance Distribution, dragging across the left region scales the Cyan–Red and
Yellow–Blue Linear axis lengths together. One region width doubles or halves both
lengths. The right region adjusts Saturation Contrast. Vectorscope, Tone, and Appearance scopes analyze the
final Grade result, including the Linear vectorscope.

Preparation uses one frozen settings snapshot to produce the complete Grade.
Each Grade has two parameter banks, each containing one 512×1 RGBA32F image for
the Tone table, Linear and decode matrices, stage flags, Adaptance targets,
Appearance controls and Warp anchors. Shader and Compositor nodes
that share a Grade use the same banks. Publication validates the inactive bank
before switching the selector. File-load reconciliation checks the bank
bindings, reader markers, selector, and kernel schema. Failed updates revoke the
Grade output and show magenta while preserving alpha.

The private preparation loop retains one active preparation and one latest
pending settings snapshot for each shared Grade. Publications process one source
per timer turn. Renders, bakes, interface locks, and active compositor evaluation
defer ordinary bank writes. Render preflight reconciles the exact current Grade
before allowing rendering to continue.

A complete previous result can remain visible with an amber `Updating` indication.
Only the exact current kernel is ready for rendering. Render reconciliation joins
preparations asynchronously, then installs and validates kernels on the main thread;
preparation never waits for graph installation. Current failures produce a visible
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
Grade parameters are evaluated through the native Grade helper-image tree, and
Grade Stack parameters through its complete 65^3 LUT tree; per-node animated
Grade nodes intentionally have no Bake control.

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
contracts](../perceptual-grade-book/docs/book/src/development/next-policies.md#next-policy.bake),
including queue bounds, signature fencing, publication admission, and rollback.
Keep observable behavior changes consistent with that report and its
[`technical-report-audit.json`](../perceptual-grade-book/technical-report-audit.json)
evidence inventory. The Next `tests:technical_report_audit` Buck target checks
chapter coverage, policy references, and evidence paths; reviewers must also
compare the prose with the implementation. The audit tooling is build-only.

## Animated Grades

Add a regular Grade node, then right-click it and choose **Convert to Node-Owned
Grade** in either the Shader or Compositor editor. This copies the selected Grade's
Linear, Tone, and Color settings; an empty Grade node uses the default settings. Editing the
converted node does not change the original Grade datablock.

To return to shared settings, right-click the node and choose **Convert to
Datablock-Owned Grade**. This creates a new Grade datablock from the current frame's
values, including subframe evaluation. The new Grade is static, and the converted
node's Grade keyframes and drivers are removed. Undo restores the animated node;
converting back to node-owned later starts with the static values and no Grade
animation. Both conversions preserve the node's connections and layout.

Per-Node Grade settings animate on the scene timeline. Hover a numeric control in the
Shader or Compositor sidebar and press `I` to insert a keyframe, or use its right-click
menu. With Blender Auto Key enabled, changed settings are keyed when the slider gesture
ends. The curves belong to the containing Shader or Compositor node tree and appear in
the native Dope Sheet and Graph Editor when that tree is reachable from the scene.
The containing tree owns the animation: reusing a material or node group shares those
curves across its users and instances. Per-Node means each Grade node has its own
channels in the tree Action, not that each object or node-group instance has a separate
animation. During forward or reverse playback, a Per-Node Grade can display a
completed kernel from an earlier frame in the same playback session. The node
shows `Updating` while its kernel lags the playhead. Stopping playback or
scrubbing requests the exact settings at the selected frame. Native animation
renders require the exact full kernel for every output frame.
Regular Grade and Grade Stack controls do not support keyframes. The discrete
`peak_nits` control also remains static. Use Blender's F-curve controls to choose
interpolation and edit keyframes. Render
with Blender's native Render Animation command, including Ctrl+F12 or its F3
search result. The per-frame render handler prepares and verifies the full Grade
result before Blender continues each frame, for either image-sequence or movie
output. Shader Grade uses the evaluated Grade settings at the output frame's
exact time and holds that Grade fixed across the frame's motion-blur shutter
samples. Scene motion still receives Blender's native motion blur; Grade values
do not animate within that shutter interval. This is center-frame Grade
semantics, not per-sample Grade animation. Compositor Grade runs once after the
scene render and motion blur, using the exact output-frame time. The render
returns to the starting frame, subframe, and frame range when it finishes or
stops.

The installed motion-blur test compares animated Grade with a static copy made
from the same fractional output time. It checks both Shader and Compositor Grade
while confirming that scene motion still produces visible blur. It runs on each
available EEVEE or Cycles engine. Stable Blender 5.3.1 and LTS Blender 5.2.6
installed targets currently expose EEVEE only; Cycles coverage remains
outstanding:

```sh
buck2 test --remote-only //products/perceptual-grade-next-blender/tests:installed_motion_blur_conformance //products/perceptual-grade-next-blender/tests:installed_motion_blur_conformance_lts
```

The native regression pauses a real compositor worker, verifies that both banks
and the selector stay unchanged during the lease, then checks that publication
uses the same two image identities after the reader exits. It also verifies
intermediate Viewer output and final-value convergence during a CPU Compositor
slider drag. The dedicated vectorscope acceptance covers Exposure, the paired
Red/Cyan and Blue/Yellow balance rails, Tone Fit, and selected-peak reset
behavior:

```sh
buck2 test --remote-only //products/perceptual-grade-next-blender/tests:vectorscope_native
```

The default native fixtures are 128 × 96. Linux software-GPU results do not establish
behavior on macOS Metal; repeat the continuous-drag acceptance run in the user's
Blender environment.

The file-load regression reopens a saved file before real sidebar drags in
Material Preview, EEVEE Rendered, and Compositor. It checks that gesture observers
recover, complete lagging preparations publish during dragging, and release
converges to the final settings. It also covers deferred load recovery and
extension disable/re-enable. These checks validate gesture tracking and parameter
publication; they do not measure when changed pixels reach the display.

```sh
buck2 test --remote-only //products/perceptual-grade-next-blender/tests:gesture_reload_gui
```

For a per-setting comparison of the installed Shader and Compositor Grade trees,
build the benchmark from the repository root. Each run ID requests fresh samples.

```sh
buck2 build --remote-only //products/perceptual-grade-next-blender/tools/reports:grade_tree_benchmark \
  -c "grade_tree_benchmark.run_id=$(date -u +%s%N)" --out /tmp/pg-grade-tree
```

Open `/tmp/pg-grade-tree/report.md` for node counts by stage and auxiliary
function, helper image sizes, per-setting writes, and edit-to-publication costs
with scheduler waits excluded. The [benchmark guide](docs/performance/grade-tree.md)
describes the workload and how to update the baseline.

Measure full-image evaluation of the installed Grade and a matching passthrough
on five float32 Linear Rec.2020 image sizes, from 1024×1024 to 4096×4096.

```sh
buck2 build --remote-only //products/perceptual-grade-next-blender/tools/reports:full_image_grade_timing \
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
with `-c` to exercise the same modes at 64×48.

Measure interactive preview FPS during native Timeline playback with a static
Per-Node Grade enabled and with the same node muted through Blender's bypass.

```sh
buck2 build --remote-only //products/perceptual-grade-next-blender/tools/reports:preview_fps_timing \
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

Measure visible white-point drag updates in Shading Material Preview using
the extension built from this checkout. Supply a fresh run ID for each
independent measurement.

```sh
buck2 build --remote-only //products/perceptual-grade-next-blender/tools/reports:white_drag_timing \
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

The Grade preparation, texture upload and node-tree construction benchmark
needs a fixture update. It currently requests fractional Tone Fit values
outside the supported integer choices from −2 to 2.

```sh
buck2 run --remote-only //products/perceptual-grade-next-blender/tools/reports:grade_preparation_timing -- --output-dir /tmp/perceptual-grade-preparation
```

Measure installed Grade publications during continuous changes in a Shading
workspace with a sidebar and rendered viewport:

```sh
buck2 run --remote-only //products/perceptual-grade-next-blender/tools/reports:grade_update_timing -- --output-dir /tmp/perceptual-grade-updates --stage both
```

This report records preparation, publication, UI heartbeat, and viewport draw
rates, plus resource identity checks and final settling. It has no performance
gate. Uploads exceeding 60/s do not by themselves establish visible 60 fps; the
report distinguishes these measurements. The bundled Linux display fixture
uses Mesa llvmpipe, so its GPU work executes on CPU cores.

Use `--viewport solid` to isolate publication and UI work from the rendered
viewport, and `--verify-render-preflight` to additionally invoke a native GUI
render with a pending adjustment. The latter is also a regression test:

```sh
buck2 test --remote-only //products/perceptual-grade-next-blender/tests:grade_render_preflight
```

Measure actual Shader slider updates against captured viewport pixels with:

```sh
buck2 run --remote-only //products/perceptual-grade-next-blender/tools/reports:shader_display_timing -- --output-dir /tmp/pg-shader-display
```

This on-demand benchmark drives the Exposure and Tone Fit sidebar widgets and
matches graded swatches in an external X11 capture. It records five fresh Blender
sessions, 100 isolated updates per control per session, and continuous drags.
It also applies synthetic scheduler plot pressure in Grade-only and dependent
Grade Stack fixtures. Those runs measure request replacement and Grade-to-pixel
latency, without calculating a vectorscope. The 100 ms scheduler service turn
does not promise Grade publication or matching pixels within 100 ms. The
[measurement contract](docs/performance/shader-display.md) explains timing
uncertainty and comparison against a compatible external report. Both native
slider tests have previously failed during endpoint calibration. Require a
successful calibration and matching pixels before using their timings.

Measure Appearance Distribution's warmed calculation cost separately from its
full update latency:

```sh
buck2 run --remote-only //products/perceptual-grade-next-blender/tools/reports:appearance_distribution_timing -- --output-dir /tmp/pg-appearance-calculation
buck2 run --remote-only //products/perceptual-grade-next-blender/tools/reports:appearance_distribution_e2e_timing -- --output-dir /tmp/pg-appearance-e2e
```

The end-to-end fixture still generates fractional values for the integer
Tone Fit property. Its workload needs updating before measuring current
latency. The report times each Tone Fit value change through the first draw of
the matching current Appearance Distribution trace. Grade edits use the cached
pre-Grade input capture and bounded GPU evaluation, so the report requires zero
appearance capture jobs after each edit. It compares a Grade-only scene with one
containing a dependent Grade Stack and records source-capture and derived
evaluation timing separately. Capture worker timing spans are recorded in JSON,
and no performance threshold is applied.

Measure comparable Compositor dragging against the live Viewer display with:

```sh
buck2 run --remote-only //products/perceptual-grade-next-blender/tools/reports:compositor_display_timing -- --output-dir /tmp/pg-compositor-display
```

This drag-only benchmark uses a 438 × 841 image, GPU/AUTO Compositor, and the
same controls and timing definitions. Its [measurement contract](docs/performance/compositor-display.md)
describes the workload and how to supply a compatible Compositor report.

Check native timeline playback and exact convergence on stop for Exposure and
Tone Fit in the Shader viewport and Compositor Viewer:

```sh
buck2 test --remote-only //products/perceptual-grade-next-blender/tests:playback_display_native
```

The `shader_playback_timing` and `compositor_playback_timing` targets under
`tools/reports` build JSON reports with visible update rates from playback and
slider drags through the same Grade values.

Check interactive compositor pixels and automatic refresh on the installed
extension with:

```sh
buck2 test --remote-only //products/perceptual-grade-next-blender/tests:compositor_gui
```

This test uses a varying image and the live Viewer; final renders alone do not
exercise Auto's half-precision path. It checks CPU, GPU Full, and GPU Auto,
including signed/HDR colors and alpha. Auto uses the pixel-normalized error
`max(abs(actual - expected)) / (1 + max(abs(expected)))` with a 0.01 limit.

The continuous Stack Tone LUT benchmark needs updated helper and publication
probes. It expects `HelperStackJob.group` where the current job exposes
`handle`. Its installation and swap probes also need to forward the
`recovery` and `emergency` arguments used by the current runtime.

```sh
buck2 run --remote-only //products/perceptual-grade-next-blender/tools/reports:stack_lut_timing -- --output-dir /tmp/perceptual-grade-stack-timing
```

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

The build-only structure report records the node and link counts for each
generated Grade and Stack kernel.

The installed product and installed tests consume those exact generated
resources. The long graph emitters live under `tools/template_build/` and are
available only to build tools and native emitter tests; they are absent from
the extension ZIP. The runtime keeps numerical preparation, resource loading,
binding, and existing publication policies. Template instantiation executes
inside the existing authorized publication effects and adds no policy machine.

Build the shared template artifact with:

```sh
buck2 build --remote-only //products/perceptual-grade-next-blender:node_templates
```

Build the package and run the installed smoke test with:

```sh
buck2 build //products/perceptual-grade-next-blender:extension
buck2 test //products/perceptual-grade-next-blender/tests: --remote-only
buck2 run //products/perceptual-grade-next-blender:install_workspace
```

## Sync the Blender extension downstream

Run the checked-in publisher from the Chromaticity checkout:

```sh
products/perceptual-grade-next-blender/tools/sync_downstream.sh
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
