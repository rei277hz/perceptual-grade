# Perceptual Grade for Blender

Grade and Grade Stack nodes appear in the Shader and Compositor Color Add
menus. Regular Grade nodes apply Linear, Tone, and Stage 3 Color through the
product's `kernel` package. Each Grade Stack entry can apply or invert Linear,
Tone, and Color in any position. Adjacent entries with opposite directions pass
appearance values, composing different Linear transforms in CAT16 cone space
for an Inverse → Forward pair. Only a final Forward entry applies the AP1-D65
boundary mapping. A final Inverse entry returns recovered signed RGB.
The Stack bakes the ordered entries into progressive 33³/65³ GPU LUTs.
Both node types use shared static Grade datablocks.
The Add menus provide one Grade entry. Right-click a Grade node and choose
**Convert to Node-Owned Grade** to give it independent settings and numeric keyframes
in Blender's native animation editors. All variants use the same Grade controls and preparation
model. Regular Grade controls remain disabled until a Grade datablock is selected.

The [Perceptual Grade handbook](../perceptual-grade-book/README.md) follows the
latest mathematical reference in English and Simplified Chinese, with HTML,
PDF, and EPUB editions. Its bilingual User Manual describes current Next
behavior. Stage 2 supplies Tone, Black Compression, and Unified Chroma
controls. Stage 3B applies hue and chroma Warp, selective Adaptance, and
integrated Scale in the `(J_A, a, b)` chart. Warp hue displays the stored degree
offset with a fixed 4° minimum gap between handles. The existing Scale sliders
set local radial slopes from −8 to +8 stops. The real-valued chart map is
bijective before H–K export repair and output-boundary projection.
The Tone Gizmo edits its four Tone anchors, Fit, and Peak. Black Compression
and the Unified Chroma sliders are in the Stage 2 sidebar. Previously saved
Grades retain their four Tone anchors, Fit, Peak, and Warp settings. Retired
Input Black and Stage 3 tonal J/C values have no equivalent slider migration.

Tone remaps the neutral axis before applying Unified Chroma. **Saturation
Crossover** uses the same compressed coordinate as the HDR Color Picker.
For raw saturation `s = C/|J_A|`, its axis coordinate is
`u = s/sqrt(k²+s²)`, where `k = 34.09902169100728/75`. The numerator is the
fitted `K` from `//libraries/hdr-color-picker-core:radius_fit`. The slider ranges
from `0` to `0.99` and defaults to `0.5`. **C Tone Crossover** is normalized output
neutral J, where `1` means `J=100`. It ranges from `0.1` to `1.4` and defaults
to `0.45`. Shadow and Highlight Chroma meet at that output-lightness point.

Adaptance target sliders use 0.1 increments across −100 to +100 in each
opponent coordinate. Warp hue edits maintain at least
4° between cyclic target angles by pushing neighbors. Returning the initiating
handle restores its neighbors toward their saved positions until blocked. A
manual edit detaches only that handle. A new push transfers ownership using
its current position as the new baseline.
Claims persist through copy, conversion, save, and undo. Actual frame/subframe
changes expire per-node claims; shared Grade claims remain. Animated samples
resolve through the same immutable settings boundary for Grade and Stack,
without rewriting RNA or keyframes; Limited identifies raw/effective differences.
Tone Peak edits clear claims and revalidate hue and Adaptance together.
Settings-resolution schema 2 versions derived signatures independently of the
template and texture schemas. Authoring provenance never
enters those signatures; bake freshness still includes the raw control values.

A private asyncio loop owns the preparation schedulers. Each shared
Grade has one active preparation and one replaceable latest settings snapshot;
rapid edits do not enqueue a history of slider positions. Linear, Tone-table, and
boundary preparation run concurrently from one frozen Grade snapshot and join
before a complete prepared result can publish. Shader and Compositor share that
result, while Blender's main thread owns their separate kernel graphs and per-node
policy state.
The loop starts the newest successor as soon as active preparation finishes,
without waiting for Blender's publication timer.

A Grade appends its complete Linear/Tone/Color graph from the bundled native template
library once per tree type. Working-space-dependent output conversion is bound
through the parameter image. Each of two fixed banks owns four RGBA32F helper
images for scalar/Tone parameters, Web parameters, Web toes, and Adaptance
parameters. One complete bank is 5,276,304 bytes. The pair uses 10,552,608 bytes
(about 10.06 MiB), excluding the shared boundary image. All Shader and Compositor
nodes using one Grade share these banks. Every role of the inactive bank is
staged and checked in one admitted publication scope before the shared selector
switches. An unchanged role can reuse a candidate image with the matching clean
receipt. Bank identities remain fixed across edits, and independent Grades own
separate pairs.

Slots 0–256 contain the Tone endpoint value, slope, and curvature; slots 257–259
contain the Linear matrix's red/blue columns and neutral row sums; slots 260–261
contain the Tone scalars and domain; slots 262–264 contain the output conversion
matrix rows. Further slots carry Stage 3 flags, scalars, and field domains;
one texel holds the four tonal anchors. Parameter schema 7 uses the 512×1 scalar image
and two texels for Unified Chroma controls. Field layout schema 11 packs the
four Scale anchor rings into the Web atlas padding. The Adaptance field stores
two opponent targets in 65,536 cells in an 8193×8 RGBA32F image
(1,048,704 bytes per bank).
The Compositor selects each role's active image bank before sampling. Discrete
parameter texels use nearest sampling. Continuous fields use one native bilinear
read at the selected record's row center.
The boundary texture and viewing constants remain shared across working spaces.
Publication packs a complete inactive bank before changing the marked selector.
A failed transaction restores the previous selector and metadata; any failure to
restore or deliver closes the Grade output visibly. File-load reconciliation
checks both bank bindings, reader markers, selector agreement, and kernel schema
before accepting restored data. If the active bank fails its content receipt,
recovery first revokes the Grade output and proceeds to rewrite both banks only
after the fail-closed receipt succeeds.

Adaptance evaluates a direct rational approximation to its monotone quintic
inverse. A positive divided difference reconstructs travel without subtracting
nearly equal opponent coordinates. The development fitter records closed-domain
residual bounds and float32 diagnostics. Its native quality report compares the
candidate with the previous 24-round solver in otherwise identical Grade graphs
through the pinned ACES 2 HDR1000 Rec.2020/PQ display. Admission allows at most
one fractional 10-bit code of signed worsening and requires finite output,
alpha preservation, and unchanged validity and saturation semantics. Independent
scene-linear RGB, local Adaptance error, and reconstructed AP1 containment are
reported as diagnostics. Live GPU Auto also requires a binary16 precision
witness; reconstructed containment has no numeric acceptance threshold.

```sh
buck2 build --remote-only //products/perceptual-grade-next-blender/tools/adaptance_fit:coefficients
buck2 build --remote-only //products/perceptual-grade-next-blender/tools/adaptance_quality:cpu_full
buck2 build --remote-only //products/perceptual-grade-next-blender/tools/adaptance_quality:software_gpu_full
buck2 build --remote-only //products/perceptual-grade-next-blender/tools/adaptance_quality:live_auto_full
```

Compositor Grade graphs retain the Scene's GPU Auto or Full precision selection.
Stage 3B carries `J_A` explicitly and reconstructs signed energy divided by 4096
after Scale. H–K export repair then uses that state and the frozen post-Tone
reference energy. The explicit `J_A` avoids losing small nonzero values when
squared energy rounds to zero under GPU Auto precision.
When all authored Color families are inactive and H-K is provably inactive
(`J_A >= 0` or reflected `H < 0`), output projection can retain Tone's raw
response basis. It still checks actual AP1 cube legality and endpoint policy.
For that legal identity path, uniform output-conversion rows are composed with
the cone-to-AP1 matrix before spatial decode, avoiding an extra half-precision
AP1 image. Active Color always uses its actual transformed coordinates.
If the primary projected decode is illegal, the Compositor path tries one
radius multiplied by `0.99609375`; only an actually legal retry is accepted
before the existing interior-neutral fallback. A legal primary result is
unchanged. Generic full-Grade and Stack default paths keep their prior behavior.
The output router checks original source RGB, the final Stage 3
carrier, and projected RGB. Observed nonfinite or representational-edge values
select magenta with alpha preserved; accepted output pixels are unchanged.
This check does not certify every finite intermediate's accuracy. Finite
saturation is a separate diagnostic. CPU and GPU Full retain full-precision
accuracy gates; Auto previews allow half-precision rounding.
Remote live acceptance passed in build `252b9488-83c2-49de-8943-8f509bc7e8f0`:
the installed Viewer fixture took 61.382 s, including 16 exercise frames,
12 automatic updates, signed/HDR/nonfinite colors, alpha, two reload-repair
frames, and normal exit. Its limits remain 0.01 for Auto and `1e-4` for Full.
The source carrier gate passed 18 live evaluations in 226.453 s and all five
transport checks passed. These are correctness-fixture timings.

Foreground publications coalesce to the newest complete result per source and
process one source per timer turn, with no preview frequency cap or settle delay.
Render, bake, interface locks, and active compositor evaluation defer ordinary
bank writes. Publication is admitted when native evaluation is quiescent or
inside an exclusive render preflight with its worker parked before evaluation.
The newest prepared result can then replace the inactive bank and switch the
selector. The bank policy requires this admission receipt before it authorizes
staging, and stable image bindings remain intact throughout publication.

Blender's public job notifications provide admission checks, not a universal lock
against native image readers. A render worker waits at its pre-evaluation callback
while a foreground timer performs exact reconciliation; synchronous main-thread
renders use the same scoped preflight directly. Kernel readiness and Viewer
completion are separate: a newly bound kernel can be current while the display
still carries an updating indication until its evaluation completes.

Stack LUT preparation runs in a private Blender GPU helper. Each helper job
dispatches its 33³ preview and 65³ refinement back-to-back, with a private output
texture per quality. A continuous pointer drag can install the matching preview
while the helper continues; at most one latest Stack snapshot waits behind active
work. Direct value entry requests only the final 65³ cube. The main thread polls
helper receipts asynchronously, so GPU dispatch and texture readback do not block
Blender's UI thread. A matching 33³ result remains marked as a preview until the
full cube installs. A visible Compositor Viewer keeps the Stack's updating
indicator until it finishes evaluating that full cube.

When a Stack LUT uses finite inverse approximations outside tolerance, the node
warns how many vertices of the displayed LUT are affected and reports the worst
error as a multiple of tolerance.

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
available EEVEE or Cycles engine. Stable Blender 5.3.0 and LTS Blender 5.2.5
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

Compare visible white-point drag updates in Shading Material Preview with the
archived `perceptual_grade_next-v56.zip` at the repository root.

```sh
buck2 build --remote-only //products/perceptual-grade-next-blender/tools/reports:white_drag_timing \
  -c "white_drag_timing.run_id=$(date -u +%s%N)" \
  -c "white_drag_timing.revision=$(sl log -r . -T '{node}')" --out /tmp/pg-white-drag
```

`report.md` and `report.json` include preview FPS from matching X11 pixels,
timings for Grade preparation and texture publication, and matched white-point
replays with and without the Gizmo. Both ZIPs use the same static 4K Linear
Rec.2020 EXR and software-rendered viewport. Set `white_drag_timing.profile=smoke`
for shorter runs of the same cases.

To record a white-point drag in your project, select the live Grade in the
Shading workspace and open the Shader Editor sidebar with **N**. In
**Perceptual Grade → Timing Recording**, click **Start Recording**, drag the
white point in the Linear Gizmo, then click **Stop & Save Recording**. Send the
exported JSON for analysis. The recording includes Grade and Gizmo timings and
the first Blender viewport draw after publication. It does not contain project
paths, names, or pixels. If you cancel the save dialog, use **Save Recording**
to export the same capture later.

Measure Grade preparation, texture upload, and node-tree construction with:

```sh
buck2 run //products/perceptual-grade-next-blender/tools/reports:grade_preparation_timing -- --output-dir /tmp/perceptual-grade-preparation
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
uncertainty, required environment compatibility, and how to update the baseline.
Rerun it before changes that can affect Shader updates. Timing regressions warn;
incorrect or incomplete pixel observations fail the measurement.

Measure Appearance Distribution's warmed calculation cost separately from its
full update latency:

```sh
buck2 run --remote-only //products/perceptual-grade-next-blender/tools/reports:appearance_distribution_timing -- --output-dir /tmp/pg-appearance-calculation
buck2 run --remote-only //products/perceptual-grade-next-blender/tools/reports:appearance_distribution_e2e_timing -- --output-dir /tmp/pg-appearance-e2e
```

The end-to-end report times each Tone Fit value change through the first draw of
the matching current Appearance Distribution trace. Grade edits use the cached
pre-Grade input capture and bounded GPU evaluation, so the report requires zero
appearance capture jobs after each edit. It compares a Grade-only scene with one
containing a dependent Grade Stack and records source-capture and derived
evaluation timing separately. Capture worker timing spans are recorded in JSON,
and no performance threshold is applied.

Measure comparable Compositor dragging against the live Viewer display with:

```sh
buck2 run //products/perceptual-grade-next-blender/tools/reports:compositor_display_timing -- --output-dir /tmp/pg-compositor-display --baseline products/perceptual-grade-next-blender/docs/performance/compositor-display-baseline.json
```

This drag-only baseline uses a 438 × 841 image, GPU/AUTO Compositor, and the
same controls and timing definitions. Its [measurement contract](docs/performance/compositor-display.md)
describes the workload and the separate Compositor baseline.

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

Measure continuous Stack Tone LUT publication with:

```sh
buck2 run //products/perceptual-grade-next-blender/tools/reports:stack_lut_timing -- --output-dir /tmp/perceptual-grade-stack-timing
```

The extension ZIP uses `src/__init__.py` directly as its root entrypoint.
`application.py` composes the host callback router with Grade lifecycle, while
feature packages own Grade, Bake, interaction, and Vectorscope functionality.
Feature-owned runtime code and state-machine policies are packaged alongside
those features. Shared kernel and runtime dependencies remain separate
root-level packages in the archive. See [ARCHITECTURE.md](ARCHITECTURE.md) for
the ownership map and the development path for new feature work.

The `node_templates` Buck target runs the canonical emitters in pinned Blender
5.2.5 and produces `kernel/node_templates.blend`, its runtime index
`kernel/node_templates.json`, and `kernel/grade_stack.glsl`. Its 12 groups are
Shader and Compositor Grade kernels, one Stack topology per tree type, two
private bake wrappers, and six pending/error fallbacks for the supported
interfaces. Node-owned Grades use the same Grade templates with independent
parameter banks. Working-space-dependent Grade conversion rows and Stack basis
matrices are bound through runtime images alongside Stack LUT pixels and its
resolution configuration. Stack quality selects 33³ or 65³ runtime LUT/config
data without changing template topology. Live kernels and bake Images remain
runtime resources. Missing or incompatible assets produce a visible error and
the existing alpha-preserving magenta output.

The generated Grade Shader and Compositor kernels contain 1,706 and 2,824
nodes, with 3,030 and 5,115 links, respectively. The Stack kernels contain 214
and 238 nodes, with 320 and 356 links. The detailed structure report is a
build-only asset.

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
