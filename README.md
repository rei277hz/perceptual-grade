# Perceptual Grade for Blender

Perceptual color grading in ACES 2 JMh.

**Beta · Blender 5.2 or later**. Back up your projects before upgrading.
Controls, animation paths and saved settings can change without automatic
migration.

## Install and start grading

1. In Blender’s **Preferences → Get Extensions** menu, choose **Install from Disk**
   and select the [Blender extension ZIP](https://github.com/rei277hz/perceptual-grade/releases).
2. In the Shader Editor or Compositor, choose **Add → Color → Grade**.
   Connect a scene-linear color input and use the node’s color output.
3. Select the node and click **New Grade** or choose an existing Grade.
   Press **N** to open the sidebar, then select **Perceptual Grade**.
4. Click the pencil on the node to open the **Gizmo**. Drag the handles
   in the plots to edit the Grade. Click the pencil again to close it.

The supported scene working spaces are Linear Rec.709, Linear Rec.2020 and
ACEScg. The extension handles white adaptation automatically.

## Work with Grades

- Reuse a Grade to keep edits in sync across nodes. For independent edits,
  right-click the node and choose **Convert to Node-Owned Grade**.
- Use **Grade Stack** to combine forward and inverse Grades. The Stack
  samples the result into a LUT, so small interpolation differences are possible.
- Adjust **Output** on each node. Gamut Compression is enabled by default,
  and Clip Negative is a separate switch. Output applies once after the Grade
  or Stack.

The Blender extension and the
[DaVinci Resolve DCTL](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-dctl/README.md)
share the [PG 0.1.5 grading model](https://github.com/rei277hz/chromaticity/blob/main/libraries/perceptual-grade-lut-fit/README.md#evaluate-the-reference-grade).

[Full Blender guide](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/README.md)
· [Gizmo controls](https://github.com/rei277hz/chromaticity/blob/main/products/perceptual-grade-blender/docs/GIZMO_DESIGN.md)
· [Report an issue](https://github.com/rei277hz/perceptual-grade/issues)

Copyright © 2026–2027 Rei277Hz. The extension is licensed under
[GNU GPL version 3 or later](https://www.gnu.org/licenses/gpl-3.0.html).
