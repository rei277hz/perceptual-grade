"""Portable preparation of Color parameters, independent of the Grade products.

Only parameter functions are sampled. Pixel coordinates, radial operations,
signed energy and both export guards remain native arithmetic.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from time import perf_counter_ns
from types import MappingProxyType
import numpy as np

from ..color_core import linear as color_linear
from ..color_core.modcam16 import encode_cones, eccentricity, INVERSE, GAMMA
from .settings import ColorSettings
from .tables import readonly
from .layouts import (FIELD_CELLS, LAYOUT_SCHEMA, WEB_GRID_HEIGHT_CELLS,
                      WEB_GRID_HUE_CELLS, WEB_PARAMETER_ROWS,
                      segment_cells, packed_shape, supported_cells)

COLOR_TABLE_ERROR_LIMIT = 1e-5
FLOAT_MAX = float(np.finfo(np.float32).max)
TAU = 2 * math.pi


def _validate_color_schema(color):
    """Reject obsolete prepared topology while allowing offline grid studies."""
    if (getattr(color, 'layout_schema', None) != LAYOUT_SCHEMA
            or hasattr(color, 'adaptance_interior_table')
            or any(getattr(table, 'schema', None) != LAYOUT_SCHEMA for table in color.tables)):
        raise ValueError('Prepared Color layout schema is obsolete; prepare again and rebuild the tree')


def smoother(t):
    t = np.clip(np.asarray(t, dtype=np.float64), 0., 1.)
    return t*t*t*(10+t*(-15+6*t))


def cardinal_values(h, anchors, values):
    h, anchors, values = np.asarray(h, float), np.asarray(anchors), np.asarray(values)
    index = np.clip(np.searchsorted(anchors, h, side='right')-1, 0, len(anchors)-2)
    u = smoother((h-anchors[index])/(anchors[index+1]-anchors[index]))
    return values[index]+(values[index+1]-values[index])*u.reshape(u.shape+(1,)*(values.ndim-1))


def radial_attenuation(c, toe):
    c, toe = np.broadcast_arrays(np.asarray(c, float), np.asarray(toe, float))
    scale = np.maximum(c, toe)
    return (toe/scale)/np.sqrt(np.hypot((c/scale)**2, (toe/scale)**2))


def radial_coefficient(source, target, toe):
    a = radial_attenuation(source, toe)
    ratio = np.asarray(target)/source
    return np.where(ratio >= 1, 1+(ratio-1)/(1-a), (ratio-a)/(1-a))


def _toe(*radii):
    values = np.concatenate([.1*np.asarray(value) for value in radii], axis=-1)
    values = np.concatenate((np.full(values.shape[:-1]+(1,), 2.), values), axis=-1)
    minimum = np.min(values, axis=-1)
    return minimum/np.sum((minimum[..., None]/values)**8, axis=-1)**.125


@dataclass(frozen=True)
class WebGeometry:
    anchors: np.ndarray
    q: np.ndarray
    energy: np.ndarray
    radii: np.ndarray
    angles: np.ndarray


@lru_cache(maxsize=32)
def _web_geometry(anchors, reference):
    rays = np.array(((1, 0, 0), (1, 1, 0), (0, 1, 0),
                     (0, 1, 1), (0, 0, 1), (1, 0, 1)), float)
    cat = np.asarray(color_linear.CAT16)
    white = np.asarray(color_linear.xyz(color_linear.D65))
    matrix = np.asarray(color_linear.rgb_to_xyz('Linear Rec.709'))
    cones = np.broadcast_to(rays @ (cat @ matrix).T/(cat @ white), (4, 6, 3))
    heights = np.broadcast_to(np.asarray(anchors)[:, None], (4, 6))
    low, high = np.zeros_like(heights), np.ones_like(heights)
    for _ in range(64):
        below = encode_cones(cones*high[..., None], reference).q[..., 0] < heights
        if not np.any(below):
            break
        high = np.where(below, high*2, high)
    else:
        raise ValueError('Rec.709 rays cannot reach requested web height')
    for _ in range(64):
        middle = (low+high)/2
        below = encode_cones(cones*middle[..., None], reference).q[..., 0] < heights
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    state = encode_cones(cones*((low+high)/2)[..., None], reference)
    radii = np.hypot(state.q[..., 1], state.q[..., 2])
    angles = np.unwrap(np.arctan2(state.q[..., 2], state.q[..., 1]), axis=-1)
    if np.any(np.diff(angles, axis=-1) <= 0) or np.any(angles[:, -1] >= angles[:, 0]+TAU):
        raise ValueError('Rec.709 handles do not have strict cyclic hue order')
    return WebGeometry(readonly(anchors), readonly(state.q), readonly(state.ja*abs(state.ja)),
                       readonly(radii), readonly(angles))


def web_geometry(anchors, reference):
    """Share the Rec.709 ray solve between settings resolution and field preparation."""
    value = _web_geometry(tuple(float(anchor) for anchor in anchors), float(reference))
    return WebGeometry(value.anchors.view(), value.q.view(), value.energy.view(),
                       value.radii.view(), value.angles.view())


def response_transform(response, gain):
    r, m = np.broadcast_arrays(np.asarray(response, float), np.asarray(gain, float))
    t = np.minimum(abs(r)/400., 1.)
    result = r*(m/((1-t)+m*t))
    outside = abs(r) > 400.
    if np.any(outside):
        root = np.sqrt(abs(r[outside])/400.-1)
        u = root*(2*root/(np.hypot(1., 2*root)+1))
        z = u/m[outside]
        result = np.array(result, copy=True)
        result[outside] = np.sign(r[outside])*400*(1+z+z*z)
    return np.where(m == 1., r, result)


def adaptation_log_gains(targets, anchors, aw):
    targets = np.asarray(targets, float)
    r0 = aw/3.05*(np.asarray(anchors)/100.)**(1/GAMMA)
    if np.any(r0 >= 400.):
        raise ValueError('Adaptance calibration anchors exceed physical response range')
    angle = np.arctan2(targets[:, 1], targets[:, 0])
    opponent = targets*(aw/(1204*eccentricity(angle)))[:, None]
    target = r0[:, None]+opponent @ INVERSE[:, 1:].T
    if np.any(target <= 0) or np.any(target >= 400):
        raise ValueError('Neutral target requires positive cone responses below 400')
    logs = np.log(target)-np.log(400-target)-np.log(r0[:, None])+np.log(400-r0[:, None])
    return np.where(np.all(targets == 0, axis=-1)[:, None], 0., logs)


@dataclass(frozen=True)
class PreparedColor:
    settings: ColorSettings
    anchors: np.ndarray
    high: float
    reference: float
    aw: float
    log_gains: np.ndarray
    geometry: WebGeometry | None
    web_table: object = None
    web_toe_table: object = None
    adaptance_table: object = None
    full_fields: bool = False
    layout_schema: int = LAYOUT_SCHEMA

    @property
    def tables(self):
        return tuple(value for value in (self.web_table, self.web_toe_table, self.adaptance_table)
                     if value is not None)

    @property
    def adaptance_active(self): return bool(np.any(self.settings.adaptance))
    @property
    def web_active(self): return self.settings.web.active
    @property
    def active(self):
        return self.adaptance_active or self.web_active

    def finite_bounds(self, post_tone_h_bound):
        """Conservative absolute stage bounds; optimization only, never admission.

        Source-ratio intervals retain the correlation between input chroma and
        Adaptance reach. Each interval uses conservative endpoint bounds,
        including zero and the unbounded tail. Failure to establish a small
        range keeps native saturation operations; it never rejects controls.
        """
        h0 = max(0., float(post_tone_h_bound))
        if self.active:
            return dict(H=math.inf, C=math.inf, energy=math.inf, response=math.inf,
                        parameter=math.inf, small_arithmetic=False,
                        **dict.fromkeys(('pre_adaptance_H', 'pre_adaptance_C',
                                         'pre_adaptance_energy', 'input_response',
                                         'transformed_response', 'post_adaptance_H',
                                         'post_adaptance_C', 'post_adaptance_energy'), math.inf))
        try:
            h = h0
            web_gain, scale = 1., 1.
            for field in ('log_chroma', 'log_scale'):
                values = np.asarray(getattr(self.settings.web, field))
                bound = max(1., math.exp2(float(values.max()))/.9) if np.any(values) else 1.
                if field == 'log_chroma':
                    web_gain = bound
                else:
                    scale = bound
            c = h0*h0/66.*web_gain
            b = math.sqrt(66*c)
            e = (h+b)*(h+3*b)
            intermediate = dict(pre_adaptance_H=h, pre_adaptance_C=c, pre_adaptance_energy=e,
                                input_response=0., transformed_response=0.)
            response = 0.
            if self.adaptance_active:
                # Triangle bound on the four sine/cosine harmonic pairs.
                rho = sum(math.hypot(a, b) for a, b in
                          ((.0582, .1475), (.0258, .0308), (.1347, .0385), (.0289, .0096)))
                opponent = float(np.max(np.hypot(INVERSE[:, 1], INVERSE[:, 2])))
                low = min(0., float(np.min(self.log_gains)))
                high = max(0., float(np.max(self.log_gains)))
                if self.adaptance_table is not None:
                    low = min(low, float(np.min(self.adaptance_table.pixels[..., :3])))
                    high = max(high, float(np.max(self.adaptance_table.pixels[..., :3])))
                lower = np.minimum(0., np.minimum(np.min(self.log_gains, axis=0),
                                                  -2*np.max(self.log_gains, axis=0)))
                normalization = 3.05/math.fsum(weight*math.exp(float(value))
                                               for weight, value in zip((2., 1., .05), lower))
                # Native linear sampling stays in the stored log-k hull. Its
                # exact bound avoids pairing an exterior normalization limit
                # with unrelated low-H calibration gains.
                if self.adaptance_table is not None:
                    normalization = math.exp(max(0., float(np.max(self.adaptance_table.pixels[..., 3]))))
                half = self.settings.adaptance_half_saturation
                limits = np.r_[0., np.exp2(np.linspace(-24., 24., 193)), math.inf]
                input_bound = transformed_bound = response = 0.
                for left, right in zip(limits[:-1], limits[1:]):
                    # u=C0/abs(J_A0), so C0<=min(u_upper*H0,H0²/66).
                    c0 = h0*h0/66. if math.isinf(right) else min(right*h0, h0*h0/66.)
                    ch = c0*web_gain
                    bb = math.sqrt(66*ch)
                    ee = (h0+bb)*(h0+3*bb)
                    incoming = self.aw/3.05*(math.sqrt(ee)/100.)**(1/GAMMA)+self.aw/(1204*(1-rho))*opponent*ch
                    unit = max(half, left)
                    a4, c4 = (half/unit)**4, (left/unit)**4
                    reach = a4/(a4+c4)
                    # Responses within the physical range stay within400; for an exterior
                    # response only gains below1 can increase its magnitude.
                    transformed = (min(400., incoming*math.exp(reach*high)) if incoming <= 400.
                                   else incoming*math.exp(-2*reach*low))
                    input_bound = max(input_bound, incoming)
                    transformed_bound = max(transformed_bound, transformed)
                    response = max(response, transformed*normalization**reach)
                intermediate['input_response'] = input_bound
                intermediate['transformed_response'] = transformed_bound
                j = 100*(3.05*response/self.aw)**GAMMA
                e = j*j
                raw_opponent = math.hypot(24/11, 4/9)*response
                c = 1204*(1+rho)/self.aw*raw_opponent
                h = math.sqrt(e+66*c)
            intermediate.update(post_adaptance_C=c, post_adaptance_H=h, post_adaptance_energy=e)
            e *= scale*scale
            c *= scale
            h = max(h, math.sqrt(e+66*c))
            parameters = max((float(np.max(abs(table.pixels))) for table in self.tables), default=0.)
            peak = max(h, c, e, response, parameters, h0*h0)
            return dict(**intermediate, H=h, C=c, energy=e, response=response, parameter=parameters,
                        small_arithmetic=math.isfinite(peak) and peak <= 2.**28)
        except (OverflowError, ValueError):
            return dict(H=math.inf, C=math.inf, energy=math.inf, response=math.inf,
                        parameter=math.inf, small_arithmetic=False,
                        **dict.fromkeys(('pre_adaptance_H', 'pre_adaptance_C', 'pre_adaptance_energy',
                                         'input_response', 'transformed_response', 'post_adaptance_H',
                                         'post_adaptance_C', 'post_adaptance_energy'), math.inf))

    def adaptance_targets(self, h):
        h = np.asarray(h, float)
        targets = cardinal_values(h, self.anchors, np.asarray(self.settings.adaptance))
        return targets * smoother(h / self.anchors[0])[..., None]

    def web_parameters(self, h):
        if self.geometry is None:
            raise ValueError('An inactive web has no prepared geometry')
        h = np.asarray(h, float)
        if not np.isfinite(h).all():
            raise ValueError('Web tonal height must be finite')
        def blend(values):
            return cardinal_values(h, self.anchors, values)
        angles = blend(self.geometry.angles)
        radii = np.exp(blend(np.log(self.geometry.radii)))
        target_angles = angles+np.deg2rad(blend(self.settings.web.hue_degrees))
        gaps = np.diff(np.concatenate((target_angles, target_angles[..., :1]+TAU), axis=-1), axis=-1)
        if (np.any(gaps < np.deg2rad(4.) - 1.e-8)
                or not np.isfinite(target_angles).all()):
            raise ValueError('Web target hues must preserve a 4 degree cyclic gap')
        return dict(angles=angles, radii=radii, target_angles=target_angles,
                    chroma_stops=blend(self.settings.web.log_chroma),
                    scale_stops=blend(self.settings.web.log_scale))

    def web_toes(self, h):
        """Exact positive toe fields without unrelated angular preparation."""
        h = np.asarray(h, float)
        radii = np.exp(cardinal_values(h, self.anchors, np.log(self.geometry.radii)))
        toe = _toe(radii)
        return np.stack((toe, toe, toe), axis=-1)


@dataclass(frozen=True)
class ColorTable:
    """RGBA parameter rows with hardware-linear lookup at floating pixel X.

    ``fields`` maps a named scalar/vector field to (row, channel) pairs. Native
    evaluation uses the public coordinate mapping, then multiplies by cells.
    Endpoints include analytic constant/asymptotic tails.
    """
    name: str
    cells: int
    pixels: np.ndarray
    fields: object
    mapping: str
    domain: float
    max_error: float | None
    probe_count: int | None
    angular_row: int = 5
    radial_row: int = 17
    scales: object = None
    field_errors: object = None
    max_pointwise_error: float | None = None
    max_mapper_error: float | None = None
    segment_cells: int = 8192
    segments: int = 1
    schema: int = LAYOUT_SCHEMA
    semantic_rows: int = 0
    relative_columns: tuple = ()
    absolute_columns: tuple = ()
    relative_interpolation_limit: float = 0.
    absolute_interpolation_limit: float = 0.
    max_relative_interpolation_error: float | None = None
    max_relative_mapper_error: float | None = None
    max_absolute_interpolation_error: float | None = None

    audit_witness: object = None
    audit_candidates: tuple = ()
    audit_complete: bool = False

    @property
    def memory_bytes(self): return self.pixels.nbytes

    def coordinate(self, h, aw=None, dtype=np.float32):
        h = np.maximum(dtype(0), np.asarray(h, dtype=dtype))
        if self.mapping == 'linear':
            return np.minimum(h/dtype(self.domain), dtype(1))
        if aw is None:
            raise ValueError('Compact Adaptance sampling requires aw')
        s = dtype(math.sqrt(aw/(3.05*400)))*np.power(h/dtype(100), dtype(1/(2*GAMMA)))
        return s/(dtype(1)+s)

    def evaluate(self, coordinate, dtype=np.float32):
        """Simulate packed float32 linear sampling; returns (..., rows, RGBA)."""
        coordinate = np.clip(np.asarray(coordinate, dtype=dtype), dtype(0), dtype(1))
        p = coordinate*dtype(self.cells)
        segment = np.minimum(np.floor(p/dtype(self.segment_cells)).astype(np.int64), self.segments-1)
        local = p-segment.astype(dtype)*dtype(self.segment_cells)
        index = np.minimum(np.floor(local).astype(np.int64), self.segment_cells-1)
        u = (local-index.astype(dtype))[..., None, None]
        rows = self.semantic_rows or self.pixels.shape[0]//self.segments
        data = self.pixels[:rows*self.segments].reshape(rows, self.segments, self.segment_cells+1, 4).astype(dtype, copy=False)
        # Advanced indices lead the result, followed by semantic row and RGBA.
        data = np.transpose(data, (1, 2, 0, 3))
        return data[segment, index]+(data[segment, index+1]-data[segment, index])*u

    def field(self, name, coordinate, dtype=np.float32):
        values = self.evaluate(coordinate, dtype)
        locations = self.fields[name]
        result = np.stack([values[..., row, channel] for row, channel in locations], axis=-1)
        return result[..., 0] if len(locations) == 1 else result


def _field_layout(spec):
    return MappingProxyType({name: tuple((int(index)//4, int(index)%4) for index in indices)
                             for name, indices in spec.items()})


def _compact_height(x, aw):
    x = np.asarray(x, float)
    s = np.divide(x, 1-x, out=np.full_like(x, np.inf), where=x < 1)
    return 100*np.power(s/math.sqrt(aw/(3.05*400)), 2*GAMMA)


def _table_probes(cells, knots):
    probes = np.unique(np.r_[np.linspace(0., 1., cells*8+1), knots,
                             np.nextafter(knots, 0.), np.nextafter(knots, 1.)])
    center = probes.astype(np.float32)
    previous = np.nextafter(center, np.float32(-np.inf)).astype(float)
    following = np.nextafter(center, np.float32(np.inf)).astype(float)
    low = np.nextafter((previous+center.astype(float))/2, center.astype(float))
    high = np.nextafter((following+center.astype(float))/2, center.astype(float))
    return np.unique(np.clip(np.r_[probes, low, high], 0., 1.))


def _generate_field(name, evaluator, fields, mapping, domain, knots=(), scales=None, min_cells=2048,
                    relative_columns=(), relative_limit=1e-6, absolute_columns=(), absolute_limit=3e-6,
                    max_cells=131072, *, cells=None, fixed_texels=None):
    """Generate one fixed field. No resolution search or dense accuracy gate."""
    cells = FIELD_CELLS[name] if cells is None else int(cells)
    if cells not in supported_cells(name):
        raise ValueError('Unsupported fixed field cell count')
    fields = _field_layout(fields)
    values = np.asarray(evaluator(np.linspace(0., 1., cells+1)), float)
    if values.ndim != 2 or values.shape[1] % 4:
        raise ValueError('Color field evaluator must return packed RGBA rows')
    saturated = np.clip(values, -FLOAT_MAX, FLOAT_MAX).astype(np.float32)
    if not np.isfinite(saturated).all():
        raise ValueError(f'{name} parameter field contains nonfinite data')
    rows = saturated.shape[1]//4
    data = saturated.reshape(cells+1, rows, 4)
    cell_segment = segment_cells(name, cells)
    segments = cells//cell_segment
    # Every segment includes both endpoints, so linear lookup cannot
    # interpolate across an unrelated parameter row at a packing seam.
    pixels = np.stack([data[i*cell_segment:(i+1)*cell_segment+1]
                       for i in range(segments)], axis=0)
    pixels = np.transpose(pixels, (2, 0, 1, 3)).reshape(rows*segments, cell_segment+1, 4)
    fixed_texel_rows = 0
    if fixed_texels is not None:
        fixed_texels = np.asarray(fixed_texels, dtype=np.float32)
        if fixed_texels.ndim == 2:
            fixed_texels = fixed_texels[None, ...]
        if fixed_texels.ndim != 3 or fixed_texels.shape[2] != 4:
            raise ValueError('Fixed field texels exceed packed field padding')
        fixed_texel_rows = fixed_texels.shape[0]
    if cells == FIELD_CELLS[name]:
        physical_height = packed_shape(name, rows)[0]
    else:
        required_rows = pixels.shape[0] + fixed_texel_rows
        physical_height = 1 << (required_rows-1).bit_length()
    if pixels.shape[0] != physical_height:
        # Integer row centers then have an exactly representable binary
        # normalized Y coordinate. Otherwise hardware bilinear sampling
        # can leak unrelated neighboring parameter rows into the result.
        pixels = np.pad(pixels, ((0, physical_height-pixels.shape[0]), (0, 0), (0, 0)))
    if fixed_texels is not None:
        if (fixed_texels.shape[1] > cell_segment + 1
                or rows*segments + fixed_texels.shape[0] > physical_height):
            raise ValueError('Fixed field texels exceed packed field padding')
        end = rows*segments + fixed_texels.shape[0]
        pixels[rows*segments:end, :fixed_texels.shape[1]] = np.clip(
            fixed_texels, -FLOAT_MAX, FLOAT_MAX,
        )
    conditioning = np.ones(values.shape[1]) if scales is None else np.asarray(scales, float)
    if conditioning.shape != (values.shape[1],) or np.any(conditioning < 1):
        raise ValueError('Parameter field conditioning must provide one positive scale per channel')
    table = ColorTable(name, cells, readonly(pixels, np.float32), fields, mapping,
                       float(domain), None, None, scales=readonly(conditioning.reshape(-1, 4)),
                       segment_cells=cell_segment, segments=segments, semantic_rows=rows,
                       relative_columns=tuple(relative_columns), absolute_columns=tuple(absolute_columns),
                       relative_interpolation_limit=relative_limit if relative_columns else 0.,
                       absolute_interpolation_limit=absolute_limit if absolute_columns else 0.)
    return table


def _web_chart_lookup(prepared):
    """Pack the hue shift and chroma-stop functions into the Web image tail."""
    height_cells = WEB_GRID_HEIGHT_CELLS
    hue_cells = WEB_GRID_HUE_CELLS
    heights = np.linspace(0., prepared.high, height_cells + 1)
    hues = np.linspace(0., TAU, hue_cells + 1)
    parameters = prepared.web_parameters(heights)
    values = np.empty((len(heights), len(hues), 2), dtype=np.float64)

    # Batch several height rows so NumPy can process the hue lattice without
    # allocating the full height x hue x sector comparison tensor at once.
    chunk_rows = 32
    for first_row in range(0, len(heights), chunk_rows):
        last_row = min(len(heights), first_row + chunk_rows)
        source = parameters['angles'][first_row:last_row]
        target = parameters['target_angles'][first_row:last_row]
        stops = parameters['chroma_stops'][first_row:last_row]
        source_cyclic = np.concatenate((source, source[:, :1] + TAU), axis=1)
        target_cyclic = np.concatenate((target, target[:, :1] + TAU), axis=1)
        widths = np.diff(source_cyclic, axis=1)
        gaps = np.diff(target_cyclic, axis=1)
        slopes = gaps / widths
        previous = np.roll(slopes, 1, axis=1)
        minimum = np.minimum(slopes, previous)
        tangents = minimum / (.5 * ((minimum / slopes)**4
                                    + (minimum / previous)**4))**.25
        left = widths * tangents - gaps
        right = widths * np.roll(tangents, -1, axis=1) - gaps

        local = np.remainder(hues[None, :] - source[:, :1], TAU) + source[:, :1]
        sector = np.sum(local[..., None] >= source[:, None, 1:], axis=-1)
        following = (sector + 1) % source.shape[1]
        left_source = np.take_along_axis(source, sector, axis=1)
        right_source = np.take_along_axis(source_cyclic, sector + 1, axis=1)
        left_target = np.take_along_axis(target, sector, axis=1)
        right_target = np.take_along_axis(target_cyclic, sector + 1, axis=1)
        width = right_source - left_source
        fraction = (local - left_source) / width
        left_tangent = np.take_along_axis(tangents, sector, axis=1)
        right_tangent = np.take_along_axis(tangents, following, axis=1)
        target_gap = right_target - left_target
        left_edit = width * left_tangent - target_gap
        right_edit = width * right_tangent - target_gap
        correction = fraction * (3. * (left_edit + right_edit)) + (-5. * left_edit - 4. * right_edit)
        correction = fraction * (fraction * correction + left_edit) + left_edit
        values[first_row:last_row, :, 0] = (
            left_target - left_source + fraction * (target_gap - width)
            + fraction * (1. - fraction) * correction)

        local = np.remainder(hues[None, :] - target[:, :1], TAU) + target[:, :1]
        sector = np.sum(local[..., None] >= target[:, None, 1:], axis=-1)
        following = (sector + 1) % target.shape[1]
        start = np.take_along_axis(target, sector, axis=1)
        end = np.take_along_axis(target_cyclic, sector + 1, axis=1)
        position = (local - start) / (end - start)
        first = np.take_along_axis(stops, sector, axis=1)
        second = np.take_along_axis(stops, following, axis=1)
        eased = position**3 * (10. + position * (-15. + 6. * position))
        values[first_row:last_row, :, 1] = first + eased * (second - first)

    values[:, -1] = values[:, 0]
    # Fit each height interval in pixel coordinates. The RGBA lanes contain
    # Horner coefficients, so a pixel needs just one hue-interpolated record
    # per chart function, including when its height falls between rows.
    # Only the four endpoint rows retain the second-order gradient. Every
    # other row is replaced by one of the higher-order centered stencils.
    tangents = np.empty_like(values)
    tangents[0] = -1.5 * values[0] + 2. * values[1] - .5 * values[2]
    tangents[1] = .5 * (values[2] - values[0])
    tangents[-2] = .5 * (values[-1] - values[-3])
    tangents[-1] = 1.5 * values[-1] - 2. * values[-2] + .5 * values[-3]
    tangents[2:-2] = (
        values[:-4] - 8. * values[1:-3] + 8. * values[3:-1] - values[4:]
    ) / 12.
    tangents[3:-3] = (
        -values[:-6] + 9. * values[1:-5] - 45. * values[2:-4]
        + 45. * values[4:-2] - 9. * values[5:-1] + values[6:]
    ) / 60.
    lookup = np.zeros((2 * len(heights), len(hues), 4), dtype=np.float32)
    for channel in range(2):
        start = channel * len(heights)
        block = lookup[start:start + len(heights)]
        delta = np.diff(values[:, :, channel], axis=0)
        lower, upper = tangents[:-1, :, channel], tangents[1:, :, channel]
        block[:, :, 0] = values[:, :, channel]
        block[:-1, :, 1] = lower
        block[:-1, :, 2] = 3. * delta - 2. * lower - upper
        block[:-1, :, 3] = lower + upper - 2. * delta
    return lookup


def _audit_field(table, evaluator, knots=(), *, stop_on_failure=False):
    """Development-only dense audit of already generated float32 pixels."""
    probes = _table_probes(table.cells, np.asarray(knots, float))
    conditioning = table.scales.ravel()
    relative_columns, absolute_columns = table.relative_columns, table.absolute_columns
    witnesses = {}
    evaluated = 0
    error = pointwise = mapper = relative_error = relative_mapper = absolute_error = 0.
    field_errors = np.zeros(table.semantic_rows*4)
    # Bound temporary analysis memory even for the full nine-row web atlas.
    for start in range(0, len(probes), 8192):
        x = probes[start:start+8192]
        expected = np.asarray(evaluator(x), float)
        actual = table.evaluate(x).reshape(len(x), -1).astype(float)
        discrepancy = abs(actual-expected)/np.maximum(1+abs(expected), conditioning)
        peak = float(np.max(discrepancy, initial=0))
        if 'conditioned' not in witnesses or peak > error:
            row, column = np.unravel_index(int(np.argmax(discrepancy)), discrepancy.shape)
            witnesses['conditioned'] = dict(coordinate=float(x[row]), channel=int(column), expected=float(expected[row, column]),
                                           actual=float(actual[row, column]), error=peak)
        error = max(error, peak)
        field_errors = np.maximum(field_errors, np.max(discrepancy, axis=0))
        pointwise = max(pointwise, float(np.max(abs(actual-expected)/(1+abs(expected)), initial=0)))
        rounded_input = np.asarray(evaluator(x.astype(np.float32).astype(float)), float)
        mapper = max(mapper, float(np.max(abs(rounded_input-expected)/(1+abs(expected)), initial=0)))
        if relative_columns:
            exact = rounded_input[:, relative_columns]
            if np.any(exact <= 0):
                raise ValueError('Relative interpolation budgets require positive parameter fields')
            relative = abs(actual[:, relative_columns]-exact)/exact
            peak = float(np.max(relative))
            if 'relative' not in witnesses or peak > relative_error:
                row, column = np.unravel_index(int(np.argmax(relative)), relative.shape)
                native_column = relative_columns[column]
                witnesses['relative'] = dict(coordinate=float(x[row]), channel=int(native_column),
                    expected=float(exact[row, column]), actual=float(actual[row, native_column]), error=peak)
            relative_error = max(relative_error, peak)
            relative_mapper = max(relative_mapper, float(np.max(
                abs(exact-expected[:, relative_columns])/expected[:, relative_columns])))
        if absolute_columns:
            absolute = abs(actual[:, absolute_columns]-rounded_input[:, absolute_columns])
            peak = float(np.max(absolute))
            if 'absolute' not in witnesses or peak > absolute_error:
                row, column = np.unravel_index(int(np.argmax(absolute)), absolute.shape)
                native_column = absolute_columns[column]
                witnesses['absolute'] = dict(coordinate=float(x[row]), channel=int(native_column),
                    expected=float(rounded_input[row, native_column]), actual=float(actual[row, native_column]), error=peak)
            absolute_error = max(absolute_error, peak)
        evaluated += len(x)
        if stop_on_failure and (error > COLOR_TABLE_ERROR_LIMIT
                or (relative_columns and relative_error > table.relative_interpolation_limit)
                or (absolute_columns and absolute_error > table.absolute_interpolation_limit)):
            break
    return replace(table, max_error=error, probe_count=evaluated,
                   field_errors=readonly(field_errors.reshape(-1, 4)),
                   max_pointwise_error=pointwise, max_mapper_error=mapper,
                   max_relative_interpolation_error=relative_error,
                   max_relative_mapper_error=relative_mapper,
                   max_absolute_interpolation_error=absolute_error, audit_witness=witnesses,
                   audit_complete=evaluated == len(probes))


def _field_passed(table):
    return (table.max_error <= COLOR_TABLE_ERROR_LIMIT
            and (not table.relative_columns or table.max_relative_interpolation_error <= table.relative_interpolation_limit)
            and (not table.absolute_columns or table.max_absolute_interpolation_error <= table.absolute_interpolation_limit))


def _build_field(name, evaluator, fields, mapping, domain, knots=(), scales=None, min_cells=2048,
                 relative_columns=(), relative_limit=1e-6, absolute_columns=(), absolute_limit=3e-6,
                 max_cells=131072, *, fixed_texels=None):
    """Development-only smallest-passing resolution search."""
    attempts = []
    last = None
    for cells in supported_cells(name):
        if cells > max_cells:
            continue
        table = _generate_field(name, evaluator, fields, mapping, domain, knots, scales,
                                relative_columns=relative_columns, relative_limit=relative_limit,
                                absolute_columns=absolute_columns, absolute_limit=absolute_limit,
                                cells=cells,
                                fixed_texels=(fixed_texels if cells == FIELD_CELLS[name] else None))
        last = _audit_field(table, evaluator, knots, stop_on_failure=True)
        attempts.append(dict(cells=cells, passed=_field_passed(last), max_error=last.max_error,
                             relative_error=last.max_relative_interpolation_error,
                             absolute_error=last.max_absolute_interpolation_error, witness=last.audit_witness))
        if _field_passed(last):
            return replace(last, audit_candidates=tuple(attempts))
    raise ValueError(f'{name} has no passing resolution through {max_cells} cells: {attempts}')

def _runtime_layout_matches(table):
    """Whether a prior payload can be reused under the current fixed layout."""
    cells = FIELD_CELLS.get(table.name)
    if (cells is None or table.cells != cells or table.semantic_rows <= 0
            or getattr(table, 'schema', None) != LAYOUT_SCHEMA):
        return False
    segment = segment_cells(table.name, cells)
    return (table.segment_cells == segment and table.segments == cells//segment
            and table.pixels.shape == packed_shape(table.name, table.semantic_rows))


def _prepare_tables(prepared, *, builder=_generate_field, previous=None, observe_web_chart=None):
    web, web_toe, adaptance = None, None, None
    if (previous is not None and builder is _generate_field
            and getattr(previous, 'layout_schema', None) == LAYOUT_SCHEMA
            and not hasattr(previous, 'adaptance_interior_table')):
        generate = builder
        same_context = (prepared.reference == previous.reference and prepared.aw == previous.aw
                        and np.array_equal(prepared.anchors, previous.anchors))
        p, q = prepared.settings, previous.settings
        reusable = {
            'Web parameters': same_context and p.web == q.web,
            # Hue does not participate in radial toe preparation.
            'Web toes': same_context and p.web.log_chroma == q.web.log_chroma and p.web.log_scale == q.web.log_scale,
            'Adaptance parameters': same_context and p.adaptance == q.adaptance,
        }
        existing = {table.name: table for table in previous.tables}
        def builder(name, *args, **kwargs):
            if reusable[name] and name in existing and _runtime_layout_matches(existing[name]):
                return existing[name]
            return generate(name, *args, **kwargs)
    if prepared.full_fields or prepared.web_active:
        def values(x):
            p = prepared.web_parameters(x*prepared.high)
            data = np.zeros(x.shape+(WEB_PARAMETER_ROWS, 4))
            flat = data.reshape(x.shape+(4*WEB_PARAMETER_ROWS,))
            flat[..., :6] = p['angles']
            flat[..., 8:14] = p['target_angles']
            source = np.concatenate((p['angles'], p['angles'][..., :1]+TAU), axis=-1)
            target = np.concatenate((p['target_angles'], p['target_angles'][..., :1]+TAU), axis=-1)
            widths = np.diff(source, axis=-1)
            gaps = np.diff(target, axis=-1)
            slopes = gaps/widths
            previous_slopes = np.roll(slopes, 1, axis=-1)
            minimum = np.minimum(slopes, previous_slopes)
            derivatives = minimum/(.5*((minimum/slopes)**4+
                                       (minimum/previous_slopes)**4))**.25
            for i in range(6):
                following = (i+1) % 6
                left_tangent = widths[..., i]*derivatives[..., i]
                right_tangent = widths[..., i]*derivatives[..., following]
                left_edit = left_tangent-gaps[..., i]
                right_edit = right_tangent-gaps[..., i]
                # Factor the quintic's difference from the linear chord by
                # u*(1-u) to preserve the sampled cyclic endpoints exactly.
                data[..., 5+2*i, :] = np.stack((source[..., i], source[..., i+1],
                                               target[..., i], target[..., i+1]), axis=-1)
                data[..., 6+2*i, :3] = np.stack((left_edit, -5*left_edit-4*right_edit,
                                                 3*(left_edit+right_edit)), axis=-1)
                for row, field in ((17+2*i, 'chroma_stops'), (18+2*i, 'scale_stops')):
                    data[..., row, :] = np.stack((target[..., i], target[..., i+1],
                                                  p[field][..., i], p[field][..., following]), axis=-1)
            return flat
        fields = {'angles': range(6), 'target_angles': range(8, 14)}
        scales = np.ones((WEB_PARAMETER_ROWS, 4))
        chroma_scales = 1+np.max(abs(np.asarray(prepared.settings.web.log_chroma)), axis=0)
        scale_scales = 1+np.max(abs(np.asarray(prepared.settings.web.log_scale)), axis=0)
        for i in range(6):
            following = (i+1) % 6
            scales[17+2*i, 2:] = chroma_scales[[i, following]]
            scales[18+2*i, 2:] = scale_scales[[i, following]]
        fields['chroma_stops'] = tuple(4*(17+2*i)+2 for i in range(6))
        fields['scale_stops'] = tuple(4*(18+2*i)+2 for i in range(6))
        log_columns = tuple(column for i in range(6)
                            for column in (4*(17+2*i)+2, 4*(17+2*i)+3,
                                           4*(18+2*i)+2, 4*(18+2*i)+3))
        # Store the four periodic Scale curves and their cell-scaled tangents.
        # The two padding rows hold values and derivatives for cubic sampling.
        anchor_angles = prepared.web_parameters(prepared.anchors)['target_angles']
        anchor_stops = np.asarray(prepared.settings.web.log_scale)
        cells = segment_cells('Web parameters', FIELD_CELLS['Web parameters'])
        hue = np.linspace(0., TAU, cells + 1)
        scale_values = np.empty((len(hue), len(prepared.anchors)))
        scale_tangents = np.empty_like(scale_values)
        for ring, edges in enumerate(anchor_angles):
            local = np.remainder(hue - edges[0], TAU) + edges[0]
            sector = np.searchsorted(edges[1:], local, side='right')
            left = edges[sector]
            right_edges = np.r_[edges[1:], edges[0] + TAU]
            right = right_edges[sector]
            following = (sector + 1) % len(edges)
            width = right - left
            fraction = (local - left) / width
            first = anchor_stops[ring, sector]
            second = anchor_stops[ring, following]
            value = fraction**3 * (10. + fraction * (-15. + 6. * fraction))
            derivative = 30. * fraction**2 * (1. - fraction)**2 * (second-first) / width
            scale_values[:, ring] = first + value * (second-first)
            scale_tangents[:, ring] = derivative * (TAU / cells)
        scale_lookup = np.zeros((2, len(hue), 4), dtype=np.float32)
        scale_lookup[0, :, :len(prepared.anchors)] = scale_values
        scale_lookup[1, :, :len(prepared.anchors)] = scale_tangents
        if observe_web_chart is None:
            chart_lookup = _web_chart_lookup(prepared)
        else:
            started = perf_counter_ns()
            try:
                chart_lookup = _web_chart_lookup(prepared)
            finally:
                observe_web_chart(started, perf_counter_ns())
        fixed_texels = np.zeros((3 + len(chart_lookup), len(hue), 4), dtype=np.float32)
        fixed_texels[:2] = scale_lookup
        fixed_texels[3:, :chart_lookup.shape[1]] = chart_lookup
        web = builder('Web parameters', values, fields, 'linear', prepared.high,
                           prepared.anchors/prepared.high, scales.ravel(),
                           absolute_columns=log_columns, fixed_texels=fixed_texels)
        def toe_values(x):
            toes = prepared.web_toes(x*prepared.high)
            return np.concatenate((toes, np.zeros(x.shape+(1,))), axis=-1)
        web_toe = builder('Web toes', toe_values,
            {'angular_toe': (0,), 'chroma_toe': (1,), 'scale_toe': (2,)},
            'linear', prepared.high, prepared.anchors/prepared.high,
            relative_columns=(0, 1, 2), max_cells=524288)
    if prepared.full_fields or prepared.adaptance_active:
        def values(x):
            h = np.where(x < 1., _compact_height(np.minimum(x, np.nextafter(1., 0.)), prepared.aw),
                         prepared.anchors[-1])
            result = np.zeros(x.shape+(4,))
            result[..., :2] = prepared.adaptance_targets(h)
            return result
        s = math.sqrt(prepared.aw/(3.05*400))*np.power(prepared.anchors/100, 1/(2*GAMMA))
        adaptance = builder('Adaptance parameters', values,
                                {'chart_targets': range(2)},
                                'response_compact', 0., np.r_[s/(1+s), .5],
                                np.array((101., 101., 1., 1.)))
    return replace(prepared, web_table=web, web_toe_table=web_toe,
                   adaptance_table=adaptance)


def _prepare_color_parameters(settings, tone, *, full_fields=False, previous=None):
    if not isinstance(settings, ColorSettings):
        raise TypeError('color must be ColorSettings')
    adaptance = np.asarray(settings.adaptance, float)
    if adaptance.shape != (4, 2) or not np.isfinite(adaptance).all():
        raise ValueError('Adaptance must be finite with shape (4, 2)')
    if np.any(adaptance < -100.) or np.any(adaptance > 100.):
        raise ValueError('Adaptance chart targets must be in [-100, 100]')
    for name in ('log_chroma', 'hue_degrees', 'log_scale'):
        array = np.asarray(getattr(settings.web, name), float)
        if array.shape != (4, 6) or not np.isfinite(array).all():
            raise ValueError(f'Web {name} must be finite with shape (4, 6)')
    if not math.isfinite(settings.adaptance_half_saturation) or not .05 <= settings.adaptance_half_saturation <= 1:
        raise ValueError('Adaptance half-influence saturation must be in [.05, 1]')
    anchors = readonly(100*tone.target[1:])
    same_context = (previous is not None and previous.reference == tone.reference
                    and previous.aw == tone.aw and np.array_equal(previous.anchors, anchors))
    if (same_context and settings == previous.settings and full_fields == previous.full_fields
            and getattr(previous, 'layout_schema', None) == LAYOUT_SCHEMA
            and not hasattr(previous, 'adaptance_interior_table')
            and all(_runtime_layout_matches(table) for table in previous.tables)):
        return previous
    logs = (previous.log_gains if same_context and settings.adaptance == previous.settings.adaptance
            else readonly(np.zeros((4, 3))))
    geometry = None
    if full_fields or settings.web.active:
        geometry = (previous.geometry if same_context and previous.geometry is not None
                    else web_geometry(anchors, tone.reference))
    prepared = PreparedColor(settings, anchors, 100*tone.high, tone.reference, tone.aw, logs, geometry,
                             full_fields=full_fields)
    if prepared.web_active:
        prepared.web_parameters(anchors)
    return prepared


def prepare_color(settings, tone, *, full_fields=False, previous=None, observe_web_chart=None):
    """Generate fixed parameter fields without any dense accuracy audit."""
    prepared = _prepare_color_parameters(settings, tone, full_fields=full_fields, previous=previous)
    if prepared is previous:
        return prepared
    if observe_web_chart is None:
        return _prepare_tables(prepared, previous=previous)
    return _prepare_tables(prepared, previous=previous, observe_web_chart=observe_web_chart)


def audit_color(prepared, *, select=False):
    """Development-only fixed-field audit or explicit resolution search.

    Runtime preparation never calls this API. Returned metadata describes only
    this authored case, not full-domain certification.
    """
    def audit_builder(name, evaluator, fields, mapping, domain, knots=(), scales=None, **kwargs):
        if select:
            return _build_field(name, evaluator, fields, mapping, domain, knots, scales, **kwargs)
        current = next(table for table in prepared.tables if table.name == name)
        return _audit_field(current, evaluator, knots)
    return _prepare_tables(prepared, builder=audit_builder)
