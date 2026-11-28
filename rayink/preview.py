"""Fast pre-generation disc layout diagnostics and visual previews.

Provides geometry/cluster/size estimation, dark-arc radius checks, a fast
analytic palette approximation, coordinate-exact Cartesian disc sampling
(matching `core/src/geom.rs::MixMap::choose`), gamut clipping inspection,
physical overlay guides, and fixed viewing-angle tangential dispersion previews.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import art, geometry, optics
from .ref.bdconst import CLUSTER_USER_BYTES, RUB_CBS, WOBBLE_CBS

# Disc canvas palette (linear/sRGB display tones for non-artwork regions)
BG_OUTER = (0.10, 0.10, 0.12)
BG_DISC = (0.20, 0.21, 0.24)
BG_HOLE = (0.05, 0.05, 0.06)

# Benchmark reference throughput from README (16-thread Zen 3 CPU)
REF_CLUSTERS_PER_SEC = 119.2


def dark_arc_radii(geo, r_in_mm, r_out_mm):
    """Radii (mm) inside [r_in_mm, r_out_mm] where circumference = k * RUB length.

    At these radii uncontrollable LDC parity frames align into faint dark arcs.
    """
    rub_mm = RUB_CBS * float(geo["cb_nm"]) * 1e-6
    arcs = []
    k = 1
    while True:
        r_mm = k * rub_mm / (2.0 * np.pi)
        if r_mm > r_out_mm + 1e-9:
            break
        if r_mm >= r_in_mm - 1e-9:
            arcs.append(dict(k=k, r_mm=float(r_mm)))
        k += 1
    return arcs


def plan_layout(
    geo,
    lba0_psn,
    user_clusters,
    r_in=0.0,
    r_out=0.0,
    clusters=0,
    media="bd-r",
    color_blocks=0,
    cell_um=50.0,
    nt=4096,
    stripe_tracks=0,
    img_size=None,
    r_fit=None,
    source_kind="image",
):
    """Compute effective disc layout, storage/runtime estimates, and pitfall warnings."""
    sp = geometry.Spiral(geo)
    off = geometry.zone_offset(lba0_psn)
    r_first = float(sp.radius_of_cluster(off))
    r_last = float(sp.radius_of_cluster(off + user_clusters))

    r_in_eff = max(float(r_in), r_first) if r_in else r_first
    r_out_eff = min(float(r_out), r_last) if r_out else r_last
    if r_out_eff <= r_in_eff:
        raise ValueError(
            "effective outer radius %.3f mm must be larger than inner radius %.3f mm" % (r_out_eff, r_in_eff)
        )

    if source_kind == "radial-testcard" and (r_out_eff - r_in_eff) < art.RADIAL_MIN_W - 1e-9:
        raise ValueError(
            "radial test card needs at least %.1f mm radial extent (R/G/B 1 mm, "
            "grey 10 mm, colour 10 mm); got %.2f mm -- increase --r-out"
            % (art.RADIAL_MIN_W, r_out_eff - r_in_eff)
        )

    clusters_eff = min(
        int(clusters) if clusters else art.clusters_for_radius(geo, r_out_eff, lba0_psn, user_clusters),
        int(user_clusters),
    )
    r_written = float(sp.radius_of_cluster(off + clusters_eff))
    gib = clusters_eff * CLUSTER_USER_BYTES / (2 ** 30)
    est_minutes_16t = clusters_eff / REF_CLUSTERS_PER_SEC / 60.0
    dark_arcs = dark_arc_radii(geo, r_in_eff, r_out_eff)

    warnings = []
    if r_in and float(r_in) < r_first - 1e-6:
        warnings.append("--r-in %.3f mm is inside LBA 0 (%.3f mm); clamped to %.3f mm" % (r_in, r_first, r_in_eff))
    if r_out and float(r_out) > r_last + 1e-6:
        warnings.append("--r-out %.3f mm exceeds user area (%.3f mm); clamped to %.3f mm" % (r_out, r_last, r_out_eff))
    if r_written < r_out_eff - 0.05:
        warnings.append(
            "clusters=%d stops at r=%.3f mm before --r-out %.3f mm; outer annulus will stay unwritten"
            % (clusters_eff, r_written, r_out_eff)
        )

    info = dict(
        media=media,
        lba0_psn=int(lba0_psn),
        user_clusters=int(user_clusters),
        r0_mm=float(geo["r0_mm"]),
        r_first_mm=r_first,
        r_last_mm=r_last,
        r_in_mm=r_in_eff,
        r_out_mm=r_out_eff,
        r_written_mm=r_written,
        clusters=int(clusters_eff),
        gib=float(gib),
        est_minutes_16t=float(est_minutes_16t),
        dark_arcs=dark_arcs,
        source_kind=source_kind,
        stripe_tracks=int(stripe_tracks),
        color_blocks=int(color_blocks),
        warnings=warnings,
    )

    if source_kind == "image" and img_size is not None:
        src_w, src_h = int(img_size[0]), int(img_size[1])
        r_fit_eff = float(r_fit or r_out_eff)
        mw, mh = src_w, src_h
        if cell_um and float(cell_um) > 0:
            max_short = int(round(2.0 * r_fit_eff * 1000.0 / float(cell_um)))
            short = min(mw, mh)
            if max_short > 0 and short > max_short:
                scale = max_short / float(short)
                mw = max(2, int(round(mw * scale)))
                mh = max(2, int(round(mh * scale)))
        eff_um = 2.0 * r_fit_eff * 1000.0 / max(min(mw, mh), 1)
        map_mib = mw * mh * 4 / (2 ** 20)
        if color_blocks > 0:
            cell_len_um = color_blocks * WOBBLE_CBS * float(geo["cb_nm"]) * 1e-3
            dither_cells = max(int(np.ceil(2.0 * np.pi * r_out_eff * 1000.0 / cell_len_um)), 4096)
            if eff_um > cell_len_um * 1.2:
                warnings.append(
                    "image resolution (%.1f um/px) is coarser than --color-blocks=%d cell (%.1f um)"
                    % (eff_um, color_blocks, cell_len_um)
                )
        else:
            dither_cells = max(int(nt), 4096)
        if eff_um > 100.0:
            warnings.append("effective image resolution is coarse (%.1f um/px); consider a higher-res image" % eff_um)
        if r_fit_eff < r_out_eff - 0.1:
            warnings.append(
                "r_fit (%.2f mm) < r_out (%.2f mm): outer corners/annulus outside image borders fall back to dark"
                % (r_fit_eff, r_out_eff)
            )
        info.update(
            r_fit_mm=r_fit_eff,
            src_size=(src_w, src_h),
            map_size=(mw, mh),
            eff_um=float(eff_um),
            map_mib=float(map_mib),
            dither_cells=int(dither_cells),
        )
    return info


def fast_calibrate_palette(palette, K, cb_nm, light="planck:6500", phase=None):
    """Analytic approximation of `art.calibrate_palette` (no Rust binary needed).

    Captures phase-diversity spectral broadening (`block_jitter` / `block_group`)
    and broadband parity-frame haze for sub-millisecond previewing.
    """
    phase = phase or {}
    block_jitter = float(phase.get("block_jitter", 0.0))
    block_group = max(1, int(phase.get("block_group", 1)))
    amp_designed = 0.594 if block_jitter > 0.0 else 0.598
    amp_all = amp_designed * art.DESIGNED_FRACTION

    f = np.linspace(0.02, 0.45, 2048)
    prim_lines = []
    for pat in palette[:3]:
        if block_jitter > 0.0:
            l_cell = WOBBLE_CBS * block_group
            p_line = np.sinc((f - 1.0 / pat["period_cb"]) * l_cell) ** 2
            p_line = p_line / max(float(p_line.sum()), 1e-30) * (2.0 * amp_all ** 2)
            xyz_line = optics.pattern_xyz(f, p_line, K, cb_nm, light)
        else:
            xyz_line = optics.line_xyz(pat["period_cb"], amp_all, K, cb_nm, light)
        prim_lines.append(xyz_line)

    # DC-free 17PP broadband parity haze rises roughly as f^2 at low spatial frequencies
    haze_dir = optics.pattern_xyz(f, f ** 2, K, cb_nm, light)
    tmp_mixer = optics.Mixer(np.asarray(prim_lines, dtype=np.float64), dark_xyz=np.zeros(3), light=light)
    w_white = tmp_mixer.fractions(np.array([1.0, 1.0, 1.0]))[:3]
    y_white = float((w_white @ tmp_mixer.P)[1])
    target_contrast = 35.0 if block_jitter <= 0.0 else (30.0 if block_group <= 2 else 31.5)
    dark_xyz = haze_dir * (y_white / max(float(haze_dir[1]) * (target_contrast - 1.0), 1e-18))

    out = []
    two_over_pi = 2.0 / np.pi
    for i, pat in enumerate(palette):
        lam = float(K * cb_nm * pat["period_cb"])
        xyz = (dark_xyz if pat.get("plain") else prim_lines[i] + dark_xyz)
        out.append(
            dict(
                name=pat["name"],
                period_cb=float(pat["period_cb"]),
                wavelength_nm=lam,
                amp_designed=amp_designed,
                amp_all=amp_all,
                eff_vs_binary_bound=amp_designed / two_over_pi,
                variant_diff_bits=0,
                bits_checked=0,
                nonrobust=0,
                xyz=[float(x) for x in xyz],
                approx=True,
            )
        )
    return out


def disc_canvas_grid(size, view_mm=60.0):
    """Return `(x, y, r, az)` on a `(size, size)` disc view (`az` in turns 0..1)."""
    yy, xx = np.mgrid[0:size, 0:size]
    x = (xx + 0.5 - size * 0.5) / (size * 0.5) * float(view_mm)
    y = (yy + 0.5 - size * 0.5) / (size * 0.5) * float(view_mm)
    r = np.hypot(x, y)
    az = (np.arctan2(y, x) / (2.0 * np.pi)) % 1.0
    return x, y, r, az


def _resize_like_cartesian_job(img, r_fit, cell_um):
    im = img.convert("RGB")
    w, h = im.size
    if cell_um and float(cell_um) > 0:
        max_short = int(round(2.0 * float(r_fit) * 1000.0 / float(cell_um)))
        short = min(w, h)
        if max_short > 0 and short > max_short:
            scale = max_short / float(short)
            w = max(2, int(round(w * scale)))
            h = max(2, int(round(h * scale)))
            im = im.resize((w, h), Image.Resampling.LANCZOS)
    return im


def sample_disc_cartesian(img, size, r_in, r_out, r_fit=None, mirror=False, rotate_turns=0.0, cell_um=50.0, view_mm=60.0):
    """Sample `img` onto a `(size, size)` disc grid using exact `geom.rs::MixMap::choose` coords.

    Returns `(rgb, active_mask, covered_mask)` where `active_mask = (r >= r_in) & (r < r_out)`
    and `covered_mask` additionally requires falling inside the bilinear image domain.
    """
    r_fit_eff = float(r_fit or r_out)
    im = _resize_like_cartesian_job(img, r_fit_eff, cell_um)
    arr = np.asarray(im, dtype=np.float64) / 255.0
    h, w = arr.shape[:2]

    _x, _y, r, az = disc_canvas_grid(size, view_mm)
    active = (r >= r_in) & (r < r_out)
    rgb = np.zeros((size, size, 3), dtype=np.float64)
    covered = np.zeros((size, size), dtype=bool)
    if w == 0 or h == 0 or r_fit_eff <= 0.0 or not active.any():
        return rgb, active, covered

    scale = min(w, h) * 0.5 / r_fit_eff
    ang = 2.0 * np.pi * (az[active] + float(rotate_turns))
    sx = r[active] * np.cos(ang) * (-1.0 if mirror else 1.0)
    sy = r[active] * np.sin(ang)
    px = w * 0.5 + sx * scale - 0.5
    py = h * 0.5 + sy * scale - 0.5

    if w < 2 or h < 2:
        inside = (px >= -0.5) & (py >= -0.5) & (px < w - 0.5) & (py < h - 0.5)
        vals = np.zeros((active.sum(), 3), dtype=np.float64)
        vals[inside] = arr[0, 0]
    else:
        inside = (px >= 0.0) & (py >= 0.0) & (px < w - 1) & (py < h - 1)
        vals = np.zeros((active.sum(), 3), dtype=np.float64)
        if inside.any():
            pxi = px[inside]
            pyi = py[inside]
            x0 = np.floor(pxi).astype(np.int64)
            y0 = np.floor(pyi).astype(np.int64)
            fx = (pxi - x0)[:, None]
            fy = (pyi - y0)[:, None]
            vals[inside] = (
                arr[y0, x0] * (1.0 - fx) * (1.0 - fy)
                + arr[y0, x0 + 1] * fx * (1.0 - fy)
                + arr[y0 + 1, x0] * (1.0 - fx) * fy
                + arr[y0 + 1, x0 + 1] * fx * fy
            )
    rgb[active] = vals
    covered[active] = inside
    return rgb, active, covered


def sample_disc_testcard(kind, size, r_in, r_out, view_mm=60.0):
    """Sample built-in `testcard` or `radial-testcard` onto a `(size, size)` disc canvas."""
    nr = min(max(int(np.ceil((r_out - r_in) / 0.05)), 256), 1024)
    nt = 1024
    if kind == "testcard":
        polar = art.testcard(nr, nt, r_in, r_out)
    elif kind == "radial-testcard":
        polar = art.testcard_radial(nr, nt, r_in, r_out)
    else:
        raise ValueError("unknown testcard kind: %s" % kind)
    _x, _y, r, az = disc_canvas_grid(size, view_mm)
    active = (r >= r_in) & (r < r_out)
    rgb = np.zeros((size, size, 3), dtype=np.float64)
    if active.any():
        ri = np.clip(((r[active] - r_in) / (r_out - r_in) * nr).astype(np.int64), 0, nr - 1)
        ti = np.clip((az[active] * nt).astype(np.int64), 0, nt - 1)
        rgb[active] = polar[ri, ti]
    return rgb, active, active.copy()


def _base_disc_canvas(r):
    """Create neutral physical disc background (hole / plastic / outer frame)."""
    canvas = np.empty(r.shape + (3,), dtype=np.float64)
    canvas[:] = BG_OUTER
    canvas[(r >= 7.5) & (r <= 60.0)] = BG_DISC
    canvas[r < 7.5] = BG_HOLE
    return canvas


def render_viewing_angle(frac_pts, az_turns, mixer, palette, K, cb_nm, light="planck:6500", phase=None, view_deg=0.0):
    """Simulate tangential grating dispersion at fixed viewing azimuth `view_deg`.

    First-order wavelength satisfies lambda(d) = K * Lambda * |cos(d - view_deg)|,
    producing two bright sectors around `view_deg` and `view_deg + 180` and
    a smooth blue-shift away from the sector centerlines.
    """
    phase = phase or {}
    block_jitter = float(phase.get("block_jitter", 0.0))
    block_group = max(1, int(phase.get("block_group", 1)))
    amp_all = (0.594 if block_jitter > 0.0 else 0.598) * art.DESIGNED_FRACTION

    cos_grid = np.linspace(0.0, 1.0, 256)
    f = np.linspace(0.02, 0.45, 1024) if block_jitter > 0.0 else None
    raw_lut = np.zeros((256, 3, 3), dtype=np.float64)
    for k, pat in enumerate(palette[:3]):
        if block_jitter > 0.0:
            l_cell = WOBBLE_CBS * block_group
            p_line = np.sinc((f - 1.0 / pat["period_cb"]) * l_cell) ** 2
            p_line = p_line / max(float(p_line.sum()), 1e-30) * (2.0 * amp_all ** 2)
            for i, c in enumerate(cos_grid):
                k_eff = K * c
                if k_eff <= 0.0:
                    continue
                lam_f = k_eff * cb_nm / f
                vis = (lam_f >= 380.0) & (lam_f <= 780.0)
                if vis.any():
                    raw_lut[i, k] = optics.pattern_xyz(f[vis], p_line[vis], k_eff, cb_nm, light)
        else:
            for i, c in enumerate(cos_grid):
                k_eff = K * c
                lam = k_eff * cb_nm * pat["period_cb"]
                if 380.0 <= lam <= 780.0:
                    raw_lut[i, k] = optics.line_xyz(pat["period_cb"], amp_all, k_eff, cb_nm, light)

    p_lut = np.zeros_like(raw_lut)
    for k in range(3):
        ref_y = float(raw_lut[-1, k, 1])
        if ref_y > 1e-18:
            p_lut[:, k, :] = raw_lut[:, k, :] * (float(mixer.P[k, 1]) / ref_y)
        else:
            p_lut[:, k, :] = mixer.P[k][None, :] * (cos_grid[:, None] ** 2)
    dark_lut = (cos_grid[:, None] ** 2) * mixer.dark[None, :]

    cos_d = np.abs(np.cos(2.0 * np.pi * az_turns - np.deg2rad(view_deg)))
    pos = np.clip(cos_d, 0.0, 1.0) * 255.0
    i0 = np.minimum(pos.astype(np.int32), 254)
    t = pos - i0
    p_px = p_lut[i0] * (1.0 - t[:, None, None]) + p_lut[i0 + 1] * t[:, None, None]
    d_px = dark_lut[i0] * (1.0 - t[:, None]) + dark_lut[i0 + 1] * t[:, None]

    a_chr = frac_pts[:, :3] ** mixer.gamma
    xyz = np.einsum("nk,nkc->nc", a_chr, p_px - d_px[:, None, :]) + d_px
    lin = (xyz @ np.linalg.inv(mixer.A).T) @ optics.M_XYZ2RGB.T / mixer.scale
    return optics.linear_to_srgb(lin)


def evaluate_disc(
    target_rgb,
    active_mask,
    covered_mask,
    mixer,
    palette,
    K,
    cb_nm,
    light="planck:6500",
    phase=None,
    view_deg=0.0,
    view_mm=60.0,
):
    """Render target/predict/gamut/viewing-angle panels and collect diagnostic metrics."""
    size = target_rgb.shape[0]
    _x, _y, r, az = disc_canvas_grid(size, view_mm)

    target_img = _base_disc_canvas(r)
    predict_img = _base_disc_canvas(r)
    gamut_img = _base_disc_canvas(r)
    view_img = _base_disc_canvas(r)

    n_active = int(active_mask.sum())
    if n_active == 0:
        stats = dict(
            active_pixels=0,
            uncovered_pct=0.0,
            out_of_gamut_pct=0.0,
            max_gamut_clip_srgb=0.0,
            mean_abs_err_srgb=0.0,
            p95_abs_err_srgb=0.0,
            mean_area_fractions=[0.0, 0.0, 0.0, 1.0],
        )
        return dict(target=target_img, predict=predict_img, gamut=gamut_img, view=view_img, stats=stats)

    pts = target_rgb[active_mask]
    cov_pts = covered_mask[active_mask]
    lin_pts = optics.srgb_to_linear(pts)
    raw_a = mixer._raw(lin_pts) * mixer.scale
    oog_pts = cov_pts & ((raw_a.min(axis=-1) < -1e-4) | (raw_a.sum(axis=-1) > 1.0 + 1e-4))

    frac_pts = mixer.fractions(pts)
    pred_pts = mixer.render(frac_pts[..., :3])
    # Unclipped ideal display prediction (with the same dark haze) to isolate gamut-clipping delta
    unclipped_xyz = raw_a @ (mixer.P - mixer.dark) + mixer.dark
    unclipped_lin = (unclipped_xyz @ np.linalg.inv(mixer.A).T) @ optics.M_XYZ2RGB.T / mixer.scale
    unclipped_pts = optics.linear_to_srgb(unclipped_lin)
    clip_err = np.abs(pred_pts - unclipped_pts).max(axis=-1)

    err = np.abs(pred_pts - pts)
    target_img[active_mask] = pts
    predict_img[active_mask] = pred_pts

    # Gamut & coverage diagnostic: dim in-gamut context, blend OOG smoothly by clipping severity, uncovered in amber
    luma = (0.2126 * lin_pts[:, 0] + 0.7152 * lin_pts[:, 1] + 0.0722 * lin_pts[:, 2])[:, None]
    diag_pts = optics.linear_to_srgb(np.repeat(luma * 0.35, 3, axis=-1))
    if oog_pts.any():
        sev = np.clip(clip_err[oog_pts] / 0.15, 0.0, 1.0)[:, None]
        magenta = np.array([[1.0, 0.15, 0.55]])
        diag_pts[oog_pts] = diag_pts[oog_pts] * (1.0 - sev) + magenta * sev
    diag_pts[~cov_pts] = np.array([0.55, 0.38, 0.10])
    gamut_img[active_mask] = diag_pts

    view_pts = render_viewing_angle(frac_pts, az[active_mask], mixer, palette, K, cb_nm, light, phase, view_deg)
    view_img[active_mask] = view_pts

    cov_denom = max(int(cov_pts.sum()), 1)
    stats = dict(
        active_pixels=n_active,
        uncovered_pct=float((~cov_pts).sum() / n_active * 100.0),
        out_of_gamut_pct=float(oog_pts.sum() / cov_denom * 100.0),
        max_gamut_clip_srgb=float(clip_err[oog_pts].max()) if oog_pts.any() else 0.0,
        mean_abs_err_srgb=float(err.mean()),
        p95_abs_err_srgb=float(np.percentile(err, 95)),
        mean_area_fractions=[float(x) for x in frac_pts.mean(axis=0)],
    )
    return dict(target=target_img, predict=predict_img, gamut=gamut_img, view=view_img, stats=stats)


def _load_font(px):
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def _draw_dashed_circle(draw, cx, cy, rad_px, colour, width=1, dash_deg=5.0, gap_deg=4.0):
    if rad_px <= 1.0:
        return
    step = dash_deg + gap_deg
    ang = 0.0
    box = [cx - rad_px, cy - rad_px, cx + rad_px, cy + rad_px]
    while ang < 360.0:
        draw.arc(box, start=ang, end=min(ang + dash_deg, 360.0), fill=colour, width=width)
        ang += step


def draw_overlays(rgb, layout_info, view_mm=60.0):
    """Draw physical disc circles, LBA 0 / artwork bounds, integer-cluster dark arcs, and azimuth ticks."""
    size = rgb.shape[0]
    im = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    c = size * 0.5
    px_per_mm = size * 0.5 / float(view_mm)
    font = _load_font(max(11, size // 70))

    # Centre hole (7.5 mm) and physical disc outer rim (60 mm)
    for r_mm, col in ((7.5, (145, 145, 155)), (60.0, (130, 130, 145))):
        rp = r_mm * px_per_mm
        draw.ellipse([c - rp, c - rp, c + rp, c + rp], outline=col, width=1)

    # User-area bounds (LBA 0 and end of user area)
    for r_mm, label in ((layout_info["r_first_mm"], "LBA0"), (layout_info["r_last_mm"], "END")):
        rp = r_mm * px_per_mm
        _draw_dashed_circle(draw, c, c, rp, (90, 210, 235), width=1, dash_deg=6.0, gap_deg=4.0)
        draw.text(
            (c + rp * 0.707 + 3, c - rp * 0.707 - 12),
            "%s %.1f" % (label, r_mm),
            fill=(90, 210, 235),
            font=font,
            stroke_width=2,
            stroke_fill=(15, 16, 20),
        )

    # Active artwork inner/outer bounds if distinct from user area
    if abs(layout_info["r_in_mm"] - layout_info["r_first_mm"]) > 0.05:
        rp = layout_info["r_in_mm"] * px_per_mm
        draw.ellipse([c - rp, c - rp, c + rp, c + rp], outline=(110, 255, 140), width=1)
    if abs(layout_info["r_out_mm"] - layout_info["r_last_mm"]) > 0.05:
        rp = layout_info["r_out_mm"] * px_per_mm
        draw.ellipse([c - rp, c - rp, c + rp, c + rp], outline=(110, 255, 140), width=1)

    # Integer-cluster parity dark arcs (3c, 4c, 5c...)
    for arc in layout_info.get("dark_arcs", []):
        rp = arc["r_mm"] * px_per_mm
        _draw_dashed_circle(draw, c, c, rp, (245, 200, 75), width=1, dash_deg=3.0, gap_deg=5.0)
        draw.text(
            (c - rp * 0.707 + 3, c - rp * 0.707 - 12),
            "%dc %.2f" % (arc["k"], arc["r_mm"]),
            fill=(245, 200, 75),
            font=font,
            stroke_width=2,
            stroke_fill=(15, 16, 20),
        )

    # Cardinal azimuth ticks & labels (0=R, 90=G, 180=B, 270=W); labels sit in the unused
    # inner plastic ring (r = 15.5 mm) so they never clip at the canvas edge or cover artwork.
    r_tick0 = min(layout_info["r_out_mm"] + 0.4, 59.4) * px_per_mm
    r_tick1 = min(layout_info["r_out_mm"] + 2.2, 59.8) * px_per_mm
    r_in_tick0 = 20.5 * px_per_mm
    r_in_tick1 = min(layout_info["r_in_mm"] - 0.5, 23.2) * px_per_mm
    r_lbl = 15.5 * px_per_mm
    spokes = (
        (0.0, (240, 80, 80), "0\u00b0"),
        (90.0, (80, 220, 100), "90\u00b0"),
        (180.0, (90, 130, 255), "180\u00b0"),
        (270.0, (235, 235, 235), "270\u00b0"),
    )
    for deg, col, txt in spokes:
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        draw.line([c + r_tick0 * ca, c + r_tick0 * sa, c + r_tick1 * ca, c + r_tick1 * sa], fill=col, width=2)
        if r_in_tick1 > r_in_tick0:
            draw.line([c + r_in_tick0 * ca, c + r_in_tick0 * sa, c + r_in_tick1 * ca, c + r_in_tick1 * sa], fill=col, width=2)
        draw.text(
            (c + r_lbl * ca, c + r_lbl * sa),
            txt,
            fill=col,
            font=font,
            anchor="mm",
            stroke_width=2,
            stroke_fill=(15, 16, 20),
        )

    return np.asarray(im, dtype=np.float64) / 255.0


def make_contact_sheet(panels, titles, subtitle=""):
    """Arrange 4 `(H, W, 3)` float RGB panels into a 2x2 annotated contact sheet."""
    assert len(panels) == 4 and len(titles) == 4
    h, w = panels[0].shape[:2]
    pad = max(12, w // 48)
    hdr = max(28, h // 18)
    ftr = max(30, h // 16) if subtitle else pad
    sheet_w = 2 * w + 3 * pad
    sheet_h = 2 * (h + hdr) + 3 * pad + ftr
    im = Image.new("RGB", (sheet_w, sheet_h), (24, 25, 29))
    draw = ImageDraw.Draw(im)
    tfont = _load_font(max(13, hdr // 2))
    sfont = _load_font(max(12, ftr // 2 - 1))

    positions = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for (col, row), arr, title in zip(positions, panels, titles):
        x0 = pad + col * (w + pad)
        y0 = pad + row * (h + hdr + pad)
        draw.text((x0 + 4, y0 + (hdr - 16) // 2), title, fill=(230, 234, 240), font=tfont)
        tile = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
        im.paste(tile, (x0, y0 + hdr))

    if subtitle:
        draw.text((pad + 4, sheet_h - ftr + 4), subtitle, fill=(175, 182, 195), font=sfont)

    return np.asarray(im, dtype=np.float64) / 255.0
