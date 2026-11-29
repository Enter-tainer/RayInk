"""RayInk command line.

  rayink palette  [--K 0.60] [--save palette.json]
  rayink preview  --image pic.png --out preview.png [disc / view options]
  rayink generate --image pic.png --out art.img [disc / view options]
  rayink generate --testcard      --out card.img --r-out 27
  rayink card     --media bd-re --out card.img [--kind default|red]
  rayink calchart --media bd-re --out cal.img
  rayink twist    --media bd-re --inner-outer IN,OUT,SECTORS --measure 24.9:0,33.5:4,...
  rayink verify   --job art.img.job.json [--gpu]
"""
import argparse
import json
import os
import sys
import numpy as np
from PIL import Image
from . import art, geometry, optics, preview, profile, runner
from .ref.bdconst import *

STRATS = [(c, p, t) for t in (0, 1) for p in (0, 1) for c in ("end", "pre", "peak", "sumsq")]


def add_common(ap):
    g = ap.add_argument_group("disc parameters")
    g.add_argument("--media", choices=sorted(geometry.MEDIA), default="bd-r",
                   help="where LBA 0 sits and how large the user area is: bd-r = sequential, no spare areas "
                        "(PSN 0x100000, 381856 clusters); bd-re = formatted with the default spare areas "
                        "(PSN 0x120000, 369568 clusters)")
    g.add_argument("--r0", type=float, default=DATA_ZONE_R0_MM, help="radius (mm) where the data zone (PSN 0x100000) starts")
    g.add_argument("--pitch", type=float, default=TRACK_PITCH_NM / 1000, help="track pitch (um)")
    g.add_argument("--cb", type=float, default=CHANNEL_BIT_NM, help="channel bit length (nm)")
    g.add_argument("--inner-outer", default=None, metavar="IN,OUT,SECTORS[,C1,C2,C3]",
                   help="geometry as a calibrated DiscImageStudio preset instead of --r0/--pitch: radius of LBA 0, outer "
                        "radius, number of sectors between them, optional pitch coefficients (linear, quadratic, cubic)")
    g.add_argument("--theta0", type=float, default=0.0, help="azimuth of the first channel bit (turns)")
    g.add_argument("--lba0-psn", type=lambda s: int(s, 0), default=None, help="PSN of LBA 0 of the image (default: from --media)")
    g.add_argument("--user-clusters", type=int, default=None, help="size of the user data area in clusters (default: from --media)")
    ph = ap.add_argument_group("phase diversity (defaults verified on real discs)")
    ph.add_argument("--block-jitter", type=float, default=1.0,
                    help="random phase per group of DC blocks (cycles): fine-grained phase diversity, the picture stays "
                         "smooth under a point-like source at the price of wider spectral lines; 0 = off")
    ph.add_argument("--block-group", type=int, default=4, help="DC blocks (5.1 um each) per phase group: larger = purer "
                    "colours, more grain (default: 4)")
    adv = ap.add_argument_group("advanced / experimental phase options")
    adv.add_argument("--radial", choices=["aligned", "free", "track"], default="free",
                     help="free (default): every pattern runs on along the spiral; track: phase restarts every revolution; "
                          "aligned: lines of neighbouring tracks coincide (experimental; needs nm-accurate geometry and exact drive model)")
    adv.add_argument("--zone-um", type=float, default=50.0, help="aligned: radial width of constant-line-count zones")
    adv.add_argument("--chirp", type=float, default=0.0, help="extra phase step between neighbouring tracks growing by this many "
                     "cycles per track (with --radial track: a deterministic radial diffuser, e.g. 0.006)")
    adv.add_argument("--track-jitter", type=float, default=0.0, help="random phase per track (cycles); speckles under a small light source")
    adv.add_argument("--frame-jitter", type=float, default=0.0, help="random phase per frame (144 um) (cycles)")
    v = ap.add_argument_group("viewing geometry / palette")
    v.add_argument("--K", type=float, default=art.DEFAULT_K, help="sin(theta_in)+sin(theta_out) along the track")
    v.add_argument("--wavelengths", default=",".join(str(int(w)) for w in art.DEFAULT_WAVELENGTHS), help="R,G,B primaries in nm")
    v.add_argument("--dark-period", type=float, default=art.DEFAULT_DARK_PERIOD, help="period (channel bits) of the dark pattern")
    v.add_argument("--light", default="planck:6500", help="light source: planck:<K> or E")
    d = ap.add_argument_group("drive model / lock")
    d.add_argument("--gm", type=int, default=3, help="DC-lock margin (mirror point >= gm at every DC control point)")
    d.add_argument("--criterion", default="end", choices=["end", "pre", "peak", "sumsq"], help="greedy DC criterion used for the uncontrolled frames")
    d.add_argument("--placeholder", type=int, default=0)
    d.add_argument("--tie", type=int, default=0)
    d.add_argument("--link", default="continuous", choices=["continuous", "reset"])
    ap.add_argument("--workdir", default="out/cal", help="cache directory for palette calibration")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--finish-mode", choices=["auto", "serial", "parallel"], default="auto",
                    help="cluster finishing mode: auto (parallel on >=48 threads), serial, or parallel")
    ap.add_argument("--finish-chain", type=int, default=0,
                    help="clusters per speculative chain in parallel finishing (0 = auto)")
    ap.add_argument("--batch-clusters", type=int, default=0,
                    help="clusters per design/finish batch (0 = auto)")


def disc_setup(a):
    """-> (geometry dict, PSN of LBA 0, clusters of the user data area)"""
    media = geometry.MEDIA[a.media]
    lba0 = media["lba0_psn"] if a.lba0_psn is None else a.lba0_psn
    user = a.user_clusters or media["clusters"] - (geometry.zone_offset(lba0) - geometry.zone_offset(media["lba0_psn"]))
    if a.inner_outer:
        v = [float(t) for t in a.inner_outer.split(",")]
        if len(v) not in (3, 6):
            raise SystemExit("--inner-outer takes IN,OUT,SECTORS or IN,OUT,SECTORS,C1,C2,C3")
        geo = geometry.from_inner_outer(v[0], v[1], int(v[2]), tuple(v[3:]) or (0.0, 0.0, 0.0), lba0, a.cb, a.theta0)
    else:
        geo = dict(r0_mm=a.r0, track_pitch_um=a.pitch, cb_nm=a.cb, theta0_turns=a.theta0)
    return geo, lba0, user


def phase_model(a):
    ph = dict(zone_um=a.zone_um)
    if a.radial != "aligned":
        ph["mode"] = a.radial
    for k in ("chirp", "track_jitter", "frame_jitter", "block_jitter"):
        if getattr(a, k):
            ph[k] = getattr(a, k)
    if a.block_jitter and a.block_group > 1:
        ph["block_group"] = a.block_group
    return ph


def setup(a):
    geo, lba0, user = disc_setup(a)
    wl = tuple(float(x) for x in a.wavelengths.split(","))
    palette = art.patterns_for(a.K, wl, a.dark_period, a.cb)
    lock = dict(g_m=a.gm, beam_in=5.0)
    strategy = dict(criterion=a.criterion, placeholder=a.placeholder, tie=a.tie)
    # the colours are a property of the patterns and the phase model, not of where the disc starts
    cal_geo = dict(r0_mm=DATA_ZONE_R0_MM, track_pitch_um=TRACK_PITCH_NM / 1000, cb_nm=a.cb, theta0_turns=0.0)
    cal = art.calibrate_palette(palette, a.K, cal_geo, lock, strategy, a.light, a.workdir, phase=phase_model(a))
    mixer = art.mixer_from_calibration(cal, a.light)
    return geo, palette, lock, strategy, cal, mixer


def print_palette(cal, mixer, K):
    two_over_pi = 2 / np.pi
    print("pattern  period(cb)  lambda(nm)  amplitude  /(2/pi)   vs binary bound  robust(16 drive variants)   xy")
    for c in cal:
        rob = "yes" if c["variant_diff_bits"] == 0 else "%d bits differ" % c["variant_diff_bits"]
        print("  %-5s  %8.3f   %8.1f   %.4f    %.3f      %.4f          %-14s      (%.3f, %.3f)" % (
            c["name"], c["period_cb"], c["wavelength_nm"], c["amp_designed"], c["amp_designed"] / two_over_pi,
            c["eff_vs_binary_bound"], rob, *optics.xy(np.array(c["xyz"]))))
    cov, pr = mixer.gamut_coverage()
    w = mixer.fractions(np.array([1.0, 1.0, 1.0]))
    P = np.array([c["xyz"] for c in cal])
    white = w[:3] @ P[:3] + w[3] * P[3]
    print("sRGB chromaticity triangle covered: %.1f %%" % (100 * cov))
    print("area fractions for sRGB white: R %.3f  G %.3f  B %.3f  (dark %.3f)" % tuple(w))
    print("luminance contrast white : dark pattern = %.1f : 1" % (white[1] / P[3][1]))
    return cov, white[1] / P[3][1]


def cmd_palette(a):
    _geo, palette, lock, strategy, cal, mixer = setup(a)
    print("viewing factor K = %.3f   (e.g. light at %.1f deg from the normal, viewed along the normal)" % (a.K, np.degrees(np.arcsin(min(1, a.K)))))
    print_palette(cal, mixer, a.K)
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            json.dump(cal, f, indent=1)


def _load_preview_palette(a, geo):
    wl = tuple(float(x) for x in a.wavelengths.split(","))
    palette = art.patterns_for(a.K, wl, a.dark_period, a.cb)
    phase = phase_model(a)
    if a.profile:
        P, prof = profile.load_profile(a.profile)
        light = prof.get("light", a.light)
        mixer = optics.Mixer(P[:3], dark_xyz=P[3], light=light)
        K_eff = float(prof.get("K", a.K))
        cal = None
        return palette, phase, cal, mixer, light, K_eff, "profile"
    if a.fast_palette:
        cal = preview.fast_calibrate_palette(palette, a.K, geo["cb_nm"], a.light, phase=phase)
        mixer = art.mixer_from_calibration(cal, a.light)
        return palette, phase, cal, mixer, a.light, a.K, "fast-analytic"
    _geo, palette, _lock, _strategy, cal, mixer = setup(a)
    return palette, phase, cal, mixer, a.light, a.K, "calibrated"


def _save_preview_png(path, rgb):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    art.save_png(path, rgb)


def cmd_preview(a):
    geo, lba0, user = disc_setup(a)
    palette, phase, cal, mixer, light, K_eff, pal_kind = _load_preview_palette(a, geo)

    source_kind = "image" if a.image else ("testcard" if a.testcard else "radial-testcard")
    img = None
    img_size = None
    if a.image:
        Image.MAX_IMAGE_PIXELS = None
        img = Image.open(a.image)
        img_size = img.size

    info = preview.plan_layout(
        geo, lba0, user,
        r_in=a.r_in, r_out=a.r_out, clusters=a.clusters, media=a.media,
        color_blocks=a.color_blocks, cell_um=a.cell_um, nt=a.nt,
        stripe_tracks=a.stripe_tracks, img_size=img_size, r_fit=a.fit_radius,
        source_kind=source_kind,
    )

    if source_kind == "image":
        target_rgb, active, covered = preview.sample_disc_cartesian(
            img, a.size, info["r_in_mm"], info["r_out_mm"],
            r_fit=info["r_fit_mm"], mirror=a.mirror, rotate_turns=a.rotate,
            cell_um=a.cell_um, view_mm=a.view_mm,
        )
    else:
        target_rgb, active, covered = preview.sample_disc_testcard(
            source_kind, a.size, info["r_in_mm"], info["r_out_mm"], view_mm=a.view_mm,
        )

    res = preview.evaluate_disc(
        target_rgb, active, covered, mixer, palette, K_eff, geo["cb_nm"],
        light=light, phase=phase, view_deg=a.view_deg, view_mm=a.view_mm,
    )

    cov, _ = mixer.gamut_coverage()
    w_white = mixer.fractions(np.array([1.0, 1.0, 1.0]))
    white_y = float((w_white[:3] @ mixer.P + w_white[3] * mixer.dark)[1])
    contrast = white_y / max(float(mixer.dark[1]), 1e-18)

    show_overlay = a.overlay
    target_panel = preview.draw_overlays(res["target"], info, view_mm=a.view_mm) if (show_overlay is not False) else res["target"]
    predict_panel = preview.draw_overlays(res["predict"], info, view_mm=a.view_mm) if show_overlay is True else res["predict"]
    gamut_panel = preview.draw_overlays(res["gamut"], info, view_mm=a.view_mm) if show_overlay is True else res["gamut"]
    view_panel = preview.draw_overlays(res["view"], info, view_mm=a.view_mm) if show_overlay is True else res["view"]

    panels = {
        "target": target_panel,
        "predict": predict_panel,
        "gamut": gamut_panel,
        "view": view_panel,
    }
    if a.mode == "sheet":
        sub = (
            "%s  r=%.2f..%.2f mm  %d clusters (%.2f GiB, ~%.0f min @16t)  gamut %.1f%%  contrast %.1f:1  OOG %.1f%%"
            % (a.media.upper(), info["r_in_mm"], info["r_out_mm"], info["clusters"], info["gib"],
               info["est_minutes_16t"], 100.0 * cov, contrast, res["stats"]["out_of_gamut_pct"])
        )
        out_img = preview.make_contact_sheet(
            [target_panel, predict_panel, view_panel, gamut_panel],
            [
                "Target + Physical Guides",
                "Palette Prediction (%s)" % pal_kind,
                "Viewing Angle (%.0f deg, K=%.2f)" % (a.view_deg, K_eff),
                "Gamut Clipping (intensity ~ sRGB delta) & Uncovered",
            ],
            subtitle=sub,
        )
    else:
        out_img = panels[a.mode]

    _save_preview_png(a.out, out_img)
    saved = [a.out]
    if a.save_all:
        stem, ext = os.path.splitext(a.out)
        ext = ext or ".png"
        for key, arr in panels.items():
            p_out = "%s.%s%s" % (stem, key, ext)
            _save_preview_png(p_out, arr)
            saved.append(p_out)

    report = dict(
        layout=info,
        palette_mode=pal_kind,
        K=K_eff,
        light=light,
        gamut_coverage=float(cov),
        white_dark_contrast=float(contrast),
        stats=res["stats"],
        outputs=saved,
    )
    if a.report:
        os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)

    print("== preview (%s, %s palette, K=%.3f, %s) ==" % (a.media, pal_kind, K_eff, light))
    print("disc geometry  : r0=%.4f mm, LBA 0 (PSN 0x%06X) at %.4f mm, user end %.4f mm" % (
        info["r0_mm"], info["lba0_psn"], info["r_first_mm"], info["r_last_mm"]))
    print("active burn    : r=%.3f .. %.3f mm, %d clusters (%.2f GiB), written to %.3f mm (~%.1f min on 16 threads)" % (
        info["r_in_mm"], info["r_out_mm"], info["clusters"], info["gib"], info["r_written_mm"], info["est_minutes_16t"]))
    if info["dark_arcs"]:
        arcs_str = ", ".join("%dc: %.2f mm" % (x["k"], x["r_mm"]) for x in info["dark_arcs"])
        print("parity dark arcs: %s" % arcs_str)
    if source_kind == "image":
        print("cartesian map  : %dx%d -> %dx%d (%.1f um/px, %.1f MiB), r_fit=%.2f mm, dither_cells=%d, color_blocks=%d" % (
            *info["src_size"], *info["map_size"], info["eff_um"], info["map_mib"],
            info["r_fit_mm"], info["dither_cells"], info["color_blocks"]))
    print("palette / color: gamut %.1f%% sRGB, contrast %.1f:1, mean/p95 sRGB err %.3f / %.3f" % (
        100.0 * cov, contrast, res["stats"]["mean_abs_err_srgb"], res["stats"]["p95_abs_err_srgb"]))
    print("coverage / OOG : uncovered %.2f%%, out-of-gamut %.2f%% (max clip %.3f), mean area R %.3f G %.3f B %.3f K %.3f" % (
        res["stats"]["uncovered_pct"], res["stats"]["out_of_gamut_pct"], res["stats"]["max_gamut_clip_srgb"],
        *res["stats"]["mean_area_fractions"]))
    for w in info["warnings"]:
        print("WARNING: %s" % w)
    print("saved: %s" % ", ".join(saved))


def cmd_generate(a):
    geo, palette, lock, strategy, cal, mixer = setup(a)
    _g, lba0, user = disc_setup(a)
    sp = geometry.Spiral(geo)
    off = geometry.zone_offset(lba0)
    r_first, r_last = float(sp.radius_of_cluster(off)), float(sp.radius_of_cluster(off + user))
    # the picture can only start where the image starts: at LBA 0, which is not r0 when there is a spare area
    r_in = max(a.r_in, r_first) if a.r_in else r_first
    r_out = min(a.r_out, r_last) if a.r_out else r_last
    clusters = min(a.clusters or art.clusters_for_radius(geo, r_out, lba0, user), user)
    if a.image:
        Image.MAX_IMAGE_PIXELS = None
        img = Image.open(a.image)
        r_fit = a.fit_radius or r_out
        if a.color_blocks > 0:
            # match the dither lattice to the sub-frame colour cell length at the outer radius
            cell_len_um = a.color_blocks * WOBBLE_CBS * geo["cb_nm"] * 1e-3
            dither_cells = max(int(np.ceil(2.0 * np.pi * r_out * 1000.0 / cell_len_um)), 4096)
        else:
            dither_cells = max(a.nt, 4096)
        job, (mw, mh), im_used = art.make_cartesian_job(
            a.out, img, mixer, palette, geo, r_in, r_out, clusters, lba0,
            r_fit=r_fit, mirror=a.mirror, rotate_turns=a.rotate, cell_um=a.cell_um,
            stripe_tracks=a.stripe_tracks, lock=lock, strategy=strategy, link=a.link,
            threads=a.threads, gate_um=a.gate_um, phase=phase_model(a),
            color_blocks=a.color_blocks, dither_cells=dither_cells,
            finish_mode=a.finish_mode, finish_chain=a.finish_chain, batch_clusters=a.batch_clusters,
        )
        # lightweight polar target for `verify` comparison previews
        nr_t = min(max(int(np.ceil((r_out - r_in) / 0.1)), 64), 1024)
        nt_t = 1024
        srgb = art.sample_image(im_used, nr_t, nt_t, r_in, r_out, r_fit, a.mirror, a.rotate)
        eff_um = 2.0 * r_fit * 1000.0 / min(mw, mh)
        print("cartesian map: %d x %d (%.1f um/px, %.1f MiB), dither_cells=%d, color_blocks=%d" % (
            mw, mh, eff_um, mw * mh * len(palette) / 2 ** 20, dither_cells, a.color_blocks))
    else:
        # Radial grid of the mixture map.  In stripe mode the grid must start at r0:
        # core/src/gen.rs looks a row up from the absolute track number
        # (track / stripe_tracks), and track 0 is the data-zone start.  --r-in is
        # applied below as a mask (and to the test-card pattern annulus); it is not
        # the stripe-grid origin, or the cells would shift by a fractional row.
        if a.stripe_tracks > 0:
            cell = a.stripe_tracks * geo["track_pitch_um"] / 1000.0
            g_in = geo["r0_mm"]
        else:
            cell = (a.cell_um if a.cell_um > 0 else 50.0) / 1000.0
            g_in = r_in
        nr = int(np.ceil((r_out - g_in) / cell))
        g_out = g_in + nr * cell
        nt = a.nt
        ss = 2                                                   # 2x2 supersampling, averaged in linear light
        if a.testcard:
            fine = art.testcard(nr * ss, nt * ss, g_in, g_out,
                                pattern_in=r_in, pattern_out=r_out)
        else:
            fine = art.testcard_radial(nr * ss, nt * ss, g_in, g_out,
                                       pattern_in=r_in, pattern_out=r_out)
        # The chart starts at r_in but the map grid starts at g_in (stripe
        # alignment).  Extend the first/last chart row over the unused grid so
        # the 2x2 average at the r_in / r_out boundary does not blend the chart
        # with the zero mask.  Rows outside r_in..r_out are still zeroed below.
        radii = g_in + (np.arange(nr * ss) + 0.5) / (nr * ss) * (g_out - g_in)
        first = int(np.searchsorted(radii, r_in))
        last = int(np.searchsorted(radii, r_out, side="right")) - 1
        if 0 < first < len(radii):
            fine[:first] = fine[first]
        if 0 <= last < len(radii) - 1:
            fine[last + 1:] = fine[last]
        lin = optics.srgb_to_linear(fine).reshape(nr, ss, nt, ss, 3).mean(axis=(1, 3))
        srgb = optics.linear_to_srgb(lin)
        rr = g_in + (np.arange(nr) + 0.5) * cell
        srgb[(rr < r_in) | (rr > r_out)] = 0.0
        job = art.make_job(a.out, srgb, mixer, palette, geo, g_in, g_out, clusters, lba0, stripe_tracks=a.stripe_tracks, lock=lock,
                           strategy=strategy, link=a.link, threads=a.threads, gate_um=a.gate_um, phase=phase_model(a),
                           color_blocks=a.color_blocks, dither_cells=max(nt, 4096),
                           finish_mode=a.finish_mode, finish_chain=a.finish_chain, batch_clusters=a.batch_clusters)
    meta = dict(K=a.K, light=a.light, calibration=cal, cell_um=a.cell_um)
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=1)
    np.save(a.out + ".target.npy", srgb.astype(np.float32))
    print("palette:")
    print_palette(cal, mixer, a.K)
    print("%s: LBA 0 = PSN 0x%06X at r = %.4f mm, user area %d clusters up to r = %.4f mm" % (a.media, lba0, r_first, user, r_last))
    print("generating %d clusters (%.2f GiB of user data, radius %.3f .. %.3f mm) -> %s" % (
        clusters, clusters * 65536 / 2 ** 30, r_first, float(sp.radius_of_cluster(off + clusters)), a.out))
    if a.gpu:
        st = runner.generate_gpu(job, dll=a.gpu_dll, batch=a.gpu_batch, warmup=a.gpu_warmup,
                                 bis_suffix=a.gpu_bis_suffix or a.bis_suffix)
    else:
        st = runner.generate(job, bis_suffix=a.bis_suffix)
    print(json.dumps(st, indent=1))
    json.dump(st, open(a.out + ".gen.json", "w"), indent=1)


def _card_finish(a, info):
    """layout table, legend and the summary line of a card run"""
    from . import card
    with open(a.out + ".card.md", "w", encoding="utf-8") as f:      # not the locale's code page (Windows)
        f.write(card.table(info) + "\n")
    card.legend(info, a.out + ".legend.png")
    print(card.table(info))
    if a.layout_only:
        print("layout only, nothing generated: the full image would be %d clusters = %.2f GiB" % (
            info["clusters"], info["clusters"] * 65536 / 2 ** 30))
    else:
        print("image: %s (%d clusters = %.2f GiB), layout: %s.card.json / .card.md / .legend.png" % (
            a.out, info["clusters"], info["clusters"] * 65536 / 2 ** 30, a.out))


def cmd_card(a):
    from . import card
    geo, lba0, user = disc_setup(a)
    wl = tuple(float(x) for x in a.wavelengths.split(","))
    d = geometry.describe(geo, lba0, user)
    print("%s: LBA 0 = PSN 0x%06X at r = %.4f mm, user area %d clusters up to r = %.4f mm" % (a.media, lba0, d["r_lba0_mm"], user, d["r_end_mm"]))
    bands = card.red_bands(K=a.K, wavelengths=wl, runs=a.runs) if a.kind == "red" else None
    info = card.build(a.out, geo, lba0, user, K=a.K, wavelengths=wl, dark_period=a.dark_period, light=a.light,
                      lock=dict(g_m=a.gm, beam_in=5.0), workdir=a.workdir, bands=bands, r_in=a.r_in or None,
                      r_out=a.r_out or None, threads=a.threads, verify=not a.no_verify, scale=a.scale,
                      layout_only=a.layout_only, finish_mode=a.finish_mode, finish_chain=a.finish_chain,
                      batch_clusters=a.batch_clusters)
    _card_finish(a, info)


def cmd_calchart(a):
    from . import card
    geo, lba0, user = disc_setup(a)
    wl = tuple(float(x) for x in a.wavelengths.split(","))
    d = geometry.describe(geo, lba0, user)
    print("%s: LBA 0 = PSN 0x%06X at r = %.4f mm, user area %d clusters up to r = %.4f mm" % (a.media, lba0, d["r_lba0_mm"], user, d["r_end_mm"]))
    info = card.build(a.out, geo, lba0, user, K=a.K, wavelengths=wl, dark_period=a.dark_period, light=a.light,
                      lock=dict(g_m=a.gm, beam_in=5.0), workdir=a.workdir, bands=card.cal_bands(),
                      r_in=a.r_in or None, r_out=a.r_out or None, threads=a.threads, verify=not a.no_verify,
                      scale=a.scale, layout_only=a.layout_only, finish_mode=a.finish_mode,
                      finish_chain=a.finish_chain, batch_clusters=a.batch_clusters)
    _card_finish(a, info)


def cmd_twist(a):
    v = [float(t) for t in a.inner_outer.split(",")]
    if len(v) not in (3, 6):
        raise SystemExit("--inner-outer takes IN,OUT,SECTORS or IN,OUT,SECTORS,C1,C2,C3")
    lba0 = geometry.MEDIA[a.media]["lba0_psn"] if a.lba0_psn is None else a.lba0_psn
    pairs = [tuple(float(t) for t in m.split(":")) for m in a.measure.split(",")]
    radii, angles = [p[0] for p in pairs], [p[1] for p in pairs]
    coeffs = tuple(v[3:]) or (0.0, 0.0, 0.0)
    inner, outer, c, res = geometry.fit_twist(v[0], v[1], int(v[2]), radii, angles, coeffs, lba0, a.cb, a.fit_linear)
    print("generated with : inner %.9f mm, outer %.9f mm, %d sectors, coefficients %s" % (v[0], v[1], int(v[2]), list(coeffs)))
    print("fitted         : inner %.9f mm (%+.1f nm), outer %.9f mm (%+.1f nm), coefficients %s" % (
        inner, (inner - v[0]) * 1e6, outer, (outer - v[1]) * 1e6, [float("%.6g" % x) for x in c]))
    print("ring radius (mm)   seen (deg)   left over after the fit (deg)")
    for r, m, e in zip(radii, angles, res):
        print("   %8.3f        %+7.2f        %+6.2f" % (r, m - angles[0], e))
    tail = "" if not any(c) else ",%.10g,%.10g,%.10g" % c
    print("next card: --inner-outer %.9f,%.9f,%d%s" % (inner, outer, int(v[2]), tail))


def cmd_verify(a):
    job = json.load(open(a.job))
    meta = json.load(open(job["out"] + ".meta.json"))
    cal = meta["calibration"]
    mixer = art.mixer_from_calibration(cal, meta["light"])
    m = job["map"]
    g = job["geometry"]
    # radial preview cells = whole colour-stripe periods, aligned with the stripes
    stripe_um = job.get("stripe_tracks", 0) * g["track_pitch_um"]
    cell_um = stripe_um * max(1, round(a.cell_um / stripe_um)) if stripe_um > 0 else a.cell_um
    written_r = art.radius_of_cluster(g, job["clusters"] + (job["lba0_psn"] - DATA_ZONE_FIRST_PSN) // 32)
    r_in = g["r0_mm"]
    nr = max(1, int((min(m["r_out_mm"], written_r) - r_in) * 1000 / cell_um))     # a job thinner than one preview cell
    r_out = r_in + nr * cell_um / 1000
    nt = a.nt
    if a.clusters:
        job["clusters"] = a.clusters
    acc_path = job["out"] + ".acc"
    if a.gpu:
        st = runner.verify_gpu(job, variants_every=a.variants_every, acc=(acc_path, nr, nt, r_in, r_out),
                               dll=a.gpu_dll, batch=a.gpu_batch)
    else:
        st = runner.verify(job, variants_every=a.variants_every, acc=(acc_path, nr, nt, r_in, r_out))
    acc, n = runner.load_acc(acc_path, nr, nt, len(job["palette"]))
    rgb, area = art.preview_polar(acc, n, cal, mixer)
    size = a.size
    art.save_png(job["out"] + ".preview.png", art.polar_to_cartesian(rgb, r_in, r_out, size, a.view_mm))
    art.save_png(job["out"] + ".preview_polar.png", rgb.transpose(1, 0, 2))
    tgt = np.load(job["out"] + ".target.npy")
    art.save_png(job["out"] + ".target.png", art.polar_to_cartesian(tgt, m["r_in_mm"], m["r_out_mm"], size, a.view_mm))
    os.unlink(acc_path)
    # ---- report ----
    print("== verification of %s : user data -> EDC/scramble/LDC/BIS -> 17PP with greedy DC control ==" % job["out"])
    print("clusters %d, hand-over chain breaks %d, RDS range %d..%d" % (st["clusters"], st["chain_breaks"], st["rds_min"], st["rds_max"]))
    print("pattern   frames      coherent amplitude   /(2/pi)   vs binary bound   incl. parity+linking")
    for p in st["patterns"]:
        if p["frames"]:
            print("  %-6s %9d      %.4f             %.3f      %.4f            %.4f" % (
                p["name"], p["frames"], p["amp_coherent"], p["amp_coherent"] / (2 / np.pi), p["eff_vs_binary_bound"], p["amp_coherent_all"]))
    if st["variant_clusters"]:
        worst = max(st["variant_diff_bits"])
        print("drive-variant check on %d clusters (%d designed channel bits each run):" % (st["variant_clusters"], st["designed_bits_checked"]))
        for (c, p, t), d in zip(STRATS, st["variant_diff_bits"]):
            print("   %-5s placeholder=%d tie=%d : %d differing bits" % (c, p, t, d))
        base = [d for (c, p, t), d in zip(STRATS, st["variant_diff_bits"]) if c in ("end", "pre")]
        if worst == 0:
            print("   -> designed frames are IDENTICAL under all 16 greedy variants")
        else:
            print("   -> block-end criteria (end/pre): %s; worst variant differs in %d of %d bits (%.1e) = %d DC blocks that flip and are re-locked at the next DC point" % (
                "IDENTICAL" if max(base) == 0 else "%d bits differ" % max(base), worst, st["designed_bits_checked"], worst / st["designed_bits_checked"], worst // 69))
    # colour error of the preview against the request, where the map is covered
    ok = n.sum(axis=-1) > 0
    if ok.any():
        lin_t = optics.srgb_to_linear(tgt.astype(np.float64))
        fr = mixer.fractions(tgt.astype(np.float64))[..., :3]
        if nr > tgt.shape[0] or nt > tgt.shape[1]:
            # preview grid is finer than `.target.npy`: pull from `tgt` instead of scattering (which leaves zero holes)
            pr = r_in + (np.arange(nr) + 0.5) / nr * (r_out - r_in)
            ti_r = np.floor((pr - m["r_in_mm"]) / (m["r_out_mm"] - m["r_in_mm"]) * tgt.shape[0]).astype(int)
            in_r = (ti_r >= 0) & (ti_r < tgt.shape[0])
            ti_rc = np.clip(ti_r, 0, tgt.shape[0] - 1)
            ti_c = np.clip(np.floor((np.arange(nt) + 0.5) / nt * tgt.shape[1]).astype(int), 0, tgt.shape[1] - 1)
            t2 = np.zeros((nr, nt, 3))
            t2[in_r] = tgt[ti_rc[in_r]][:, ti_c]
            exp = np.zeros((nr, nt, 3))
            exp[in_r] = mixer.render(fr[ti_rc[in_r]][:, ti_c])
            ok_cmp = ok & in_r[:, None]
        else:
            # requested picture averaged (in linear light) over every preview cell
            tr = m["r_in_mm"] + (np.arange(tgt.shape[0]) + 0.5) / tgt.shape[0] * (m["r_out_mm"] - m["r_in_mm"])
            ci = np.floor((tr - r_in) / (r_out - r_in) * nr).astype(int)
            cj = np.floor((np.arange(tgt.shape[1]) + 0.5) / tgt.shape[1] * nt).astype(int)
            acc_t = np.zeros((nr, nt, 3)); cnt_t = np.zeros((nr, nt, 1))
            okr = (ci >= 0) & (ci < nr)
            np.add.at(acc_t, (ci[okr][:, None], cj[None, :]), lin_t[okr])
            np.add.at(cnt_t, (ci[okr][:, None], cj[None, :]), 1.0)
            t2 = optics.linear_to_srgb(acc_t / np.maximum(cnt_t, 1))
            # what the palette can show at best for this request (black level lifted by the haze)
            # (the mixture is linear in area, so average area fractions.  With colour stripes the
            #  generator uses ONE map row per radial pixel cell: the row at the cell centre.)
            acc_f = np.zeros((nr, nt, 3)); cnt_f = np.zeros((nr, nt, 1))
            if stripe_um > 0:
                ncell = int(round((r_out - r_in) * 1000 / stripe_um))
                rc = r_in + (np.arange(ncell) + 0.5) * stripe_um / 1000
                rows = np.clip(((rc - m["r_in_mm"]) / (m["r_out_mm"] - m["r_in_mm"]) * tgt.shape[0]).astype(int), 0, tgt.shape[0] - 1)
                pc = np.floor((rc - r_in) / (r_out - r_in) * nr).astype(int)
            else:
                rows, pc = np.arange(tgt.shape[0])[okr], ci[okr]
            np.add.at(acc_f, (pc[:, None], cj[None, :]), fr[rows])
            np.add.at(cnt_f, (pc[:, None], cj[None, :]), 1.0)
            exp = mixer.render(acc_f / np.maximum(cnt_f, 1))
            ok_cmp = ok & (cnt_t[..., 0] > 0)
        art.save_png(job["out"] + ".target_polar.png", t2.transpose(1, 0, 2))
        art.save_png(job["out"] + ".expected_polar.png", exp.transpose(1, 0, 2))
        if ok_cmp.any():
            e1 = np.abs(rgb - exp)[ok_cmp]
            e2 = np.abs(rgb - t2)[ok_cmp]
            print("simulated burn vs palette prediction (sRGB units): mean abs error %.3f, 95th percentile %.3f" % (e1.mean(), np.percentile(e1, 95)))
            print("simulated burn vs requested picture      : mean abs error %.3f, 95th percentile %.3f  (includes the black-level lift)" % (e2.mean(), np.percentile(e2, 95)))
            st["err_vs_expected"] = float(e1.mean())
            st["err_vs_target"] = float(e2.mean())
    print("preview: %s.preview.png   target: %s.target.png" % (job["out"], job["out"]))
    st["preview"] = job["out"] + ".preview.png"
    json.dump(st, open(job["out"] + ".verify.json", "w"), indent=1)


def add_artwork_args(p):
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image")
    src.add_argument("--testcard", action="store_true", help="built-in test card (colour bands, hue wheel, grey wedge, saturation ramps)")
    src.add_argument("--radial-testcard", action="store_true",
                     help="full-circle ring test card; needs >=25.5 mm radial extent "
                          "(R/G/B 1 mm each, grey 10 mm, colour 10 mm)")
    p.add_argument("--out", required=True)
    p.add_argument("--r-in", type=float, default=0.0, help="inner radius of the picture (mm), default: the radius of LBA 0")
    p.add_argument("--r-out", type=float, default=0.0, help="outer radius of the picture (mm), default: the end of the user area")
    p.add_argument("--fit-radius", type=float, default=None, help="disc radius that touches the image border")
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--rotate", type=float, default=0.0, help="rotate the picture (turns)")
    p.add_argument("--clusters", type=int, default=0, help="number of clusters to write (default: up to r-out)")
    p.add_argument("--cell-um", type=float, default=50.0,
                   help="target pixel size (um): radial grid for test cards, or anti-alias cap for Cartesian image maps (0 = native image resolution)")
    p.add_argument("--nt", type=int, default=4096, help="angular resolution of the mixture map")
    p.add_argument("--color-blocks", type=int, default=0,
                   help="DC blocks (5.14 um each) per colour cell along the track; 0 = whole frame (144 um), "
                        "4 = ~20.6 um (aligned with default --block-group 4)")
    p_adv = p.add_argument_group("advanced / experimental layout options")
    p_adv.add_argument("--stripe-tracks", type=int, default=0,
                       help="0 = mix colours track by track (dither, default); n > 0 = contiguous colour stripes inside radial pixels of "
                            "n tracks (experimental, only useful with --radial aligned)")
    p_adv.add_argument("--gate-um", type=float, default=0.0,
                       help="> 0: make brightness by switching blocks of this arc length to the dark pattern (keeps colour stripes wide)")


def main(argv=None):
    # The card layout table has non-ASCII column titles.  Output redirected to a file or pipe uses
    # the locale's code page (e.g. on Windows): never let that end an hour-long run with an exception.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    ap = argparse.ArgumentParser(prog="rayink", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("palette", help="calibrate and print the pattern palette")
    add_common(p)
    p.add_argument("--save", default=None, help="also write the calibration (JSON) to this file, e.g. for tools/plot_gamut.py")
    p.set_defaults(fn=cmd_palette)
    pr = sub.add_parser("preview", help="fast pre-generation disc layout diagnostics and visual preview")
    add_common(pr)
    add_artwork_args(pr)
    pr_opts = pr.add_argument_group("preview options")
    pr_opts.add_argument("--mode", choices=["sheet", "predict", "target", "gamut", "view"], default="sheet",
                         help="output view: 2x2 contact sheet (default), palette prediction, target framing, gamut clipping, or viewing-angle dispersion")
    ov = pr_opts.add_mutually_exclusive_group()
    ov.add_argument("--overlay", dest="overlay", action="store_true", default=None,
                    help="draw physical disc guides, LBA 0 / end radii, dark arcs, and azimuth ticks on all panels")
    ov.add_argument("--no-overlay", dest="overlay", action="store_false",
                    help="disable physical guide overlays")
    pr_opts.add_argument("--view-deg", type=float, default=0.0, help="viewing azimuth (deg) for the dispersion sector preview")
    pr_opts.add_argument("--size", type=int, default=1200, help="disc canvas width/height in pixels per panel")
    pr_opts.add_argument("--view-mm", type=float, default=60.0, help="half width of the rendered disc view (mm)")
    pr_opts.add_argument("--fast-palette", action="store_true",
                         help="use fast analytic palette approximation (no Rust calibration needed)")
    pr_opts.add_argument("--profile", default=None, help="optional measured colour profile JSON from tools/fit_profile.py")
    pr_opts.add_argument("--save-all", action="store_true", help="also save individual target/predict/view/gamut PNGs next to --out")
    pr_opts.add_argument("--report", default=None, help="write layout and diagnostic metrics to a JSON file")
    pr.set_defaults(fn=cmd_preview)
    default_gpugen_lib = "out/rayink_gpugen.dll" if os.name == "nt" else "out/librayink_gpugen.so"
    g = sub.add_parser("generate", help="image or test card -> user data image")
    add_common(g)
    add_artwork_args(g)
    g.add_argument("--bis-suffix", action="store_true",
                   help="enable opt-in split-layer suffix memo for fixed-BIS blocks (CPU or GPU)")
    g.add_argument("--gpu", action="store_true", help="use CUDA generator (gpugen + %s)" % default_gpugen_lib)
    g.add_argument("--gpu-dll", default=default_gpugen_lib, help="path to CUDA generator shared library")
    g.add_argument("--gpu-batch", type=int, default=0, help="clusters per GPU batch (0 = auto)")
    g.add_argument("--gpu-warmup", type=int, default=0, help="CPU warmup clusters for memo table (0 = auto)")
    g.add_argument("--gpu-bis-suffix", action="store_true",
                   help="enable precomputed suffix-memo acceleration for BIS blocks on GPU")
    g.set_defaults(fn=cmd_generate)
    c = sub.add_parser("card", help="ring test card: modes, drive models and index rings side by side")
    add_common(c)
    c.add_argument("--out", required=True)
    c.add_argument("--kind", choices=["default", "red"], default="default",
                   help="default: full diagnostic ring card; red: pure-red phase-cell ladder (block_group sweep)")
    c.add_argument("--runs", type=int, default=2, help="with --kind red: how often the ladder is repeated at other radii")
    c.add_argument("--r-in", type=float, default=0.0, help="inner radius of the card (mm), default: the radius of LBA 0")
    c.add_argument("--r-out", type=float, default=0.0, help="outer radius of the card (mm), default: the end of the user area")
    c.add_argument("--no-verify", action="store_true", help="skip the simulated-burn check of every band")
    c.add_argument("--scale", type=float, default=1.0, help="multiply all band widths (0.5: half the radial extent and about 40 %% of the data)")
    c.add_argument("--layout-only", action="store_true", help="plan the card, write .card.json / .card.md / .legend.png; generate no image")
    c.set_defaults(fn=cmd_card)
    q = sub.add_parser("calchart", help="colour-calibration chart: patches of known area fraction, to fit the primary colours from a photo")
    add_common(q)
    q.add_argument("--out", required=True)
    q.add_argument("--r-in", type=float, default=0.0, help="inner radius of the chart (mm), default: the radius of LBA 0")
    q.add_argument("--r-out", type=float, default=0.0, help="outer radius of the chart (mm), default: the end of the user area")
    q.add_argument("--no-verify", action="store_true", help="skip the simulated-burn check of every patch")
    q.add_argument("--scale", type=float, default=1.0, help="multiply all patch widths (small: quick check that the commands work)")
    q.add_argument("--layout-only", action="store_true", help="plan the chart, write the layout table and the legend; generate no image")
    q.set_defaults(fn=cmd_calchart)
    t = sub.add_parser("twist", help="correct the geometry from the index rings of a burnt test card")
    t.add_argument("--media", choices=sorted(geometry.MEDIA), default="bd-r")
    t.add_argument("--lba0-psn", type=lambda s: int(s, 0), default=None)
    t.add_argument("--cb", type=float, default=CHANNEL_BIT_NM)
    t.add_argument("--inner-outer", required=True, metavar="IN,OUT,SECTORS[,C1,C2,C3]", help="the preset the card was generated with")
    t.add_argument("--measure", required=True, metavar="R:DEG,R:DEG,...",
                   help="for every index ring: radius (mm) and how far its red spoke is rotated against the red spoke "
                        "of the innermost ring, in degrees, positive towards the green spoke")
    t.add_argument("--fit-linear", action="store_true", help="also fit the linear pitch coefficient (needs 4 rings)")
    t.set_defaults(fn=cmd_twist)
    v = sub.add_parser("verify", help="simulate the burn of a generated image and analyse it")
    v.add_argument("--job", required=True)
    v.add_argument("--variants-every", type=int, default=64, help="check all 16 drive variants on every n-th cluster")
    v.add_argument("--clusters", type=int, default=0)
    v.add_argument("--cell-um", type=float, default=100.0)
    v.add_argument("--nt", type=int, default=720, help="angular preview cells (keep cells >= one frame = 144 um long)")
    v.add_argument("--size", type=int, default=1200)
    v.add_argument("--view-mm", type=float, default=60.0, help="half width of the rendered view (mm)")
    default_cuda_lib = "out/rayink_cuda.dll" if os.name == "nt" else "out/librayink_cuda.so"
    v.add_argument("--gpu", action="store_true", help="use CUDA verifier (vgpu + %s)" % default_cuda_lib)
    v.add_argument("--gpu-dll", default=default_cuda_lib, help="path to CUDA verifier shared library")
    v.add_argument("--gpu-batch", type=int, default=0, help="clusters per GPU batch (0 = auto)")
    v.set_defaults(fn=cmd_verify)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
