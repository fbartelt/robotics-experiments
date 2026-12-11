# %%
"""Reproduce the Figure 3 false-positive comparison from matched random samples.

Install the accompanying geometry and distance modules under uaibot/gpu.
The reference uses python-fcl. PDF export uses Plotly and Kaleido with Chrome
or Chromium. The extended PDF also uses pypdf. Outputs are written to the
path prefix passed with --output-prefix.

Pass --run-extended for the cross-product sweep and smooth-minimum comparison
with the same seeds, geometries and false-positive metric.
The smooth-minimum comparison uses the same normalized LSE maximum and sets
the blend thickness to the exponential minimum's offset at a tie.

The LSE-only PDF sweeps a shared inner and outer temperature. The NPZ also
records serial CPU timings for full Hölder evaluations from cached local geometry.
"""

import argparse
import os
import platform
from functools import lru_cache, partial
from math import log, sqrt
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter_ns

import fcl
import numpy as np
import torch
import uaibot as ub
from scipy.spatial import ConvexHull
from scipy.special import logsumexp
from tqdm import tqdm

from uaibot.gpu.distance import _holder_directions, holder_distance
from uaibot.gpu.geometry import get_VEF_from_polytope, pairwise_edge_cross_directions

FACE_COUNTS = (4, 6, 8, 12, 20)
IDENTITY = np.eye(4)
EXTENDED_ETA_VALUES = (0.0, 1e-3, 1e-2, 1e-1, 1.0)
LSE_SWEEP_TEMPERATURES = (1e-4, 1e-3, 3e-3, 1e-2, 3e-2)
HOLDER_GAMMA = 2.0
HOLDER_EPS = 1e-3
CIRCULAR_SCALE = 2.0 + sqrt(2.0)


def random_htm(
    translation_max=(1.0, 1.0, 1.0),
    translation_min=(-1.0, -1.0, -1.0),
    rotation_max=(2 * np.pi, 2 * np.pi, 2 * np.pi),
    rotation_min=(0.0, 0.0, 0.0),
    rng=None,
    seed=None,
):
    if rng is None:
        rng = np.random.default_rng(seed)
    translation = rng.uniform(translation_min, translation_max)
    rotation = rng.uniform(rotation_min, rotation_max)
    R = (
        ub.Utils.rotx(rotation[0])
        @ ub.Utils.roty(rotation[1])
        @ ub.Utils.rotz(rotation[2])
    )
    htm = np.array(ub.Utils.trn(translation) @ R)
    return htm


def platonic_vertices(n_faces):
    phi = (1 + np.sqrt(5)) / 2  # golden ratio

    # Canonical vertices with circumradius = 1 (local frame, center at origin)
    match n_faces:
        case 4:  # tetrahedron
            v = np.array(
                [[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
            ) / np.sqrt(3)

        case 6:  # cube
            v = np.array(
                [
                    [-1.0, -1, -1],
                    [-1, -1, 1],
                    [-1, 1, -1],
                    [-1, 1, 1],
                    [1, -1, -1],
                    [1, -1, 1],
                    [1, 1, -1],
                    [1, 1, 1],
                ]
            ) / np.sqrt(3)

        case 8:  # octahedron
            v = np.array(
                [[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
            )  # already radius 1

        case 12:  # dodecahedron
            # all 20 vertices have norm √3 – scale to 1
            verts = []
            # (±1, ±1, ±1)
            for x in (-1, 1):
                for y in (-1, 1):
                    for z in (-1, 1):
                        verts.append([x, y, z])
            # (0, ±φ, ±1/φ) and cyclic permutations
            for a in (-phi, phi):
                for b in (-1 / phi, 1 / phi):
                    verts.append([0, a, b])
                    verts.append([b, 0, a])
                    verts.append([a, b, 0])
            v = np.array(verts) / np.sqrt(3)

        case 20:  # icosahedron
            verts = []
            norm_factor = np.sqrt(1 + phi**2)
            # cyclic permutations of (0, ±1, ±φ)
            for a in (-1, 1):
                for b in (-phi, phi):
                    verts.append([0, a, b])
                    verts.append([b, 0, a])
                    verts.append([a, b, 0])
            v = np.array(verts) / norm_factor

        case _:
            raise ValueError(
                f"Unsupported number of faces: {n_faces}. "
                "Must be one of {4, 6, 8, 12, 20}."
            )

    return v


@lru_cache(maxsize=None)
def polyhedron_template(n_faces, elongation):
    """Cache unit-circumradius vertices, FCL triangles, unit edges and face normals."""
    vertices = platonic_vertices(n_faces)
    vertices[:, 0] *= elongation
    vertices /= np.linalg.norm(vertices, axis=1).max()

    hull = ConvexHull(vertices)
    _, first = np.unique(hull.equations.round(10), axis=0, return_index=True)
    planes = hull.equations[np.sort(first)]

    # FCL Convex takes a leading vertex count and outward winding for each face.
    triangles = hull.simplices.copy()
    v0, v1, v2 = vertices[triangles].transpose(1, 0, 2)
    outward = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), hull.equations[:, :3])
    triangles[outward < 0] = triangles[outward < 0][:, [0, 2, 1]]
    fcl_faces = np.column_stack((np.full(len(triangles), 3), triangles))
    _, edges, normals = get_VEF_from_polytope(
        IDENTITY, planes[:, :3], -planes[:, 3], device="cpu", dtype=torch.float64
    )
    return vertices, fcl_faces.ravel().tolist(), edges, normals


def sample_configuration(seed):
    """Preserve the original seed stream for shapes, radii and relative pose."""
    rng = np.random.default_rng(seed)
    htm_b = random_htm(translation_max=(2, 2, 2), translation_min=(-2, -2, -2), rng=rng)
    radius_a = rng.uniform(1e-2, 1.0)
    faces_a = rng.choice(FACE_COUNTS)
    faces_b = rng.choice(FACE_COUNTS)
    radius_b = rng.uniform(1e-2, 1.0)
    return faces_a, radius_a, faces_b, radius_b, htm_b


def to_world_geometry(local_vertices, edges, normals, htm):
    rotation, translation = htm[:3, :3], htm[:3, 3]
    world_vertices = local_vertices @ rotation.T + translation
    rotation_t = torch.from_numpy(rotation.T)
    return world_vertices, (edges @ rotation_t)[None], (normals @ rotation_t)[None]


def build_geometry(n_faces, radius, htm, elongation):
    vertices, fcl_faces, edges, normals = polyhedron_template(n_faces, elongation)
    local_vertices = radius * vertices
    shape = fcl.Convex(local_vertices, len(fcl_faces) // 4, fcl_faces)
    obj = fcl.CollisionObject(shape, fcl.Transform(htm[:3, :3], htm[:3, 3]))
    return (obj, *to_world_geometry(local_vertices, edges, normals, htm))


def holder_at_pose(configuration, elongation, eta_cross):
    faces_a, radius_a, faces_b, radius_b, htm_b = configuration
    geometry = []
    for faces, radius, pose in ((faces_a, radius_a, IDENTITY), (faces_b, radius_b, htm_b)):
        vertices, _, edges, normals = polyhedron_template(faces, elongation)
        v, e, n = to_world_geometry(radius * vertices, edges, normals, pose)
        geometry.extend((torch.from_numpy(v)[None], e, torch.cat((n, -n), dim=1)))
    return holder_distance(
        *geometry, gamma=HOLDER_GAMMA, eps=HOLDER_EPS, eta_cross=eta_cross
    )


def benchmark_holder(seeds, elongation, eta_cross, repeats):
    """Time the complete forward distance from cached local geometry and poses."""
    latencies = np.empty((2, len(seeds), 2, repeats), dtype=np.int64)
    axes = np.empty((2, len(seeds), 2), dtype=np.int64)
    vertex_pairs = np.empty((2, len(seeds)), dtype=np.int64)
    etas = (-1.0, eta_cross)

    with torch.inference_mode():
        for panel, stretch in enumerate((1.0, elongation)):
            for faces in FACE_COUNTS:
                polyhedron_template(faces, stretch)
            warmup = (12, 0.5, 12, 0.5, IDENTITY)
            for eta in etas:
                holder_at_pose(warmup, stretch, eta)

            for i, seed in enumerate(seeds):
                configuration = sample_configuration(seed)
                faces_a, _, faces_b, _, _ = configuration
                va, _, ea, na = polyhedron_template(faces_a, stretch)
                vb, _, eb, nb = polyhedron_template(faces_b, stretch)
                vertex_pairs[panel, i] = len(va) * len(vb)
                reduced_axes = 2 * (len(na) + len(nb) + len(ea) + len(eb))
                axes[panel, i] = (reduced_axes, reduced_axes + 4 * len(ea) * len(eb))
                for repeat in range(repeats):
                    order = (0, 1) if (i + repeat) % 2 == 0 else (1, 0)
                    for method in order:
                        start = perf_counter_ns()
                        holder_at_pose(configuration, stretch, etas[method])
                        latencies[panel, i, method, repeat] = perf_counter_ns() - start

    return latencies, axes, vertex_pairs


def max_projection_gap(axes, vertices_a, vertices_b):
    """Hard maximum of the directional projection gaps."""
    min_a = (axes @ vertices_a.T).min(axis=1)
    max_b = (axes @ vertices_b.T).max(axis=1)
    return float((min_a - max_b).max())


# Normalized scalar kernels from https://iquilezles.org/articles/smin/.
# For these kernels the correction below min(a, b) equals k when a = b.
def root_correction(gap, k):
    radius = 2.0 * k
    return radius * (k / (np.hypot(gap, radius) + gap))


def sigmoid_correction(gap, k):
    with np.errstate(over="ignore"):
        scaled = gap / k
        return np.divide(
            gap, np.expm1(scaled), out=np.full_like(gap, k), where=scaled > 0.0
        )


def polynomial_correction(gap, k, degree):
    h = np.maximum(1.0 - gap / (2.0 * degree * k), 0.0)
    return k * h**degree


def quartic_correction(gap, k):
    h = np.maximum(1.0 - gap / (16.0 / 3.0 * k), 0.0)
    return (k / 3.0) * h**3 * (4.0 - h)


def circular_correction(gap, k):
    radius = CIRCULAR_SCALE * k
    h = np.maximum(1.0 - gap / radius, 0.0)
    # Rationalized form of the circular correction near h = 0.
    return radius * h**2 / (1.0 + h + np.sqrt(1.0 + h * (2.0 - h)))


PAIRWISE_SMOOTH_MINIMA = (
    ("Root", root_correction),
    ("Sigmoid", sigmoid_correction),
    ("Quadratic polynomial", partial(polynomial_correction, degree=2)),
    ("Cubic polynomial", partial(polynomial_correction, degree=3)),
    ("Quartic polynomial", quartic_correction),
    ("Circular", circular_correction),
)
SMOOTH_MIN_LABELS = tuple(label for label, _ in PAIRWISE_SMOOTH_MINIMA) + (
    "Circular geometric",
)


def balanced_smooth_min(values, k, correction):
    """Apply a binary smooth minimum in a fixed tree over the vertex-pair order."""
    while values.shape[-1] > 1:
        paired = values.shape[-1] - values.shape[-1] % 2
        a = values[..., :paired:2]
        b = values[..., 1:paired:2]
        merged = np.minimum(a, b) - correction(np.abs(a - b), k)
        values = (
            np.concatenate((merged, values[..., paired:]), axis=-1)
            if paired < values.shape[-1]
            else merged
        )
    return values[..., 0]


def circular_geometric_min(values, k):
    """Reduce the geometric circular minimum by accumulating squared deficits."""
    radius = CIRCULAR_SCALE * k
    deficits = np.maximum(radius - values, 0.0)
    return np.maximum(radius, values.min(axis=-1)) - np.linalg.norm(deficits, axis=-1)


def smooth_min_scores(projections_a, projections_b, k, outer_temp):
    """Replace the inner exponential minimum on the same signed projections."""
    n_axes = projections_a.shape[0]
    values = (projections_a[:, :, None] - projections_b[:, None, :]).reshape(n_axes, -1)
    minima = [
        balanced_smooth_min(values, k, kernel) for _, kernel in PAIRWISE_SMOOTH_MINIMA
    ]
    minima.append(circular_geometric_min(values, k))
    # Use the same normalized LSE maximum as the exponential baseline.
    return outer_temp * (logsumexp(np.stack(minima) / outer_temp, axis=1) - log(n_axes))


def lse_temperature_scores(projections_a, projections_b, temperatures):
    """Use the same temperature in both conservative LSE reductions."""
    temperatures = np.asarray(temperatures, dtype=float)
    scale = temperatures[:, None, None]
    soft_min_scaled = -(
        logsumexp(-projections_a / scale, axis=2)
        + logsumexp(projections_b / scale, axis=2)
    )
    return temperatures * (
        logsumexp(soft_min_scaled, axis=1) - log(projections_a.shape[0])
    )


def evaluate_configuration(
    configuration, elongation, eta_values, inner_temp, outer_temp,
    run_extended=False, lse_temperatures=(),
):
    faces_a, radius_a, faces_b, radius_b, htm_b = configuration
    obj_a, va, ea, na = build_geometry(faces_a, radius_a, IDENTITY, elongation)
    obj_b, vb, eb, nb = build_geometry(faces_b, radius_b, htm_b, elongation)

    # FCL's unsigned distance gives the exact Euclidean clearance for separated
    # shapes. Contact and overlap are excluded from the false-positive sample.
    distance = fcl.distance(obj_a, obj_b, fcl.DistanceRequest(), fcl.DistanceResult())
    if not np.isfinite(distance) or distance > 1e3:
        raise RuntimeError(f"FCL returned an invalid clearance ({distance})")
    clearance = max(0.0, distance)

    # Figure 3 uses both signs of the face normals of each polyhedron.
    na = torch.cat((na, -na), dim=1)
    nb = torch.cat((nb, -nb), dim=1)
    reduced = _holder_directions(ea, na, eb, nb, eta_cross=-1.0)[0, 0].numpy()
    projections_a = reduced @ va.T
    projections_b = reduced @ vb.T

    # Hölder min, max and both shaping operations preserve the hard sign.
    # Compute that sign via support projections, avoiding all vertex differences.
    reduced_gap = float((projections_a.min(axis=1) - projections_b.max(axis=1)).max())

    # The inner soft minimum factorizes over the two sets of vertices.
    soft_min = -inner_temp * (
        logsumexp(-projections_a / inner_temp, axis=1)
        + logsumexp(projections_b / inner_temp, axis=1)
    )
    lse = outer_temp * (logsumexp(soft_min / outer_temp) - log(len(reduced)))

    normalized = pairwise_edge_cross_directions(ea, eb, 0.0)[0, 0].numpy()
    normalized = normalized[np.any(normalized != 0.0, axis=1)]
    sat_axes = np.concatenate((na[0].numpy(), nb[0].numpy(), normalized, -normalized))
    sat_gap = max_projection_gap(sat_axes, va, vb)

    gaps = []
    for eta in eta_values:
        if eta == 0.0:
            gaps.append(max(reduced_gap, sat_gap))
        else:
            cross = pairwise_edge_cross_directions(ea, eb, eta)[0, 0].numpy()
            cross_gap = max_projection_gap(np.concatenate((cross, -cross)), va, vb)
            gaps.append(max(reduced_gap, cross_gap))

    scores = (clearance, reduced_gap, *gaps, lse)
    if run_extended:
        # The exponential minimum has the same two-input offset at a tie.
        scores += tuple(
            smooth_min_scores(
                projections_a, projections_b, inner_temp * log(2.0), outer_temp
            )
        )
    sweep = ()
    if len(lse_temperatures):
        sweep = lse_temperature_scores(projections_a, projections_b, lse_temperatures)
    return (*scores, sat_gap, *sweep)


def worker(seed, elongation, eta_values, inner_temp, outer_temp,
           run_extended=False, lse_temperatures=()):
    configuration = sample_configuration(seed)
    return seed, [
        evaluate_configuration(
            configuration, stretch, eta_values, inner_temp, outer_temp,
            run_extended, lse_temperatures,
        )
        for stretch in (1.0, elongation)
    ]


def false_positive_rates(clearances, scores, tolerances, denominator):
    """Return percentages and counts for configurations with clearance > tol."""
    separated = clearances > 0.0
    predicted_contact = scores <= 0.0
    counts = np.empty((len(tolerances), scores.shape[1]), dtype=np.int64)
    eligible = np.empty(len(tolerances), dtype=np.int64)
    for i, tol in enumerate(tolerances):
        mask = clearances > tol
        eligible[i] = np.count_nonzero(mask)
        counts[i] = np.count_nonzero(predicted_contact & mask[:, None], axis=0)
    if denominator == "above-tolerance":
        totals = eligible
    else:
        totals = np.full_like(eligible, separated.sum())
    rates = np.full(counts.shape, np.nan)
    np.divide(100.0 * counts, totals[:, None], out=rates, where=totals[:, None] > 0)
    return rates, counts, eligible, totals


def plot_fp_rates(tolerances, rates, labels, elongation, output):
    import plotly.graph_objects as go
    from plotly.colors import qualitative
    from plotly.subplots import make_subplots

    titles = ("Platonic polyhedra", f"Elongated polyhedra ({elongation:g}:1)")
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        subplot_titles=titles,
        horizontal_spacing=0.075,
    )
    dashes = ("solid", "dash", "dashdot", "dot")
    symbols = ("circle", "square", "diamond", "triangle-up", "cross", "x")
    for col, values in enumerate(rates, start=1):
        for i, label in enumerate(labels):
            color = qualitative.D3[i % len(qualitative.D3)]
            name = label
            if r"$\eta_\times=" in label:
                name = label.replace(r"$\eta_\times=", "η<sub>×</sub> = ").removesuffix(
                    "$"
                )
            fig.add_trace(
                go.Scatter(
                    x=tolerances,
                    y=values[:, i],
                    name=name,
                    mode="lines+markers",
                    line=dict(width=2.5, color=color, dash=dashes[i % len(dashes)]),
                    marker=dict(size=6, color=color, symbol=symbols[i % len(symbols)]),
                    legendgroup=str(i),
                    showlegend=col == 1,
                ),
                row=1,
                col=col,
            )

    extra_legend_height = 38 * ((len(labels) - 1) // 3)
    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        font=dict(size=20),
        legend=dict(
            orientation="h",
            yref="container",
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            entrywidthmode="fraction",
            entrywidth=0.32,
            bgcolor="rgba(255,255,255,0.7)",
        ),
        margin=dict(l=90, r=16, t=83 + extra_legend_height, b=90, pad=0),
    )
    axis_style = dict(
        automargin=False,
        title_standoff=15,
        showline=True,
        mirror=True,
        linecolor="black",
        linewidth=2,
        zeroline=False,
    )
    fig.update_xaxes(type="log", title_text="ESDF tolerance", **axis_style)
    fig.update_yaxes(**axis_style)
    fig.update_yaxes(title_text="False-positive rate (%)", row=1, col=1)
    fig.update_annotations(font_size=20)
    fig.write_image(output, format="pdf", width=1200, height=480 + extra_legend_height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples", type=int, default=500_000, help="configurations per panel"
    )
    parser.add_argument("--workers", type=int, default=min(27, os.cpu_count() or 1))
    parser.add_argument(
        "--elongation", type=float, default=10.0, help="local x-axis aspect ratio"
    )
    parser.add_argument(
        "--run-extended",
        action="store_true",
        help="run the cross-product sweep and additional smooth-minimum baselines",
    )
    parser.add_argument(
        "--eta-cross",
        type=float,
        nargs="+",
        help="override the cross-product list. Use 0 for normalized axes.",
    )
    parser.add_argument(
        "--lse-inner-temp",
        type=float,
        default=0.01,
        help="inner LSE temperature. The extended blend thickness is this value times ln(2).",
    )
    parser.add_argument("--lse-outer-temp", type=float, default=0.01)
    parser.add_argument(
        "--lse-sweep", type=float, nargs="+", default=LSE_SWEEP_TEMPERATURES,
        help="temperatures used in both reductions for the LSE-only plot",
    )
    parser.add_argument(
        "--timing-samples", type=int, default=1024,
        help="configurations to time per panel (0 skips timing)",
    )
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--timing-eta-cross", type=float, default=0.01)
    parser.add_argument(
        "--rate-denominator",
        choices=("all-separated", "above-tolerance"),
        default="all-separated",
        help="denominator of the false-positive rate",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        help="defaults to figure3_benchmark, or figure3_extended_benchmark in extended mode",
    )
    args = parser.parse_args()
    if args.eta_cross is None:
        args.eta_cross = EXTENDED_ETA_VALUES if args.run_extended else (0.01,)
    if args.output_prefix is None:
        args.output_prefix = Path(
            "figure3_extended_benchmark" if args.run_extended else "figure3_benchmark"
        )

    if args.samples < 1 or args.workers < 1:
        parser.error("--samples and --workers must be positive")
    if not np.isfinite(args.elongation) or args.elongation <= 1:
        parser.error("--elongation must be finite and greater than 1")
    if any(not np.isfinite(eta) or eta < 0 for eta in args.eta_cross):
        parser.error(
            "--eta-cross must be finite and nonnegative. The reduced-axis curve is automatic."
        )
    if any(
        not np.isfinite(temp) or temp <= 0
        for temp in (args.lse_inner_temp, args.lse_outer_temp, *args.lse_sweep)
    ):
        parser.error("LSE temperatures must be finite and positive")
    if args.timing_samples < 0 or args.timing_repeats < 1:
        parser.error("--timing-samples must be nonnegative and --timing-repeats must be positive")
    if not np.isfinite(args.timing_eta_cross) or args.timing_eta_cross <= 0:
        parser.error("--timing-eta-cross must be finite and positive")

    torch.set_num_threads(1)
    lse_temperatures = np.asarray(args.lse_sweep, dtype=float)
    compute = partial(
        worker,
        elongation=args.elongation,
        eta_values=args.eta_cross,
        inner_temp=args.lse_inner_temp,
        outer_temp=args.lse_outer_temp,
        run_extended=args.run_extended,
        lse_temperatures=lse_temperatures,
    )
    n_smoothed = len(SMOOTH_MIN_LABELS) if args.run_extended else 0
    score_columns = 4 + len(args.eta_cross) + n_smoothed
    results = np.empty((2, args.samples, score_columns + len(lse_temperatures)))
    seeds = range(args.samples)
    if args.workers == 1:
        for seed, row in tqdm(map(compute, seeds), total=args.samples):
            results[:, seed] = row
    else:
        with Pool(args.workers) as pool:
            for seed, row in tqdm(
                pool.imap_unordered(compute, seeds, chunksize=64), total=args.samples
            ):
                results[:, seed] = row

    results, lse_sweep_scores = np.split(results, [score_columns], axis=-1)
    tolerances = np.logspace(-4, 1, 50)
    labels = [
        "HD-SDF",
        *(
            (
                "HD-SDF, $\eta_\times=0$"
                if eta == 0
                else rf"HD-SDF, $\eta_\times={eta:g}$"
            )
            for eta in args.eta_cross
        ),
        "LSE",
    ]
    lse_column = len(labels) - 1
    if args.run_extended:
        labels.extend(SMOOTH_MIN_LABELS)
    clearances = results[:, :, 0]
    scores = results[:, :, 1:-1]
    sat_gaps = results[:, :, -1]
    panel_rates = [
        false_positive_rates(clearance, panel_scores, tolerances, args.rate_denominator)
        for clearance, panel_scores in zip(clearances, scores)
    ]
    rates, counts, eligible, totals = map(np.stack, zip(*panel_rates))
    lse_panel_rates = [
        false_positive_rates(clearance, sweep, tolerances, args.rate_denominator)
        for clearance, sweep in zip(clearances, lse_sweep_scores)
    ]
    lse_sweep_rates, lse_sweep_counts, _, _ = map(np.stack, zip(*lse_panel_rates))
    lse_sweep_labels = [f"τ = {temp:g}" for temp in lse_temperatures]

    pdf = args.output_prefix.with_suffix(".pdf")
    data = args.output_prefix.with_suffix(".npz")
    lse_pdf = pdf.with_name(f"{pdf.stem}_lse_temperature.pdf")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    extra_data = {}
    if args.run_extended:
        extra_data["smooth_min_k"] = args.lse_inner_temp * log(2.0)
    if args.timing_samples:
        timing_seeds = np.linspace(
            0, args.samples - 1, min(args.samples, args.timing_samples), dtype=np.int64
        )
        timing_ns, timing_axes, timing_pairs = benchmark_holder(
            timing_seeds, args.elongation, args.timing_eta_cross, args.timing_repeats
        )
        extra_data.update(
            holder_timing_ns=timing_ns,  # panel, configuration, method, repeat
            holder_timing_seeds=timing_seeds,
            holder_timing_methods=("reduced", "regularized"),
            holder_timing_eta_cross=(-1.0, args.timing_eta_cross),
            holder_timing_axis_counts=timing_axes,
            holder_timing_vertex_pairs=timing_pairs,
            holder_timing_gamma=HOLDER_GAMMA,
            holder_timing_eps=HOLDER_EPS,
            holder_timing_platform=platform.platform(),
            holder_timing_torch_version=str(torch.__version__),
            holder_timing_torch_threads=torch.get_num_threads(),
            holder_timing_scope="serial CPU forward from cached local geometry and poses",
        )
        for name, panel_times in zip(("Platonic", "Elongated"), timing_ns):
            pair_times = np.median(panel_times, axis=-1)
            reduced_us, regularized_us = np.median(pair_times, axis=0) / 1000
            ratio = np.median(pair_times[:, 1] / pair_times[:, 0])
            print(f"{name} CPU | reduced {reduced_us:.1f} µs | regularized {regularized_us:.1f} µs "
                  f"| median paired slowdown {ratio:.2f}×", flush=True)

    np.savez_compressed(
        data,
        tolerances=tolerances,
        seed=np.arange(args.samples),
        clearances=clearances,
        classification_scores=scores,
        sat_gaps=sat_gaps,
        rates=rates,
        false_positives=counts,
        eligible=eligible,
        denominators=totals,
        labels=labels,
        rate_denominator=args.rate_denominator,
        eta_cross=args.eta_cross,
        elongation=args.elongation,
        lse_inner_temp=args.lse_inner_temp,
        lse_outer_temp=args.lse_outer_temp,
        lse_sweep_temperatures=lse_temperatures,
        lse_sweep_scores=lse_sweep_scores,
        lse_sweep_rates=lse_sweep_rates,
        lse_sweep_false_positives=lse_sweep_counts,
        lse_sweep_labels=lse_sweep_labels,
        **extra_data,
    )
    print(f"Wrote {data}", flush=True)

    if args.run_extended:
        from io import BytesIO

        from pypdf import PdfWriter

        smooth_columns = [0, *range(lse_column, len(labels))]
        smooth_labels = [labels[0], "Exponential (LSE)", *SMOOTH_MIN_LABELS]
        with PdfWriter() as pages:
            for page_rates, page_labels in (
                (rates[..., :lse_column], labels[:lse_column]),
                (rates[..., smooth_columns], smooth_labels),
            ):
                page = BytesIO()
                plot_fp_rates(tolerances, page_rates, page_labels, args.elongation, page)
                page.seek(0)
                pages.append(page)
            pages.write(pdf)
    else:
        plot_fp_rates(tolerances, rates, labels, args.elongation, pdf)
    plot_fp_rates(tolerances, lse_sweep_rates, lse_sweep_labels, args.elongation, lse_pdf)
    for i, (name, d, sat) in enumerate(
        zip(("Platonic", "Elongated"), clearances, sat_gaps)
    ):
        discrepancies = np.count_nonzero((d > 0) != (sat > 0))
        print(
            f"{name} | ESDF-positive: {np.count_nonzero(d > 0):,} | SAT sign disagreements: {discrepancies:,}"
        )
        if args.run_extended and 0.0 in args.eta_cross:
            normalized = scores[i, :, 1 + args.eta_cross.index(0.0)] > 0
            false_contacts = np.count_nonzero((d > 0) & ~normalized)
            missed_contacts = np.count_nonzero((d <= 0) & normalized)
            print(
                f"{name} | eta_cross=0 | false contacts: {false_contacts:,} | missed contacts: {missed_contacts:,}"
            )
    print(f"Wrote {pdf} and {lse_pdf}")


if __name__ == "__main__":
    main()
