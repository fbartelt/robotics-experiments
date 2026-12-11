# %%
import pickle
import numpy as np
import plotly.graph_objects as go
from collections import defaultdict

# ----------------------------------------------------------------------
# 1.  Load the data
# ----------------------------------------------------------------------
# Option A – if you saved all four dicts together in one file:
# with open("timing_dicts.pkl", "rb") as f:
#     time_HD, time_CHD, time_SDF, time_GDF = pickle.load(f)

# Option B – if you saved them separately (adjust filenames):
# with open("time_HD.pkl", "rb") as f:   time_HD  = pickle.load(f)
# with open("time_CHD.pkl", "rb") as f:  time_CHD = pickle.load(f)
# with open("time_SDF.pkl", "rb") as f:  time_SDF = pickle.load(f)
# with open("time_GDF.pkl", "rb") as f:  time_GDF = pickle.load(f)

# --- Replace this block with your actual loading ---
# (Example using a single file)
with open("data2plot.pkl", "rb") as f:
    (
        x_vals,
        hd_sdf_gm,
        hd_sdf_lo,
        hd_sdf_hi,
        chd_sdf_gm,
        chd_sdf_lo,
        chd_sdf_hi,
        hd_gdf_gm,
        hd_gdf_lo,
        hd_gdf_hi,
        time_HD,
        time_CHD,
        time_SDF,
        time_GDF,
    ) = pickle.load(f)
# ----------------------------------------------------------------------
# 2.  Collect all times per complexity for each method
# ----------------------------------------------------------------------
# The dictionaries share the same keys
all_keys = set(time_HD.keys())
methods = ["HDSDF", "GDF", "SDF"]
time_by_complexity = defaultdict(lambda: {m: [] for m in methods})

for key in all_keys:
    complexity = key[2]  # the third element of the key tuple
    time_by_complexity[complexity]["HDSDF"].extend(time_HD[key])
    # time_by_complexity[complexity]["CHDSDF"].extend(time_CHD[key])
    time_by_complexity[complexity]["SDF"].extend(time_SDF[key])
    time_by_complexity[complexity]["GDF"].extend(time_GDF[key])

complexities = sorted(time_by_complexity.keys())


# ----------------------------------------------------------------------
# 3.  Mean and bootstrap confidence intervals
# ----------------------------------------------------------------------
def mean_and_bootstrap_ci(data, n_bootstrap=10000, alpha=0.05):
    data = np.array(data)
    mean_val = np.mean(data)
    rng = np.random.default_rng(42)
    boot_means = [
        np.mean(rng.choice(data, size=len(data), replace=True))
        for _ in range(n_bootstrap)
    ]
    ci_lo = np.percentile(boot_means, 100 * alpha / 2)
    ci_hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return mean_val, ci_lo, ci_hi


plot_data = {m: {"x": [], "y": [], "y_lo": [], "y_hi": []} for m in methods}
for c in complexities:
    for m in methods:
        mean_t, lo_t, hi_t = mean_and_bootstrap_ci(time_by_complexity[c][m])
        plot_data[m]["x"].append(c)
        plot_data[m]["y"].append(mean_t)
        plot_data[m]["y_lo"].append(lo_t)
        plot_data[m]["y_hi"].append(hi_t)


font_size = 20
line_width = 2.5
band_opacity = 0.4


def add_trace_with_band_single(fig, x, y, y_lo, y_hi, name, color, show_legend=True):
    # Main line
    fig.add_trace(
        go.Scatter(
            name=name,
            x=x,
            y=y,
            mode="lines+markers",
            line=dict(color=color, width=line_width),
            showlegend=show_legend,
        )
    )
    # Upper bound (invisible)
    # fig.add_trace(
    #     go.Scatter(
    #         x=x,
    #         y=y_hi,
    #         mode="lines",
    #         marker=dict(color="rgba(68,68,68,0)"),
    #         line=dict(width=0),
    #         showlegend=False,
    #     )
    # )
    # # Lower bound with fill
    # fig.add_trace(
    #     go.Scatter(
    #         x=x,
    #         y=y_lo,
    #         mode="lines",
    #         marker=dict(color="rgba(68,68,68,0)"),
    #         line=dict(width=0),
    #         fillcolor=color.replace("rgb", "rgba").replace(")", f",{band_opacity})"),
    #         fill="tonexty",
    #         showlegend=False,
    #     )
    # )


# Create figure
fig = go.Figure()

colors = {
    "HDSDF": "rgb(31,119,180)",  # blue
    "CHDSDF": "rgb(255,127,14)",  # orange
    "SDF": "rgb(44,160,44)",  # green
    "GDF": "rgb(148,103,189)",  # purple
    "GPU": "rgb(214,39,40)",  # red
}

for m in methods:
    if m in plot_data:  # only if data exists
        m_ = "HD-SDF" if m == "HDSDF" else m
        name = "ESDF" if m_ == "SDF" else m_
        add_trace_with_band_single(
            fig,
            plot_data[m]["x"],
            plot_data[m]["y"],
            plot_data[m]["y_lo"],
            plot_data[m]["y_hi"],
            name=name,
            color=colors[m],
            show_legend=True,
        )
# ----------------------------------------------------
# Optional GPU time (set to None if not available)
time_GPU = {
    ("tetra", "tetra"): 0.271152 * 1e-6,  # second
    ("tetra", "cube"): 0.589877 * 1e-6,
    ("tetra", "octa"): 0.455624 * 1e-6,
    ("tetra", "dodeca"): 1.937523 * 1e-6,
    ("tetra", "icosa"): 1.414723 * 1e-6,
    ("cube", "cube"): 1.125260 * 1e-6,
    ("cube", "octa"): 0.961197 * 1e-6,
    ("cube", "dodeca"): 4.269146 * 1e-6,
    ("cube", "icosa"): 2.837297 * 1e-6,
    ("octa", "octa"): 0.836318 * 1e-6,
    ("octa", "dodeca"): 3.336631 * 1e-6,
    ("octa", "icosa"): 2.245569 * 1e-6,
    ("dodeca", "dodeca"): 14.834621 * 1e-6,
    ("dodeca", "icosa"): 9.448666 * 1e-6,
    ("icosa", "icosa"): 6.034575 * 1e-6,
}
vertices = {"tetra": 4, "cube": 8, "octa": 6, "dodeca": 20, "icosa": 12}


def complexity(solidA, solidB):
    va, vb = vertices[solidA], vertices[solidB]
    return va * va * vb + va * vb * vb  # |VA|²|VB| + |VA||VB|²


# Put the geometry codes on the GPU markers once for all four curves.
# A complexity can identify more than one pair, so keep the pair names here.
solid_codes = {"tetra": "T", "cube": "C", "octa": "O", "dodeca": "D", "icosa": "I"}
solid_names = {
    "tetra": "Tetrahedron",
    "cube": "Cube",
    "octa": "Octahedron",
    "dodeca": "Dodecahedron",
    "icosa": "Icosahedron",
}
label_positions = {
    # ("tetra", "tetra"): "bottom right",
    # ("tetra", "cube"): "bottom left",
    ("octa", "octa"): "top center",
    ("tetra", "icosa"): "top center",
    ("tetra", "octa"): "top center",
    ("octa", "icosa"): "top center",
    ("cube", "icosa"): "top center",
    # ("tetra", "dodeca"): "top left",
    # ("octa", "dodeca"): "top left",
    ("icosa", "icosa"): "top center",
    ("dodeca", "dodeca"): "top center",
}

# Break ties in x by GPU time so the line enters at the lower marker.
ordered_gpu_timings = sorted(
    time_GPU.items(), key=lambda item: (complexity(*item[0]), item[1])
)
gpu_pairs, gpu_y = zip(*ordered_gpu_timings)
gpu_x = [complexity(*pair) for pair in gpu_pairs]


def ggg():
    fig.add_trace(
        go.Scatter(
            x=gpu_x,
            y=gpu_y,
            name="HD-SDF (GPU)",
            legendgroup="gpu",
            mode="lines+markers",
            line=dict(color=colors["GPU"], width=line_width),
            customdata=[f"{solid_names[a]} × {solid_names[b]}" for a, b in gpu_pairs],
            hovertemplate="%{customdata}: %{y:.3e} s",
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=gpu_x,
            y=gpu_y,
            legendgroup="gpu",
            mode="markers+text",
            # Invisible markers keep the text clear of the visible markers and line.
            marker=dict(size=2, opacity=0),
            text=[f"{solid_codes[a]}×{solid_codes[b]}" for a, b in gpu_pairs],
            textposition=[
                label_positions.get(pair, "bottom center") for pair in gpu_pairs
            ],
            textfont=dict(size=18, color="black"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    # ----------------------------------------------------
    # Log axes
    fig.update_xaxes(
        type="log",
        title_text=r"$\Large|\mathcal{V}(\mathcal{A})|^2|\mathcal{V}(\mathcal{B})| + |\mathcal{V}(\mathcal{A})||\mathcal{V}(\mathcal{B})|^2$",
        showline=True,
        linewidth=1,
        linecolor="black",
        mirror=True,
    )
    fig.update_yaxes(
        type="log",
        title_text="Time (seconds)",
        showline=True,
        linewidth=1,
        linecolor="black",
        mirror=True,
    )

    # Add a border rectangle around the entire plot area
    fig.add_shape(
        type="rect",
        xref="paper",
        yref="paper",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(color="black", width=2),
    )

    # Layout
    fig.update_layout(
        # title="Computation time vs. complexity",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.7)",
        ),
        font=dict(size=font_size),
        margin=dict(l=90, r=10, t=10, b=90, pad=0),
    )
    fig.update_xaxes(
        automargin=False,
        title_standoff=15,
    )  # kills the extra space reserved for axis title ticks
    fig.update_yaxes(
        automargin=False,
        title_standoff=15,
    )
    # fig.show()
    fig.write_image("absolute_time.pdf", width=1200, height=480)


ggg()
print("Saved Figure")
