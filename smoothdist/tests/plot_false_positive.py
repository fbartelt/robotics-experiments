"""Render a false-positive PDF from a saved Figure 3 NPZ archive.

Requires NumPy, Plotly, and Kaleido with Chrome or Chromium.
Extended archives also require pypdf to combine the two pages.
"""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np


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
            if "Hölder" in name:
                name = name.replace("Hölder", "HD-SDF")
            if "Conservative" in name:
                name = name.replace("Conservative", "")
            if "reduced axes" in name:
                name = name.replace(", reduced axes", "")
            if "normalized cross" in name:
                name = name.replace("normalized cross", "η<sub>×</sub> = 0")
            if r"$\eta_\times=" in name:
                name = name.replace(r"$\eta_\times=", "η<sub>×</sub> = ").removesuffix(
                    "$"
                )
            fig.add_trace(
                go.Scatter(
                    x=tolerances,
                    y=values[:, i],
                    name=name,
                    mode="lines+markers",
                    line=dict(width=2.5, color=color, dash=dashes[i % len(dashes)]),
                    marker=dict(size=7, color=color, symbol=symbols[i % len(symbols)]),
                    legendgroup=str(i),
                    showlegend=col == 1,
                ),
                row=1,
                col=col,
            )
            print(
                f"{name}, max: {values[:, i].max()}, mean: {values[:, i].mean()}"
            )
            tol_10cm = np.nonzero(tolerances > 10e-2)[0][0]
            print(f"{name}, false-positive at tol=10cm: {values[tol_10cm, i]}")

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
    fig.update_xaxes(
        type="log", tickformat=".2~e", title_text="ESDF tolerance τ (m)", **axis_style
    )
    fig.update_yaxes(**axis_style)
    fig.update_yaxes(title_text="False-positive rate (%)", row=1, col=1)
    fig.update_annotations(font_size=20)
    fig.write_image(output, format="pdf", width=1200, height=480 + extra_legend_height)


def main():
    parser = argparse.ArgumentParser(
        description="Plot the saved false-positive rates from a Figure 3 NPZ."
    )
    parser.add_argument(
        "data", type=Path, help="standard or extended Figure 3 NPZ file"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="PDF path (default: <input stem>_replot.pdf)"
    )
    args = parser.parse_args()

    output = args.output or args.data.with_name(f"{args.data.stem}_replot.pdf")
    if output.suffix.lower() != ".pdf":
        parser.error("--output must have a .pdf extension")

    with np.load(args.data, allow_pickle=False) as archive:
        tolerances = archive["tolerances"]
        rates = archive["rates"]
        labels = archive["labels"].tolist()
        elongation = archive["elongation"].item()
        extended = "smooth_min_k" in archive.files
        if extended:
            # Columns are ordered as reduced Hölder, eta sweep, LSE, other smooth minima.
            lse_column = 1 + archive["eta_cross"].size

    output.parent.mkdir(parents=True, exist_ok=True)
    if extended:
        from pypdf import PdfWriter

        smooth_columns = [0, *range(lse_column, len(labels))]
        smooth_labels = [labels[0], "Exponential (LSE)", *labels[lse_column + 1 :]]
        with PdfWriter() as writer:
            partial = 0
            for page_rates, page_labels in (
                (rates[..., :lse_column], labels[:lse_column]),
                (rates[..., smooth_columns], smooth_labels),
            ):
                part_name = "minima" if partial else "axes"
                out_partial = Path(
                    output.__fspath__().rstrip(".pdf") + part_name + ".pdf"
                )
                plot_fp_rates(
                    tolerances, page_rates, page_labels, elongation, out_partial
                )
                page = BytesIO()
                plot_fp_rates(tolerances, page_rates, page_labels, elongation, page)
                page.seek(0)
                writer.append(page)
                partial += 1

            writer.write(output)
    else:
        plot_fp_rates(tolerances, rates, labels, elongation, output)

    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
