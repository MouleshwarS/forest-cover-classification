import os
import tempfile
import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib import colormaps
import seaborn as sns
sns.set_style('whitegrid')
import torch

import gradio as gr
from gradio.themes.base import Base
from gradio.themes.utils import colors, fonts, sizes

from features import (
    COVER_TYPE_NAMES,
    WILDERNESS_AREAS,
    SOIL_DESCRIPTIONS,
    RAW_COLUMNS,
    add_domain_features,
    TabularResidualMLP,
)


# --- Loading the required files ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
preprocessor = joblib.load("preprocessor.joblib")

model = TabularResidualMLP(
    input_dim=63, num_classes=7, hidden_dim=512, num_blocks=3, dropout=0.1
).to(device)
model.load_state_dict(
    torch.load("residual_mlp_forest_covtype.pth", map_location=device, weights_only=True)
)
model.eval()

SOIL_LABELS = list(SOIL_DESCRIPTIONS.values())
SOIL_LABEL_TO_IDX = {label: idx for idx, label in SOIL_DESCRIPTIONS.items()}
PAGE_SIZE = 50


def build_raw_dataframe(
    elevation,
    aspect,
    slope,
    horiz_hydro,
    vert_hydro,
    horiz_road,
    hill_9am,
    hill_noon,
    hill_3pm,
    horiz_fire,
    wilderness_label,
    soil_label,
) -> pd.DataFrame:
    row = {col: 0 for col in RAW_COLUMNS}
    row["Elevation"] = elevation
    row["Aspect"] = aspect
    row["Slope"] = slope
    row["Horizontal_Distance_To_Hydrology"] = horiz_hydro
    row["Vertical_Distance_To_Hydrology"] = vert_hydro
    row["Horizontal_Distance_To_Roadways"] = horiz_road
    row["Hillshade_9am"] = hill_9am
    row["Hillshade_Noon"] = hill_noon
    row["Hillshade_3pm"] = hill_3pm
    row["Horizontal_Distance_To_Fire_Points"] = horiz_fire

    wild_col = WILDERNESS_AREAS[wilderness_label]
    row[wild_col] = 1

    soil_idx = SOIL_LABEL_TO_IDX[soil_label]
    row[f"Soil_Type{soil_idx}"] = 1

    return pd.DataFrame([row], columns=RAW_COLUMNS)


def predict_single_plot(
    elevation,
    aspect,
    slope,
    horiz_hydro,
    vert_hydro,
    horiz_road,
    hill_9am,
    hill_noon,
    hill_3pm,
    horiz_fire,
    wilderness_label,
    soil_label,
):
    df_raw = build_raw_dataframe(
        elevation,
        aspect,
        slope,
        horiz_hydro,
        vert_hydro,
        horiz_road,
        hill_9am,
        hill_noon,
        hill_3pm,
        horiz_fire,
        wilderness_label,
        soil_label,
    )
    df_feat = add_domain_features(df_raw)
    X_proc = preprocessor.transform(df_feat)

    with torch.no_grad():
        logits = model(torch.tensor(X_proc, dtype=torch.float32, device=device))
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    prob_dict = {COVER_TYPE_NAMES[i]: float(probs[i]) for i in range(7)}

    derived_html = f"""
    <div style="
        border: 1px solid var(--border-color-primary);
        border-radius: 10px;
        padding: 14px;
        background: var(--background-fill-secondary);
        margin-top: 6px;
    ">
        <div style="font-weight: 600; font-size: 16px; margin-bottom: 10px; color: var(--body-text-color);">
            Derived Physical Terrain Metrics
        </div>
        <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px;">
            <div style="padding: 8px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: var(--background-fill-primary);">
                <div style="font-size: 13px; color: var(--body-text-color-subdued);">Euclidean Dist. to Hydrology</div>
                <div style="font-size: 17px; font-weight: 600; margin-top: 2px;">{df_feat['Euclidean_Dist_To_Hydrology'].iloc[0]:.1f} m</div>
            </div>
            <div style="padding: 8px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: var(--background-fill-primary);">
                <div style="font-size: 13px; color: var(--body-text-color-subdued);">Water-Table Adj. Elevation</div>
                <div style="font-size: 17px; font-weight: 600; margin-top: 2px;">{df_feat['Elevation_Hydrology_Diff'].iloc[0]:.1f} m</div>
            </div>
            <div style="padding: 8px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: var(--background-fill-primary);">
                <div style="font-size: 13px; color: var(--body-text-color-subdued);">Mean Solar Hillshade</div>
                <div style="font-size: 17px; font-weight: 600; margin-top: 2px;">{df_feat['Hillshade_Mean'].iloc[0]:.1f} / 255</div>
            </div>
            <div style="padding: 8px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: var(--background-fill-primary);">
                <div style="font-size: 13px; color: var(--body-text-color-subdued);">East–West Sun Shift</div>
                <div style="font-size: 17px; font-weight: 600; margin-top: 2px;">{df_feat['Hillshade_Range'].iloc[0]:+.0f}</div>
            </div>
            <div style="grid-column: span 2; padding: 8px 10px; border: 1px solid var(--border-color-primary); border-radius: 8px; background: var(--background-fill-primary);">
                <div style="font-size: 13px; color: var(--body-text-color-subdued);">Cyclical Aspect Vector (Sin, Cos)</div>
                <div style="font-size: 17px; font-weight: 600; margin-top: 2px;">({df_feat['Aspect_Sin'].iloc[0]:.2f}, {df_feat['Aspect_Cos'].iloc[0]:.2f}) <span style="font-size: 13px; font-weight: 400; color: var(--body-text-color-subdued);">— +Cos = North, +Sin = East</span></div>
            </div>
        </div>
    </div>
    """
    return prob_dict, derived_html


def plot_elevation_sensitivity(
    elevation,
    aspect,
    slope,
    horiz_hydro,
    vert_hydro,
    horiz_road,
    hill_9am,
    hill_noon,
    hill_3pm,
    horiz_fire,
    wilderness_label,
    soil_label,
):
    base_df = build_raw_dataframe(
        elevation,
        aspect,
        slope,
        horiz_hydro,
        vert_hydro,
        horiz_road,
        hill_9am,
        hill_noon,
        hill_3pm,
        horiz_fire,
        wilderness_label,
        soil_label,
    )
    elev_grid = np.linspace(1850, 3850, 120)
    sweep_df = pd.concat([base_df] * len(elev_grid), ignore_index=True)
    sweep_df["Elevation"] = elev_grid

    sweep_feat = add_domain_features(sweep_df)
    X_proc = preprocessor.transform(sweep_feat)

    with torch.no_grad():
        logits = model(torch.tensor(X_proc, dtype=torch.float32, device=device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    fig = Figure(figsize=(12, 5))
    ax = fig.add_subplot(111)
    palette = colormaps["tab10"](np.arange(10))
    for i in range(7):
        ax.plot(
            elev_grid,
            probs[:, i] * 100,
            label=COVER_TYPE_NAMES[i],
            linewidth=2.2,
            color=palette[i],
        )

    ax.axvline(
        elevation,
        color="#111827",
        linestyle="--",
        linewidth=1.5,
        label=f"Current Elevation ({int(elevation)} m)",
    )
    ax.set_title(
        "Ecological Zonation: Predicted Species Probability vs. Elevation",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Elevation (meters)", fontsize=12)
    ax.set_ylabel("Predicted Probability (%)", fontsize=12)
    ax.set_ylim(-2, 104)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
    fig.tight_layout()
    return fig


def get_page_slice(df_preview: pd.DataFrame | None, page_idx: int):
    if df_preview is None or len(df_preview) == 0:
        return (
            pd.DataFrame(),
            0,
            "<div style='text-align:center; padding-top:6px;'><b>Showing 0 predictions</b></div>",
            gr.update(interactive=False),
            gr.update(interactive=False),
        )

    total_rows = len(df_preview)
    total_pages = max(1, (total_rows + PAGE_SIZE - 1) // PAGE_SIZE)
    page_idx = max(0, min(page_idx, total_pages - 1))

    start = page_idx * PAGE_SIZE
    end = min(start + PAGE_SIZE, total_rows)
    page_df = df_preview.iloc[start:end]

    status = (
        f"<div style='text-align:center; padding-top:6px;'>"
        f"Showing <b>{start + 1:,}–{end:,}</b> of <b>{total_rows:,}</b> predictions "
        f"&nbsp;|&nbsp; Page <b>{page_idx + 1}</b> / <b>{total_pages}</b>"
        f"</div>"
    )
    return (
        page_df,
        page_idx,
        status,
        gr.update(interactive=page_idx > 0),
        gr.update(interactive=page_idx < total_pages - 1),
    )


def go_prev_page(df_preview: pd.DataFrame | None, page_idx: int):
    return get_page_slice(df_preview, page_idx - 1)


def go_next_page(df_preview: pd.DataFrame | None, page_idx: int):
    return get_page_slice(df_preview, page_idx + 1)


def predict_batch_csv(csv_file):
    if csv_file is None:
        raise gr.Error("Please upload a CSV file first.")

    df_in = pd.read_csv(csv_file.name)
    missing_cols = [c for c in RAW_COLUMNS if c not in df_in.columns]
    if missing_cols:
        raise gr.Error(
            f"Missing required columns: {missing_cols[:5]} (total {len(missing_cols)} missing)"
        )
    if len(df_in) == 0:
        raise gr.Error("The uploaded CSV file is empty.")
    if df_in[RAW_COLUMNS].isna().any().any():
        raise gr.Error(
            "The uploaded CSV contains missing (NaN) values. Please clean or impute them first."
        )

    df_feat = add_domain_features(df_in[RAW_COLUMNS])
    X_proc = preprocessor.transform(df_feat)

    preds_all, confs_all = [], []
    batch_size = 4096
    with torch.no_grad():
        for start in range(0, len(X_proc), batch_size):
            batch_t = torch.tensor(
                X_proc[start : start + batch_size], dtype=torch.float32, device=device
            )
            probs = torch.softmax(model(batch_t), dim=1)
            confs, preds = probs.max(dim=1)
            preds_all.append(preds.cpu().numpy())
            confs_all.append(confs.cpu().numpy())

    pred_classes = np.concatenate(preds_all)
    top_confs = np.concatenate(confs_all)

    df_out = df_in.copy()
    df_out["Predicted_Cover_Type"] = pred_classes + 1
    df_out["Predicted_Species"] = [COVER_TYPE_NAMES[c] for c in pred_classes]
    df_out["Confidence"] = np.round(top_confs.astype(np.float64), 4)

    # Summary distribution plot
    counts = pd.Series(pred_classes).value_counts().reindex(range(7), fill_value=0)
    counts_values = counts.to_numpy(dtype=np.int64)
    labels = [COVER_TYPE_NAMES[i] for i in range(7)]

    fig = Figure(figsize=(9, 4.5))
    ax = fig.add_subplot(111)
    bars = ax.barh(labels[::-1], counts_values[::-1], color="#2563eb", alpha=0.88)
    ax.set_title(
        f"Predicted Forest Cover Distribution ({len(df_out):,} Survey Plots)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Number of Plots")
    ax.grid(axis="x", alpha=0.3)
    max_count = max(counts_values) if len(counts_values) > 0 else 1
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + max_count * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{int(w):,}",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()

    out_path = os.path.join(tempfile.gettempdir(), "forest_cover_predictions.csv")
    df_out.to_csv(out_path, index=False)

    preview_cols = [
        "Elevation",
        "Aspect",
        "Slope",
        "Predicted_Cover_Type",
        "Predicted_Species",
        "Confidence",
    ]
    df_preview = df_out[preview_cols].reset_index(drop=True)
    page_df, page_idx, status, prev_upd, next_upd = get_page_slice(df_preview, 0)

    return fig, out_path, df_preview, page_idx, page_df, status, prev_upd, next_upd


# --- Ecological Presets (One Representative Terrain Profile per Cover Type) ---
EXAMPLES = [
    # 1: Spruce / Fir (High subalpine elevation)
    [3210, 45, 14, 240, 35, 1800, 218, 224, 140, 1650, "1 — Rawah Wilderness Area", SOIL_DESCRIPTIONS[29]],
    # 2: Lodgepole Pine (Montane mid-high elevation)
    [2890, 135, 11, 180, 22, 2400, 232, 238, 132, 2100, "3 — Comanche Peak Wilderness Area", SOIL_DESCRIPTIONS[23]],
    # 3: Ponderosa Pine (Lower dry foothills)
    [2240, 210, 18, 120, 45, 950, 210, 248, 168, 1100, "4 — Cache la Poudre Wilderness Area", SOIL_DESCRIPTIONS[10]],
    # 4: Cottonwood / Willow (Riparian low-elevation drainage)
    [2015, 160, 8, 60, 5, 620, 226, 244, 150, 780, "4 — Cache la Poudre Wilderness Area", SOIL_DESCRIPTIONS[1]],
    # 5: Aspen (Moist sheltered montane slope)
    [2740, 95, 16, 150, 28, 1450, 236, 226, 118, 1320, "3 — Comanche Peak Wilderness Area", SOIL_DESCRIPTIONS[30]],
    # 6: Douglas-fir (Rocky lower-montane slope)
    [2380, 295, 21, 140, 52, 880, 172, 228, 192, 940, "4 — Cache la Poudre Wilderness Area", SOIL_DESCRIPTIONS[10]],
    # 7: Krummholz (Alpine timberline)
    [3490, 70, 17, 310, 65, 2900, 224, 218, 125, 2450, "2 — Neota Wilderness Area", SOIL_DESCRIPTIONS[39]],
]


# --- Gradio Interface ---
with gr.Blocks(title="Forest Cover Type Simulator") as demo:
    gr.Markdown(
        """
        # Roosevelt National Forest — Ecological Cover Type Simulator
        Powered by a **Tabular Residual MLP** trained on cartographic, hydrological, solar irradiance, and USFS soil survey data (7 forest cover classes).
        """
    )

    with gr.Tabs():
        # TAB 1: Interactive Single-Plot Simulator
        with gr.Tab("1. Single-Plot Terrain Simulator"):
            with gr.Row():
                with gr.Column(scale=3):
                    gr.Markdown("### Topographic & Distance Parameters")
                    with gr.Row():
                        elevation = gr.Slider(1859, 3858, value=2890, step=1, label="Elevation (m)")
                        aspect = gr.Slider(0, 360, value=135, step=1, label="Aspect (°)")
                        slope = gr.Slider(0, 66, value=11, step=1, label="Slope (°)")

                    with gr.Row():
                        horiz_hydro = gr.Slider(0, 1400, value=180, step=5, label="Horiz. Hydrology (m)")
                        vert_hydro = gr.Slider(-175, 605, value=22, step=1, label="Vert. Hydrology (m)")

                    with gr.Row():
                        horiz_road = gr.Slider(0, 7120, value=2400, step=10, label="Dist. Roadways (m)")
                        horiz_fire = gr.Slider(0, 7175, value=2100, step=10, label="Dist. Fire Points (m)")

                    gr.Markdown("### Solar Irradiance & Geological Classification")
                    with gr.Row():
                        hill_9am = gr.Slider(0, 255, value=232, step=1, label="Hillshade 9 AM")
                        hill_noon = gr.Slider(0, 255, value=238, step=1, label="Hillshade Noon")
                        hill_3pm = gr.Slider(0, 255, value=132, step=1, label="Hillshade 3 PM")

                    with gr.Row():
                        wilderness_dd = gr.Dropdown(
                            choices=list(WILDERNESS_AREAS.keys()),
                            value="3 — Comanche Peak Wilderness Area",
                            label="Wilderness Area",
                        )
                        soil_dd = gr.Dropdown(
                            choices=SOIL_LABELS,
                            value=SOIL_DESCRIPTIONS[23],
                            label="USFS Soil Type (40 Classes)",
                        )

                    predict_btn = gr.Button("Predict Forest Cover Type", variant="primary")

                with gr.Column(scale=2):
                    gr.Markdown("### Predicted Species Probabilities")
                    label_out = gr.Label(num_top_classes=7, label="Cover Type Confidence")
                    derived_out = gr.HTML()

            inputs_list = [
                elevation,
                aspect,
                slope,
                horiz_hydro,
                vert_hydro,
                horiz_road,
                hill_9am,
                hill_noon,
                hill_3pm,
                horiz_fire,
                wilderness_dd,
                soil_dd,
            ]

            gr.Examples(
                examples=EXAMPLES,
                inputs=inputs_list,
                label="One-Click Ecological Zone Presets (Click any row to load terrain profile)",
            )

            predict_btn.click(
                fn=predict_single_plot,
                inputs=inputs_list,
                outputs=[label_out, derived_out],
            )
            gr.on(
                triggers=[comp.change for comp in inputs_list],
                fn=predict_single_plot,
                inputs=inputs_list,
                outputs=[label_out, derived_out],
            )

        # TAB 2: Ecological Zonation Sensitivity Sweep
        with gr.Tab("2. Elevation Zonation Curve"):
            gr.Markdown(
                "Sweeps **Elevation** from `1,850 m` to `3,850 m` while holding all other terrain and soil settings from **Tab 1** fixed, revealing how the model transitions across alpine ecological zones."
            )
            sweep_btn = gr.Button("Generate Elevation Sensitivity Curve", variant="primary")
            zonation_plot = gr.Plot(label="Ecological Zonation Profile")

            sweep_btn.click(
                fn=plot_elevation_sensitivity,
                inputs=inputs_list,
                outputs=zonation_plot,
            )

        # TAB 3: Batch GIS Survey Predictor
        with gr.Tab("3. Batch GIS Survey Predictor"):
            gr.Markdown(
                "Upload a standard 54-column `covtype` CSV file (without `Cover_Type`) to run vectorized batch inference and download the annotated predictions."
            )
            with gr.Row():
                csv_input = gr.File(label="Upload Survey CSV (.csv)", file_types=[".csv"])
                csv_output = gr.File(label="Download Annotated Predictions CSV")

            batch_btn = gr.Button("Run Batch Inference", variant="primary")
            batch_plot = gr.Plot(label="Survey Species Composition")

            batch_df_state = gr.State(value=None)
            batch_page_state = gr.State(value=0)

            with gr.Row():
                prev_page_btn = gr.Button(
                    f"← Previous {PAGE_SIZE}", size="sm", scale=1, interactive=False
                )
                page_status = gr.Markdown(
                    "<div style='text-align:center; padding-top:6px;'>Run batch inference to view predictions.</div>"
                )
                next_page_btn = gr.Button(
                    f"Next {PAGE_SIZE} →", size="sm", scale=1, interactive=False
                )

            batch_preview = gr.Dataframe(label="Predictions Preview")

            batch_btn.click(
                fn=predict_batch_csv,
                inputs=csv_input,
                outputs=[
                    batch_plot,
                    csv_output,
                    batch_df_state,
                    batch_page_state,
                    batch_preview,
                    page_status,
                    prev_page_btn,
                    next_page_btn,
                ],
            )
            prev_page_btn.click(
                fn=go_prev_page,
                inputs=[batch_df_state, batch_page_state],
                outputs=[batch_preview, batch_page_state, page_status, prev_page_btn, next_page_btn],
            )
            next_page_btn.click(
                fn=go_next_page,
                inputs=[batch_df_state, batch_page_state],
                outputs=[batch_preview, batch_page_state, page_status, prev_page_btn, next_page_btn],
            )

    # Populate Tab 1 outputs on initial page load
    demo.load(
        fn=predict_single_plot,
        inputs=inputs_list,
        outputs=[label_out, derived_out],
    )

forest_theme = Base(
    primary_hue=colors.emerald,
    secondary_hue=colors.teal,
    neutral_hue=colors.stone,
    text_size=sizes.text_lg,
    font=[fonts.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

if __name__ == "__main__":
    demo.launch(
        theme=forest_theme,
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        pwa=True,
    )
