import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import io

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.color": "#e0e0e0",
    "grid.linewidth": 0.8,
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = [
    "#5c6bc0",
    "#26a69a",
    "#ef5350",
    "#ffa726",
    "#66bb6a",
    "#ab47bc"
]


def generate_chart(df, chart_type, x_col=None, y_col=None, title=""):
    fig, ax = plt.subplots(figsize=(9, 4.5))

    try:
        ct = chart_type.lower().strip()

        # ---------------------------------------------------------
        # HISTOGRAM
        # ---------------------------------------------------------
        if ct == "histogram" and x_col:
            df[x_col].dropna().plot(
                kind="hist",
                ax=ax,
                bins=25,
                color=COLORS[0],
                edgecolor="white"
            )

            ax.set_xlabel(x_col)
            ax.set_ylabel("Frequency")

        # ---------------------------------------------------------
        # BAR CHART
        # ---------------------------------------------------------
        elif ct == "bar" and x_col and y_col:
            data = (
                df.groupby(x_col)[y_col]
                .sum()
                .sort_values(ascending=True)
                .tail(12)
            )

            bars = ax.barh(
                data.index.astype(str),
                data.values,
                color=COLORS[:len(data)],
                edgecolor="white"
            )

            ax.bar_label(
                bars,
                fmt="%.0f",
                padding=4,
                fontsize=9
            )

            ax.set_xlabel(y_col)
            ax.set_ylabel(x_col)

        # ---------------------------------------------------------
        # LINE CHART
        # ---------------------------------------------------------
        elif ct == "line" and x_col and y_col:

            # Keep only required columns and remove missing values
            data = df[[x_col, y_col]].dropna()

            if data.empty:
                plt.close()
                return None

            # If multiple rows have the same X value,
            # calculate the average Y value for that X.
            data = (
                data.groupby(x_col)[y_col]
                .mean()
                .reset_index()
            )

            # Sort according to X-axis
            data = data.sort_values(by=x_col)

            x_values = data[x_col]
            y_values = data[y_col]

            # -----------------------------------------------------
            # NUMERIC X COLUMN
            # -----------------------------------------------------
            if pd.api.types.is_numeric_dtype(x_values):

                ax.plot(
                    x_values,
                    y_values,
                    color=COLORS[0],
                    linewidth=2,
                    marker="o",
                    markersize=4
                )

                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)

            # -----------------------------------------------------
            # DATETIME X COLUMN
            # -----------------------------------------------------
            elif pd.api.types.is_datetime64_any_dtype(x_values):

                ax.plot(
                    x_values,
                    y_values,
                    color=COLORS[0],
                    linewidth=2,
                    marker="o",
                    markersize=4
                )

                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)

                plt.xticks(rotation=45, ha="right")

            # -----------------------------------------------------
            # CATEGORICAL X COLUMN
            # -----------------------------------------------------
            else:
                positions = range(len(data))

                ax.plot(
                    positions,
                    y_values,
                    color=COLORS[0],
                    linewidth=2,
                    marker="o",
                    markersize=4
                )

                ax.set_xticks(list(positions))
                ax.set_xticklabels(
                    data[x_col].astype(str),
                    rotation=45,
                    ha="right"
                )

                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)

        # ---------------------------------------------------------
        # SCATTER PLOT
        # ---------------------------------------------------------
        elif ct == "scatter" and x_col and y_col:

            data = df[[x_col, y_col]].dropna()

            ax.scatter(
                data[x_col],
                data[y_col],
                color=COLORS[0],
                alpha=0.6,
                edgecolors="white",
                linewidth=0.5,
                s=60
            )

            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)

        # ---------------------------------------------------------
        # PIE CHART
        # ---------------------------------------------------------
        elif ct == "pie" and x_col:

            data = df[x_col].value_counts().head(8)

            ax.pie(
                data.values,
                labels=data.index,
                autopct="%1.1f%%",
                colors=COLORS,
                startangle=140,
                wedgeprops={
                    "edgecolor": "white",
                    "linewidth": 1.5
                }
            )

            ax.axis("equal")

        # ---------------------------------------------------------
        # BOX PLOT
        # ---------------------------------------------------------
        elif ct == "box" and x_col and y_col:

            categories = df[x_col].dropna().unique()[:8]

            groups = [
                df[df[x_col] == c][y_col].dropna().values
                for c in categories
            ]

            bp = ax.boxplot(
                groups,
                labels=categories,
                patch_artist=True,
                boxprops=dict(
                    facecolor=COLORS[0],
                    alpha=0.7
                ),
                medianprops=dict(
                    color="white",
                    linewidth=2
                )
            )

            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)

            plt.xticks(
                rotation=30,
                ha="right"
            )

        # ---------------------------------------------------------
        # CORRELATION HEATMAP
        # ---------------------------------------------------------
        elif ct == "correlation":

            numeric_df = df.select_dtypes(include="number")

            sns.heatmap(
                numeric_df.corr(),
                annot=True,
                fmt=".2f",
                ax=ax,
                cmap="RdYlGn",
                center=0,
                linewidths=0.5,
                linecolor="white",
                annot_kws={"size": 9}
            )

        # ---------------------------------------------------------
        # AREA CHART
        # ---------------------------------------------------------
        elif ct == "area" and x_col and y_col:

            # Keep only required columns
            data = df[[x_col, y_col]].dropna()

            if data.empty:
                plt.close()
                return None

            # Group repeated X values and calculate
            # the average Y value for each X value.
            data = (
                data.groupby(x_col)[y_col]
                .mean()
                .reset_index()
            )

            # Sort according to X-axis
            data = data.sort_values(by=x_col)

            x_values = data[x_col]
            y_values = data[y_col]

            # -----------------------------------------------------
            # NUMERIC X COLUMN
            # -----------------------------------------------------
            if pd.api.types.is_numeric_dtype(x_values):

                ax.fill_between(
                    x_values,
                    y_values,
                    alpha=0.4,
                    color=COLORS[0]
                )

                ax.plot(
                    x_values,
                    y_values,
                    color=COLORS[0],
                    linewidth=2
                )

                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)

            # -----------------------------------------------------
            # DATETIME X COLUMN
            # -----------------------------------------------------
            elif pd.api.types.is_datetime64_any_dtype(x_values):

                ax.fill_between(
                    x_values,
                    y_values,
                    alpha=0.4,
                    color=COLORS[0]
                )

                ax.plot(
                    x_values,
                    y_values,
                    color=COLORS[0],
                    linewidth=2
                )

                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)

                plt.xticks(rotation=45, ha="right")

            # -----------------------------------------------------
            # CATEGORICAL X COLUMN
            # -----------------------------------------------------
            else:

                positions = range(len(data))

                ax.fill_between(
                    positions,
                    y_values,
                    alpha=0.4,
                    color=COLORS[0]
                )

                ax.plot(
                    positions,
                    y_values,
                    color=COLORS[0],
                    linewidth=2
                )

                ax.set_xticks(list(positions))

                ax.set_xticklabels(
                    data[x_col].astype(str),
                    rotation=45,
                    ha="right"
                )

                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)

        # ---------------------------------------------------------
        # INVALID CHART CONFIGURATION
        # ---------------------------------------------------------
        else:
            plt.close()
            return None

        # ---------------------------------------------------------
        # COMMON CHART FORMATTING
        # ---------------------------------------------------------
        ax.set_title(
            title or f"{ct.title()} — {y_col or x_col}",
            fontsize=13,
            pad=12
        )

        plt.tight_layout()

        # Save chart to memory
        buf = io.BytesIO()

        plt.savefig(
            buf,
            format="png",
            dpi=130,
            bbox_inches="tight"
        )

        buf.seek(0)

        plt.close()

        return buf

    except Exception as e:
        plt.close()

        print(f"Chart error: {e}")

        return None