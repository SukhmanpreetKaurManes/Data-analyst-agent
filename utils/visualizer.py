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

COLORS = ["#5c6bc0", "#26a69a", "#ef5350", "#ffa726", "#66bb6a", "#ab47bc"]

def generate_chart(df, chart_type, x_col=None, y_col=None, title=""):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    try:
        ct = chart_type.lower().strip()

        if ct == "histogram" and x_col:
            df[x_col].dropna().plot(kind="hist", ax=ax, bins=25,
                                    color=COLORS[0], edgecolor="white")
            ax.set_xlabel(x_col)
            ax.set_ylabel("Frequency")

        elif ct == "bar" and x_col and y_col:
            data = df.groupby(x_col)[y_col].sum().sort_values(ascending=True).tail(12)
            bars = ax.barh(data.index, data.values,
                           color=COLORS[:len(data)], edgecolor="white")
            ax.bar_label(bars, fmt="%.0f", padding=4, fontsize=9)
            ax.set_xlabel(y_col)

        elif ct == "line" and x_col and y_col:
            data = df[[x_col, y_col]].dropna()
            ax.plot(range(len(data)), data[y_col].values,
                    color=COLORS[0], linewidth=2, marker="o", markersize=4)
            ax.fill_between(range(len(data)), data[y_col].values,
                            alpha=0.1, color=COLORS[0])
            step = max(1, len(data) // 10)
            ax.set_xticks(range(0, len(data), step))
            ax.set_xticklabels(data[x_col].values[::step],
                               rotation=45, ha="right", fontsize=8)
            ax.set_ylabel(y_col)

        elif ct == "scatter" and x_col and y_col:
            ax.scatter(df[x_col], df[y_col], color=COLORS[0],
                       alpha=0.6, edgecolors="white", linewidth=0.5, s=60)
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)

        elif ct == "pie" and x_col:
            data = df[x_col].value_counts().head(8)
            ax.pie(data.values, labels=data.index, autopct="%1.1f%%",
                   colors=COLORS, startangle=140,
                   wedgeprops={"edgecolor": "white", "linewidth": 1.5})
            ax.axis("equal")

        elif ct == "box" and x_col and y_col:
            categories = df[x_col].unique()[:8]
            groups = [df[df[x_col] == c][y_col].dropna().values
                      for c in categories]
            bp = ax.boxplot(groups, labels=categories, patch_artist=True,
                            boxprops=dict(facecolor=COLORS[0], alpha=0.7),
                            medianprops=dict(color="white", linewidth=2))
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            plt.xticks(rotation=30, ha="right")

        elif ct == "correlation":
            numeric_df = df.select_dtypes(include="number")
            sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", ax=ax,
                        cmap="RdYlGn", center=0, linewidths=0.5,
                        linecolor="white", annot_kws={"size": 9})

        elif ct == "area" and x_col and y_col:
            data = df[[x_col, y_col]].dropna()
            ax.fill_between(range(len(data)), data[y_col].values,
                            alpha=0.4, color=COLORS[0])
            ax.plot(range(len(data)), data[y_col].values,
                    color=COLORS[0], linewidth=2)
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)

        else:
            plt.close()
            return None

        ax.set_title(title or f"{ct.title()} — {y_col or x_col}",
                     fontsize=13, pad=12)
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        buf.seek(0)
        plt.close()
        return buf

    except Exception as e:
        plt.close()
        print(f"Chart error: {e}")
        return None