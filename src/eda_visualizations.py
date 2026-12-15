"""Module 2: Save four aggregate EDA charts; no customer IDs are plotted."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_ingestion import load_data
from data_preprocessing import clean_data

ROOT = Path(__file__).resolve().parents[1]


def save_charts(df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = df["churn"].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["Stayed", "Churned"], counts, color=["#167e91", "#ea7b51"])
    ax.set(title="Customer churn distribution", ylabel="Customers")
    fig.tight_layout(); fig.savefig(output_dir / "churn_distribution.svg"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for value, label in [(0, "Stayed"), (1, "Churned")]:
        ax.hist(df.loc[df["churn"] == value, "tenure"].dropna(), bins=12, alpha=0.6, label=label)
    ax.set(title="Customer tenure by churn", xlabel="Tenure (months)", ylabel="Customers")
    ax.legend(); fig.tight_layout(); fig.savefig(output_dir / "tenure_by_churn.svg"); plt.close(fig)

    rates = df.groupby("contract")["churn"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(rates.index, rates * 100, color="#167e91")
    ax.set(title="Churn rate by contract", xlabel="Churn rate (%)")
    fig.tight_layout(); fig.savefig(output_dir / "contract_churn_rate.svg"); plt.close(fig)

    corr = df[["seniorcitizen", "tenure", "monthlycharges", "totalcharges", "churn"]].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Numerical feature correlation")
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(output_dir / "churn_correlation_heatmap.svg"); plt.close(fig)
    return sorted(output_dir.glob("*.svg"))


def main():
    parser = argparse.ArgumentParser(description="Generate Telco churn EDA images")
    parser.add_argument("dataset", nargs="?", default=str(ROOT / "data" / "telco_churn.csv"))
    parser.add_argument("--output", default=str(ROOT / "reports" / "images"))
    args = parser.parse_args()
    try:
        files = save_charts(clean_data(load_data(args.dataset)), args.output)
        print(f"Saved {len(files)} EDA graphs")
        for file in files: print(file)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        parser.exit(1, f"EDA failed: {exc}\n")


if __name__ == "__main__":
    main()
