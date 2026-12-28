# %% [markdown]
# # Restaurant bills and tipping behavior
# Four questions: How are bills distributed? How do tips differ across days?
# How do bill totals relate to tips, including lunch versus dinner? Which numeric variables move together?
# Additional comparison: how does mean bill size differ by party size?
#
# Tips is a real sample of restaurant bills with tips, party size, day and time.
# Findings are descriptive; this small historical sample cannot establish causal effects.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
tips = pd.read_csv(ROOT / "data/tips.csv")
print("Shape:", tips.shape)
print(tips.head().to_string(index=False))
print("\nMissing values:\n", tips.isna().sum().to_string())
print("Exact matching rows:", tips.duplicated().sum())
# Different dining parties can produce identical observations: retain unless a unique record key establishes duplication.
assert tips[["total_bill", "tip", "size"]].gt(0).all().all()
order = [d for d in ["Thur", "Fri", "Sat", "Sun"] if d in tips["day"].unique()]
tips["tip_pct"] = 100 * tips["tip"] / tips["total_bill"]
sns.set_theme(style="whitegrid", context="notebook", palette="colorblind", font_scale=1)
blue, orange = "#26759B", "#D98233"
palette = {"Lunch": blue, "Dinner": orange}
corr = tips[["total_bill", "tip", "size"]].corr()
pairs = [(a,b,corr.loc[a,b]) for i,a in enumerate(corr.columns) for b in corr.columns[i+1:]]
strongest = max(pairs, key=lambda x: abs(x[2]))
print("\nNumeric correlations (Pearson):\n", corr.round(3).to_string())
corr.to_csv(OUT/"correlations.csv")

# %% [markdown]
# ## Four-chart dashboard
# Histogram shows distribution; box plot shows median and spread by day; scatter plot compares two continuous variables;
# the heatmap reports signed correlations on a fixed -1 to +1 scale. The chart titles are grounded in the calculated data.

# %%
bill_middle = tips.total_bill.quantile([.25,.75])
day_median = tips.groupby("day")["tip"].median().reindex(order)
top_day = day_median.idxmax()
fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.4))
fig.suptitle("Restaurant bills & tips | 244 recorded meals", fontsize=19, fontweight="bold", color="#16364A", y=.985)

sns.histplot(tips["total_bill"], bins=18, color=blue, edgecolor="white", ax=axes[0,0])
axes[0,0].set(title=f"Half of bills: ${bill_middle.iloc[0]:.2f}–${bill_middle.iloc[1]:.2f}", xlabel="Total bill (USD)", ylabel="Meals")
axes[0,0].set_xlim(left=0)

sns.boxplot(data=tips, x="day", y="tip", order=order, color="#74A9BF", width=.55, ax=axes[0,1])
for i, day in enumerate(order):
    axes[0,1].annotate(f"n={sum(tips.day==day)}", (i, .02), xycoords=("data","axes fraction"), ha="center", fontsize=9)
axes[0,1].set(title=f"{top_day} has the highest median tip", xlabel="Day", ylabel="Tip (USD)")
axes[0,1].set_ylim(bottom=0)

sns.scatterplot(data=tips, x="total_bill", y="tip", hue="time", palette=palette, alpha=.72, s=42, ax=axes[1,0])
axes[1,0].set(title=f"Bill and tip rise together (r={corr.loc['total_bill','tip']:.2f})", xlabel="Total bill (USD)", ylabel="Tip (USD)")
axes[1,0].set(xlim=(0,None), ylim=(0,None))
axes[1,0].legend(title="Service", frameon=True)

sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, center=0,
            linewidths=.8, square=True, cbar_kws={"label":"Pearson r", "shrink":.85}, ax=axes[1,1])
axes[1,1].set(title="Bill size and tips are most closely linked")
nice=["Bill","Tip","Party size"]
axes[1,1].set_xticklabels(nice,rotation=18,ha="right")
axes[1,1].set_yticklabels(nice,rotation=0)
fig.tight_layout(rect=[0,.025,1,.95], pad=2.2)
fig.text(.5,.012,"Source: Tips sample, n=244. USD. Descriptive associations only.", ha="center", fontsize=10, color="#486477")
fig.savefig(OUT/"tips_dashboard.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.show()
plt.close(fig)

# %% [markdown]
# ## Additional zero-baseline bar chart
# Average bills by party size; sample counts are shown, because the largest party groups have very few observations.

# %%
size_summary = tips.groupby("size")["total_bill"].agg(mean="mean", count="count").reset_index()
fig, ax = plt.subplots(figsize=(9,5.7))
bars = ax.bar(size_summary["size"].astype(str), size_summary["mean"], color=blue, width=.62)
for bar, (_, row) in zip(bars, size_summary.iterrows()):
    ax.annotate(f"${row['mean']:.2f}\n(n={int(row['count'])})", (bar.get_x()+bar.get_width()/2, bar.get_height()), xytext=(0,6), textcoords="offset points", ha="center", fontsize=9)
ax.set(title="Average bill increases with party size in this sample", xlabel="Number of diners", ylabel="Mean total bill (USD)", ylim=(0,size_summary["mean"].max()*1.26))
fig.tight_layout()
fig.savefig(OUT/"bill_by_party_size.png", dpi=150, bbox_inches="tight",facecolor="white")
plt.show(); plt.close(fig)
size_summary.to_csv(OUT/"bill_by_party_size.csv",index=False)

# %% [markdown]
# ## Written takeaways

# %%
takeaways = [
    f"Histogram: The central 50% of total bills are ${bill_middle.iloc[0]:.2f} to ${bill_middle.iloc[1]:.2f}; median ${tips.total_bill.median():.2f}.",
    f"Box plot: {top_day} has the highest observed median tip (${day_median.max():.2f}); the day samples are unequal.",
    f"Scatter: Total bill and tip have Pearson r={corr.loc['total_bill','tip']:.2f}, a positive association, not proof of causality.",
    f"Heatmap: The strongest off-diagonal numerical correlation is {strongest[0]} vs {strongest[1]} (r={strongest[2]:.2f}).",
    f"Bar chart: Mean bill for a party of two is ${size_summary.set_index('size').loc[2,'mean']:.2f}, versus ${size_summary.set_index('size').loc[4,'mean']:.2f} for four; group counts matter."
]
for takeaway in takeaways: print(takeaway)
(OUT/"takeaways.md").write_text("# Tips visualization — takeaways\n\n"+"\n".join("- "+t for t in takeaways)+"\n\nSmall historical sample; association is not causation.\n",encoding="utf-8")
