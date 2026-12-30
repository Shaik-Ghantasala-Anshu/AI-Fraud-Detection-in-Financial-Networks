
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

print("Loading transaction sample...")

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

df = pd.read_csv("dataset/training_sample.csv")

# Select 500 transactions for lightweight visualization
df = df.sample(n=500, random_state=42)

# Ensure fraud column is numeric
df["isFraud"] = pd.to_numeric(df["isFraud"], errors="coerce").fillna(0).astype(int)

print("Building financial transaction network...")

# --------------------------------------------------
# 2. CREATE DIRECTED MULTI-GRAPH
# --------------------------------------------------

# MultiDiGraph preserves repeated transactions between accounts
G = nx.MultiDiGraph()

for _, row in df.iterrows():

    sender = row["nameOrig"]
    receiver = row["nameDest"]

    is_fraud = int(row["isFraud"])
    amount = float(row["amount"])

    G.add_edge(
        sender,
        receiver,
        fraud=is_fraud,
        amount=amount
    )

# --------------------------------------------------
# 3. NETWORK STATISTICS
# --------------------------------------------------

total_transactions = len(df)

fraud_transactions = int(df["isFraud"].sum())

normal_transactions = total_transactions - fraud_transactions

total_accounts = G.number_of_nodes()

total_network_edges = G.number_of_edges()

fraud_percentage = (
    (fraud_transactions / total_transactions) * 100
    if total_transactions > 0
    else 0
)

print("\nNETWORK STATISTICS")
print("------------------------------")
print("Total Transactions:", total_transactions)
print("Fraud Transactions:", fraud_transactions)
print("Normal Transactions:", normal_transactions)
print("Total Accounts:", total_accounts)
print("Total Network Edges:", total_network_edges)
print("Fraud Percentage:", round(fraud_percentage, 2), "%")

# --------------------------------------------------
# 4. SEPARATE FRAUD AND NORMAL EDGES
# --------------------------------------------------

fraud_edges = [
    (row["nameOrig"], row["nameDest"])
    for _, row in df[df["isFraud"] == 1].iterrows()
]

normal_edges = [
    (row["nameOrig"], row["nameDest"])
    for _, row in df[df["isFraud"] == 0].iterrows()
]

# --------------------------------------------------
# 5. DARK THEME COLORS
# --------------------------------------------------

background_color = "#0f172a"

node_color = "#cbd5e1"

fraud_color = "#ef4444"

normal_color = "#38bdf8"

text_color = "#f8fafc"

# --------------------------------------------------
# 6. CREATE FIGURE
# --------------------------------------------------

print("\nCreating network visualization...")

fig, ax = plt.subplots(figsize=(18, 13))

fig.patch.set_facecolor(background_color)

ax.set_facecolor(background_color)

# --------------------------------------------------
# 7. CALCULATE NETWORK LAYOUT
# --------------------------------------------------

print("Calculating network layout...")

pos = nx.spring_layout(
    G,
    seed=42,
    k=0.15,
    iterations=50
)

# --------------------------------------------------
# 8. DRAW NETWORK NODES
# --------------------------------------------------

nx.draw_networkx_nodes(
    G,
    pos,
    node_size=30,
    node_color=node_color,
    alpha=0.95,
    ax=ax
)

# --------------------------------------------------
# 9. DRAW NORMAL TRANSACTION EDGES
# --------------------------------------------------

nx.draw_networkx_edges(
    G,
    pos,
    edgelist=normal_edges,
    edge_color=normal_color,
    width=0.8,
    alpha=0.45,
    arrows=False,
    ax=ax
)

# --------------------------------------------------
# 10. DRAW FRAUDULENT TRANSACTION EDGES
# --------------------------------------------------

nx.draw_networkx_edges(
    G,
    pos,
    edgelist=fraud_edges,
    edge_color=fraud_color,
    width=2.8,
    alpha=1.0,
    arrows=False,
    ax=ax
)

# --------------------------------------------------
# 11. ADD PROFESSIONAL TITLE
# --------------------------------------------------

ax.set_title(
    "AI FRAUD DETECTION - FINANCIAL TRANSACTION NETWORK",
    color="#38bdf8",
    fontsize=19,
    fontweight="bold",
    pad=25
)

# --------------------------------------------------
# 12. ADD NETWORK STATISTICS PANEL
# --------------------------------------------------

statistics_text = (
    f"NETWORK STATISTICS\n"
    f"--------------------------\n"
    f"Total Transactions : {total_transactions:,}\n"
    f"Fraud Transactions : {fraud_transactions:,}\n"
    f"Normal Transactions: {normal_transactions:,}\n"
    f"Total Accounts     : {total_accounts:,}\n"
    f"Total Network Edges: {total_network_edges:,}\n"
    f"Fraud Percentage   : {fraud_percentage:.2f}%"
)

ax.text(
    0.02,
    0.97,
    statistics_text,
    transform=ax.transAxes,
    fontsize=11,
    color=text_color,
    verticalalignment="top",
    horizontalalignment="left",
    fontfamily="monospace",
    bbox=dict(
        boxstyle="round,pad=0.8",
        facecolor="#1e293b",
        edgecolor="#38bdf8",
        alpha=0.95
    )
)

# --------------------------------------------------
# 13. ADD LEGEND
# --------------------------------------------------

legend_elements = [

    Line2D(
        [0],
        [0],
        color=normal_color,
        lw=2,
        label="Normal Transactions"
    ),

    Line2D(
        [0],
        [0],
        color=fraud_color,
        lw=3,
        label="Fraudulent Transactions"
    ),

    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=node_color,
        markersize=7,
        linestyle="None",
        label="Financial Accounts"
    )

]

legend = ax.legend(
    handles=legend_elements,
    loc="lower right",
    fontsize=11,
    facecolor="#1e293b",
    edgecolor="#38bdf8",
    framealpha=0.95
)

for text_item in legend.get_texts():
    text_item.set_color(text_color)

# --------------------------------------------------
# 14. REMOVE AXES
# --------------------------------------------------

ax.axis("off")

plt.tight_layout()

# --------------------------------------------------
# 15. SAVE NETWORK VISUALIZATION
# --------------------------------------------------

plt.savefig(
    "static/financial_network.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=background_color,
    edgecolor=background_color
)

print("\nNETWORK VISUALIZATION COMPLETED")
print("Saved as static/financial_network.png")

# --------------------------------------------------
# 16. DISPLAY GRAPH
# --------------------------------------------------

plt.show()
