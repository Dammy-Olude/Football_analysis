import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


# ---------------------- Loading ----------------------
def load_football():
    """
    Load Datasets/football.gml without assuming label key, directedness, or weights.
    - Tries label='label' first (common in GMLs), then default.
    - Keeps graph as-is (directed/undirected).
    - Removes self-loops.
    """
    gml_path = Path(__file__).parent / "Datasets" / "football.gml"
    if not gml_path.exists():
        raise FileNotFoundError(f"Couldn't find football.gml at: {gml_path}")

    try:
        G = nx.read_gml(gml_path, label="label")
    except Exception:
        G = nx.read_gml(gml_path)

    # Ensure simple (no self-loops)
    G.remove_edges_from(nx.selfloop_edges(G))

    # Detect weight presence
    has_weight = any("weight" in d for _, _, d in G.edges(data=True))
    weight_key = "weight" if has_weight else None

    return G, weight_key


# ---------------------- Stats helpers ----------------------
def degree_distribution(G: nx.Graph):
    """Unweighted degree distribution: returns degree array + {degree: count}."""
    degs = np.array([d for _, d in G.degree()])
    vals, counts = np.unique(degs, return_counts=True)
    return degs, dict(zip(vals.tolist(), counts.tolist()))


def strength_distribution(G: nx.Graph, weight_key="weight"):
    """Weighted degree ('strength') if weights exist."""
    strengths = np.array([s for _, s in G.degree(weight=weight_key)])
    vals, counts = np.unique(strengths, return_counts=True)
    return strengths, dict(zip(vals.tolist(), counts.tolist()))


def print_report(G: nx.Graph, weight_key=None):
    directed = G.is_directed()
    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = nx.density(G)

    # Average clustering: use undirected view if directed
    Gu = G.to_undirected() if directed else G
    print("Directed:", G.is_directed())
    avg_clust = nx.average_clustering(Gu)

    # Components & SCC/WCC sizes
    if directed:
        # WCC on undirected projection
        wcc_nodes = max(nx.connected_components(Gu), key=len)
        G_WCC = Gu.subgraph(wcc_nodes).copy()
        wcc_size = G_WCC.number_of_nodes()

        # SCC on directed
        scc_nodes = max(nx.strongly_connected_components(G), key=len)
        G_SCC = G.subgraph(scc_nodes).copy()
        scc_size = G_SCC.number_of_nodes()

        # Average path length & diameter on SCC
        # (APL is well-defined because SCC is strongly connected;
        #  diameter: convert that SCC to undirected to use nx.diameter)
        apl_scc = nx.average_shortest_path_length(G_SCC, weight=weight_key)
        diam_scc = nx.diameter(G_SCC.to_undirected())
    else:
        # Undirected: SCC == WCC == largest connected component
        cc_nodes = max(nx.connected_components(G), key=len)
        G_SCC = G.subgraph(cc_nodes).copy()
        scc_size = wcc_size = G_SCC.number_of_nodes()
        apl_scc = nx.average_shortest_path_length(G_SCC, weight=weight_key)
        diam_scc = nx.diameter(G_SCC)

    # Degree (unweighted) + (optional) strength (weighted)
    degs, deg_hist = degree_distribution(G)
    strengths = None
    strength_hist = None
    if weight_key is not None:
        strengths, strength_hist = strength_distribution(G, weight_key)

    # Centralities (use weight if present)
    deg_cent = dict(G.degree(weight=None))  # report unweighted degree
    btw_cent = nx.betweenness_centrality(G, normalized=True, weight=weight_key)

    top2_degree = sorted(deg_cent.items(), key=lambda x: x[1], reverse=True)[:2]
    top2_betw = sorted(btw_cent.items(), key=lambda x: x[1], reverse=True)[:2]

    # -------- Print all requested fields --------
    print(f"Node: {n}")
    print(f"Edges: {m}")
    print(f"Edge Density: {density:.3f}")

    print("Degree distribution:")
    for k in sorted(deg_hist):
        print(f"  degree {k}: {deg_hist[k]} node(s)")

    if strengths is not None:
        print("Strength distribution (weighted degree):")
        for k in sorted(strength_hist):
            print(f"  strength {k}: {strength_hist[k]} node(s)")

    print(f"Average clustering coefficient: {avg_clust:.3f}")
    print(f"Number of nodes in strongly connected component (SCC): {scc_size}")
    print(f"Number of nodes in weakly connected component (WCC): {wcc_size}")
    print(f"Average path length in SCC: {apl_scc:.3f}")
    print(f"Diameter of SCC: {diam_scc}")

    print("\nNotion of centrality by degree (top 2):")
    for u, v in top2_degree:
        print(f"  node {u}: degree = {v}")

    print("\nNotion of centrality by betweenness (top 2):")
    for u, v in top2_betw:
        print(f"  node {u}: betweenness = {v:.6f}")

    return {
        "degs": degs,
        "strengths": strengths,
        "deg_cent": deg_cent,
        "btw_cent": btw_cent,
        "directed": directed,
        "weight_key": weight_key,
    }


# ---------------------- Plots ----------------------
def plot_network(G: nx.Graph, betweenness: dict, directed: bool, out_png="football_network.png"):
    """Plot: node size by unweighted degree, color by betweenness."""
    layout_graph = G.to_undirected() if directed else G
    pos = nx.spring_layout(layout_graph, seed=42)

    degs = np.array([d for _, d in G.degree()])
    sizes = 150 + 25 * degs
    colors = [betweenness[n] for n in G.nodes()]

    plt.figure(figsize=(9, 7))
    nodes = nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=colors, cmap="viridis")
    if directed:
        nx.draw_networkx_edges(G, pos, alpha=0.35, arrows=True, arrowstyle="-|>", arrowsize=8)
    else:
        nx.draw_networkx_edges(G, pos, alpha=0.35)
    nx.draw_networkx_labels(G, pos, font_size=7)
    cbar = plt.colorbar(nodes, shrink=0.8)
    cbar.set_label("Betweenness centrality")
    title_bits = []
    title_bits.append("directed" if directed else "undirected")
    plt.title(f"Football network ({', '.join(title_bits)}) — size=degree, color=betweenness")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.show()


def plot_degree_distribution(degrees: np.ndarray, out_prefix="football_degree"):
    """Degree histogram + log–log CCDF."""
    if degrees is None or len(degrees) == 0:
        return
    # Linear
    plt.figure(figsize=(6, 4))
    bins = range(int(degrees.min()), int(degrees.max()) + 2)
    plt.hist(degrees, bins=bins, edgecolor="k")
    plt.xlabel("Degree"); plt.ylabel("Frequency"); plt.title("Degree Distribution (linear)")
    plt.tight_layout(); plt.savefig(f"{out_prefix}_linear.png", dpi=300); plt.show()
    # CCDF
    vals, counts = np.unique(degrees, return_counts=True)
    ccdf = 1 - np.cumsum(counts) / counts.sum()
    plt.figure(figsize=(6, 4))
    plt.loglog(vals, ccdf, marker="o", linestyle="none")
    plt.xlabel("Degree (log)"); plt.ylabel("CCDF (log)"); plt.title("Degree Distribution (log–log CCDF)")
    plt.tight_layout(); plt.savefig(f"{out_prefix}_loglog.png", dpi=300); plt.show()


def plot_strength_distribution(strengths: np.ndarray, out_prefix="football_strength"):
    """Strength (weighted degree) histogram if weights exist."""
    if strengths is None:
        return
    plt.figure(figsize=(6, 4))
    plt.hist(strengths, bins=20, edgecolor="k")
    plt.xlabel("Strength (sum of weights)"); plt.ylabel("Frequency"); plt.title("Strength Distribution")
    plt.tight_layout(); plt.savefig(f"{out_prefix}.png", dpi=300); plt.show()


# -------- Communities (optional for report) --------
def plot_louvain_communities(G: nx.Graph, directed: bool, out_png="football_communities.png"):
    """
    Louvain works on undirected graphs, so we use an undirected view if needed.
    """
    try:
        from community import community_louvain
    except Exception:
        print("Install community-louvain to plot communities:  pip install python-louvain")
        return

    Gu = G.to_undirected() if directed else G
    part = community_louvain.best_partition(Gu, random_state=42)
    pos = nx.spring_layout(Gu, seed=42)
    colors = [part[n] for n in Gu.nodes()]

    plt.figure(figsize=(9, 7))
    nx.draw_networkx(Gu, pos,
                     node_color=colors, cmap="tab10",
                     with_labels=True, font_size=7,
                     node_size=420, edge_color="#cfcfcf")
    Q = community_louvain.modularity(part, Gu)
    plt.title(f"Football — Louvain communities (Q={Q:.3f})")
    plt.axis("off"); plt.tight_layout(); plt.savefig(out_png, dpi=300); plt.show()


# ---------------------- Main ----------------------
def main():
    G, weight_key = load_football()
    results = print_report(G, weight_key=weight_key)

    # Plots
    plot_network(G, results["btw_cent"], results["directed"], out_png="football_network.png")
    plot_degree_distribution(results["degs"], out_prefix="football_degree")
    if results["strengths"] is not None:
        plot_strength_distribution(results["strengths"], out_prefix="football_strength")

    # Optional communities
    plot_louvain_communities(G, results["directed"], out_png="football_communities.png")


if __name__ == "__main__":
    main()