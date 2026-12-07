"""Figures (PDF) and LaTeX tables for Section VI, built from code/results/*.json.

Usage: python3 make_figures.py   (writes paper/figs/*.pdf and paper/tables/*.tex)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RES = HERE / "results"
FIGS = HERE.parent / "paper" / "figs"
TABS = HERE.parent / "paper" / "tables"

# Reference palette (light mode), categorical slots in their validated order, and chart chrome.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
ORDINAL_BLUE = ["#6da7ec", "#2a78d6", "#104281"]          # steps 300, 450, 650
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
MARKERS = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "grid.color": GRID, "grid.linewidth": 0.5,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
WIDTH = 3.4   # inches, one IEEE column


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def style(ax):
    ax.grid(True, which="major", axis="y")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ----------------------------------------------------------------------------- figures

def fig_neff():
    data = load("neff_families")
    sizes = data["sizes"]
    show = [("fixed ER graph", "Fixed graph"),
            ("ER, switch every 100 steps", "Switches every 100 steps"),
            ("i.i.d. ER each step", "New random graph each step"),
            ("i.i.d. broadcast radius", "New broadcast radii each step"),
            ("two hubs alternating", "Two hubs alternating"),
            ("hub rotating over all agents", "Hub rotating over all agents")]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.25))
    for k, (key, label) in enumerate(show):
        hollow = dict(markerfacecolor="white", markersize=5.5, linestyle="--", zorder=3) if k == 0 else {}
        ax.plot(sizes, data["rows"][key], color=SERIES[k], marker=MARKERS[k], label=label, **hollow)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_xlabel(r"Zone size $n_{\mathcal{M}}$")
    ax.set_ylabel(r"$n^{\mathrm{avg}}_{\mathrm{eff}}/n_{\mathcal{M}}$")
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=2.2, columnspacing=1.0)
    ax.set_ylim(0.005, 1.6)
    fig.savefig(FIGS / "neff_families.pdf")
    plt.close(fig)


def fig_ucurve():
    sweep, main = load("sweep"), load("main")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.2))
    for k, m in enumerate((8, 32, 128)):
        Ms = sorted({r["M"] for r in sweep})
        vals = np.array([[r["mse"] for r in sweep if r["m"] == m and r["M"] == M] for M in Ms])
        mean, sd = vals.mean(1), vals.std(1, ddof=1)
        ax.errorbar(Ms, mean, yerr=sd, color=ORDINAL_BLUE[k], marker=MARKERS[k], capsize=1.5,
                    elinewidth=0.6, label=f"{m} seasons per farm")
        sel = [r for r in main if r["m"] == m]
        ax.plot(np.mean([r["zones"] for r in sel]), np.mean([r["covariate"]["mean"] for r in sel]),
                marker="*", markersize=11, color=ORDINAL_BLUE[k], markeredgecolor=INK, markeredgewidth=0.6,
                linestyle="none", zorder=5)
    ax.plot([], [], marker="*", color="white", markeredgecolor=INK, markeredgewidth=0.6, linestyle="none",
            markersize=9, label="covariate zoning chosen by validation")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 100], ["1", "2", "4", "8", "16", "32", "100"])
    ax.set_xlabel("Number of zones")
    ax.set_ylabel("Personalized test MSE")
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, columnspacing=1.0)
    ax.set_ylim(0.1, 0.72)
    fig.savefig(FIGS / "ucurve.pdf")
    plt.close(fig)


def fig_floor():
    rows = load("floor")
    H = np.array([r["H2"] for r in rows])
    g = np.array([r["gap"] for r in rows])
    fig, ax = plt.subplots(figsize=(WIDTH, 2.0))
    ax.scatter(H, g, s=9, color=SERIES[0], alpha=0.7, edgecolors="white", linewidths=0.4)
    slope = np.sum(H * g) / np.sum(H * H)
    xs = np.linspace(0, H.max() * 1.02, 50)
    ax.plot(xs, slope * xs, color=INK2, linewidth=0.8, linestyle="--")
    ax.set_xlabel(r"Covariate heterogeneity $\tilde H_{\mathcal{M}}^2$")
    ax.set_ylabel(r"Mean $\|\nabla F_i(x_i)\|^2$ in zone")
    style(ax)
    fig.savefig(FIGS / "floor.pdf")
    plt.close(fig)
    return float(np.corrcoef(H, g)[0, 1]), len(rows)


def fig_map(seed=3, m=32):
    """One benchmark instance: covariate zones (merge rule, eta from validation) and geographic zones."""
    import sys
    sys.path.insert(0, str(HERE))
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans
    from agri_benchmark import Network, Region, covariate_distances, greedy_zoning

    rec = [r for r in load("main") if r["m"] == m and r["seed"] == seed][0]
    region = Region(100, np.random.default_rng(seed))
    cov_z = greedy_zoning(covariate_distances(region.cov), rec["eta"])
    M = len(np.unique(cov_z))
    assert M == rec["zones"] and M <= len(SERIES)
    geo_z = KMeans(M, n_init=10, random_state=seed).fit_predict(region.pos)
    overlap = np.array([[np.sum((cov_z == a) & (geo_z == b)) for b in range(M)] for a in range(M)])
    rows, cols = linear_sum_assignment(-overlap)            # color each geographic zone like its best match
    geo_z = np.array([dict(zip(cols, rows))[g] for g in geo_z])

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.95))
    for ax, zones, title in ((axes[0], cov_z, "(a) Covariate zones"), (axes[1], geo_z, "(b) Geographic zones")):
        rng = np.random.default_rng(seed + 5)
        R, _ = Network(region, zones, rng).step(1, rng)
        for i, j in zip(*np.nonzero(R - np.diag(np.diag(R)))):
            ax.plot(region.pos[[i, j], 0], region.pos[[i, j], 1], color=GRID, linewidth=0.5, zorder=1)
        for z in range(M):
            pts = region.pos[zones == z]
            ax.scatter(pts[:, 0], pts[:, 1], s=13, color=SERIES[z], marker=MARKERS[z], edgecolors="white",
                       linewidths=0.4, zorder=3)
            cx, cy = pts.mean(0)
            ax.text(cx, cy, str(z + 1), fontsize=7, fontweight="bold", color=INK, ha="center", va="center", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=AXIS, linewidth=0.4))
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, pad=3)
        ax.set_xlabel("west $\\rightarrow$ east (wetter)", labelpad=2)
    axes[0].set_ylabel("latitude", labelpad=2)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(FIGS / "map.pdf")
    plt.close(fig)
    return M


def fig_curves():
    nw = load("network")
    show = [("server", "Exact averaging (server)"), ("fixed", "Fixed one-way links"),
            ("radio", "Time-varying one-way links"), ("hubs", "Two broadcast hubs alternating")]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.0))
    for k, (key, label) in enumerate(show):
        curves = [dict((int(t), v) for t, v in r["curve"]) for r in nw if r["topology"] == key]
        steps = sorted(curves[0])
        vals = np.array([[c[t] for t in steps] for c in curves])
        mean, sd = vals.mean(0), vals.std(0, ddof=1)
        ax.fill_between(steps, mean - sd, mean + sd, color=SERIES[k], alpha=0.15, linewidth=0)
        ax.plot(steps, mean, color=SERIES[k], marker=MARKERS[k], label=label)
    ax.set_xlabel("Iteration $k$")
    ax.set_ylabel("Personalized test MSE")
    style(ax)
    ax.legend(loc="upper right", ncol=1)
    fig.savefig(FIGS / "curves.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- tables

def pm(values, digits=3):
    v = np.asarray(values)
    return f"{v.mean():.{digits}f} $\\pm$ {v.std(ddof=1):.{digits}f}"


def table_main():
    main = load("main")
    names = [("local", "Local MAML (no collaboration)"), ("fedavg", "FedAvg-style training + one step"),
             ("global", "One zone (decentralized Per-FedAvg)"), ("random", "Random zones"),
             ("geographic", "Geographic zones"), ("covariate", "Covariate zones (greedy merge)"),
             ("covariate_server", "Covariate zones, server (reference)")]
    best = {m: min(np.mean([r[k]["mean"] for r in main if r["m"] == m]) for k, _ in names[:-1]) for m in (8, 32, 128)}
    lines = []
    for key, label in names:
        cells = []
        for m in (8, 32, 128):
            vals = [r[key]["mean"] for r in main if r["m"] == m]
            cell = pm(vals)
            if key != "covariate_server" and round(np.mean(vals), 3) == round(best[m], 3):
                cell = "\\textbf{" + cell.replace(" $\\pm$ ", "} $\\pm$ ")
            cells.append(cell)
        if key == "covariate_server":
            lines.append("\\midrule")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    zones = {m: [r["zones"] for r in main if r["m"] == m] for m in (8, 32, 128)}
    (TABS / "main.tex").write_text("\n".join(lines) + "\n")
    return zones


def table_coldstart():
    cs = load("coldstart")
    rows = [("global", "One-zone model"), ("nearest_farm", "Zone of the nearest farm"),
            ("covariate", "Smallest mean covariate distance"), ("oracle", "Best zone in hindsight")]
    lines = [f"{label} & {pm([r[k] for r in cs])} \\\\" for k, label in rows]
    (TABS / "coldstart.tex").write_text("\n".join(lines) + "\n")


def table_network():
    nw = load("network")
    rows = [("server", "Exact averaging (server)"), ("fixed", "Fixed one-way radio links"),
            ("radio", "Time-varying one-way radio links"), ("hubs", "Two broadcast hubs alternating")]
    lines = []
    for key, label in rows:
        finals = [dict((int(k), v) for k, v in r["curve"])[2500] for r in nw if r["topology"] == key]
        lines.append(f"{label} & {pm(finals)} \\\\")
    (TABS / "network.tex").write_text("\n".join(lines) + "\n")


def table_neffsim():
    sim = load("neff_simulate")
    cases = [("fixed ER graph", "Fixed graph"), ("i.i.d. ER each step", "New random graph each step"),
             ("two hubs alternating", "Two hubs alternating")]
    lines = []
    for key, label in cases:
        cells = []
        for n in (8, 16, 32, 64):
            r = [x for x in sim if x["case"] == key and x["n"] == n and x["btil"] == 0.05][0]
            cells.append(f"{r['measured']:.1f}/{r['predicted']:.1f}")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    small = {x["n"]: x for x in sim if x["btil"] == 0.003}
    lines.append("Two hubs, $\\beta_{\\mathrm{av}}=0.003$ & -- & " + " & ".join(
        f"{small[n]['measured']:.1f}/{small[n]['predicted']:.1f}" for n in (16, 32)) + " & -- \\\\")
    (TABS / "neffsim.tex").write_text("\n".join(lines) + "\n")


def table_sparse():
    sp = load("neff_sparse")
    lines = []
    for r in sp:
        sm = np.sqrt(r["m"])
        lines.append(f"{r['c']:.0f} & {r['n']} & {r['m']:.1f} & {r['sigma'] * sm:.2f} & {r['eps_R'] * sm:.2f} & "
                     f"{r['nbar']:.3f} & {(1 - r['nbar']) * sm:.2f} \\\\")
    (TABS / "sparse.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- Part 1 and Part 2 reports

def fig_part1_certificate(seed=100):
    """Meta-gradient dissimilarity of farm pairs against covariate and geographic distance (trained point)."""
    rec = [r for r in load("progress_certificate") if r["seed"] == seed][0]
    g = np.array(rec["trained"])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.75), sharey=True)
    for ax, key, label in ((axes[0], "cov", "(a) Covariate distance $\\delta_{ij}$"),
                           (axes[1], "geo", "(b) Geographic distance")):
        x = np.array(rec[key])
        ax.scatter(x, g, s=2, color=SERIES[0], alpha=0.18, linewidths=0, rasterized=True)
        edges = np.quantile(x, np.linspace(0, 1, 13))
        mids = 0.5 * (edges[1:] + edges[:-1])
        meds = [np.median(g[(x >= a) & (x <= b)]) for a, b in zip(edges[:-1], edges[1:])]
        ax.plot(mids, meds, color=SERIES[1], marker="o", markersize=2.5, label="binned median")
        ax.set_xlabel(label)
        ax.text(0.04, 0.95, f"$r={np.corrcoef(x, g)[0, 1]:.2f}$", transform=ax.transAxes, va="top", fontsize=7)
        style(ax)
    axes[0].set_ylabel(r"$\|\nabla F_i(w)-\nabla F_j(w)\|$")
    axes[1].legend(loc="lower right")
    fig.subplots_adjust(wspace=0.14)
    fig.savefig(FIGS / "part1_certificate.pdf", dpi=300)
    plt.close(fig)


def table_part1_pilot():
    pilot = load("progress_pilot")
    rows = [("local", "Local MAML (no collaboration)"), ("fedavg", "FedAvg-style training + one step"),
            ("global", "One zone, Per-PushPull"), ("global_server", "One zone, exact averaging"),
            ("ward10", "Ten covariate zones, Per-PushPull")]
    lines = [f"{label} & {pm([r[k]['mean'] for r in pilot])} & {np.mean([r[k]['p90'] for r in pilot]):.3f} \\\\"
             for k, label in rows]
    (TABS / "part1_pilot.tex").write_text("\n".join(lines) + "\n")


def fig_part2_tradeoff():
    rows = load("progress_tradeoff")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
    for k, m in ((0, 8), (2, 128)):
        Ms = sorted({r["M"] for r in rows if r["M"] != "merge"})
        vals = np.array([[r["mse"] for r in rows if r["m"] == m and r["M"] == M] for M in Ms])
        ax.errorbar(Ms, vals.mean(1), yerr=vals.std(1, ddof=1), color=ORDINAL_BLUE[k], marker=MARKERS[k],
                    capsize=1.5, elinewidth=0.6, label=f"{m} seasons per farm")
        sel = [r for r in rows if r["m"] == m and r["M"] == "merge"]
        ax.plot(np.mean([r["zones"] for r in sel]), np.mean([r["mse"] for r in sel]), marker="*", markersize=11,
                color=ORDINAL_BLUE[k], markeredgecolor=INK, markeredgewidth=0.6, linestyle="none", zorder=5)
    ax.plot([], [], marker="*", color="white", markeredgecolor=INK, markeredgewidth=0.6, linestyle="none",
            markersize=9, label="merge rule, $\\eta$ from validation")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 100], ["1", "2", "4", "8", "16", "32", "100"])
    ax.set_xlabel("Number of zones")
    ax.set_ylabel("Personalized test MSE")
    style(ax)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(s) for s in ("8 seasons per farm", "128 seasons per farm")]
    order += [i for i, s in enumerate(labels) if s.startswith("merge rule")]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.22), ncol=3, columnspacing=0.8, handletextpad=0.3)
    fig.savefig(FIGS / "part2_tradeoff.pdf")
    plt.close(fig)


def progress_summary():
    """Numbers quoted in the Part 1 and Part 2 reports."""
    out = {}
    for r in load("progress_certificate"):
        g0, g1 = np.array(r["init"]), np.array(r["trained"])
        cov, geo = np.array(r["cov"]), np.array(r["geo"])
        out[f"cert_{r['seed']}"] = (f"trained r_cov={np.corrcoef(cov, g1)[0, 1]:.3f} r_geo={np.corrcoef(geo, g1)[0, 1]:.3f}"
                                    f" | init r_cov={np.corrcoef(cov, g0)[0, 1]:.3f} r_geo={np.corrcoef(geo, g0)[0, 1]:.3f}"
                                    f" | close pairs (cov<0.2) mean={g1[cov < 0.2].mean():.3f}, all mean={g1.mean():.3f}")
    rows = load("progress_tradeoff")
    for m in (8, 128):
        Ms = sorted({r["M"] for r in rows if r["M"] != "merge"})
        means = {M: np.mean([r["mse"] for r in rows if r["m"] == m and r["M"] == M]) for M in Ms}
        sel = [r for r in rows if r["m"] == m and r["M"] == "merge"]
        out[f"tradeoff_{m}"] = (", ".join(f"{M}:{v:.3f}" for M, v in means.items())
                                + f" | merge zones={[r['zones'] for r in sel]} mse={np.mean([r['mse'] for r in sel]):.3f}"
                                + f" eta={[r['eta'] for r in sel]}")
    return out


def summary():
    """Numbers quoted in the text."""
    main, sweep, rough, cs, nw = load("main"), load("sweep"), load("roughsoil"), load("coldstart"), load("network")
    out = {}
    for m in (8, 32, 128):
        Ms = sorted({r["M"] for r in sweep})
        means = [np.mean([r["mse"] for r in sweep if r["m"] == m and r["M"] == M]) for M in Ms]
        out[f"sweep_best_M_{m}"] = Ms[int(np.argmin(means))]
        for k in ("global", "geographic", "covariate", "local"):
            out[f"{k}_{m}"] = float(np.mean([r[k]["mean"] for r in main if r["m"] == m]))
            out[f"{k}_p90_{m}"] = float(np.mean([r[k]["p90"] for r in main if r["m"] == m]))
    for k in ("local", "global", "geographic", "covariate"):
        out[f"rough_{k}"] = float(np.mean([r[k]["mean"] for r in rough]))
    for k in ("global", "covariate", "nearest_farm", "oracle"):
        out[f"cold_{k}"] = float(np.mean([r[k] for r in cs]))
    return out


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    TABS.mkdir(parents=True, exist_ok=True)
    fig_neff()
    fig_ucurve()
    r, nz = fig_floor()
    zones = table_main()
    table_coldstart()
    fig_curves()
    print("map zones:", fig_map())
    table_neffsim()
    table_sparse()
    s = summary()
    print(f"floor: correlation {r:.3f} over {nz} zones")
    print("zones chosen:", zones)
    for k, v in s.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    if (RES / "progress_tradeoff.json").exists():
        fig_part1_certificate()
        table_part1_pilot()
        fig_part2_tradeoff()
        for k, v in progress_summary().items():
            print(f"{k}: {v}")
