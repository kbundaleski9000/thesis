import matplotlib.pyplot as plt
import seaborn as sns
import torch
import numpy as np


def plot_heatmap(data, mask=None, title="Heatmap", xlabel="X-axis", ylabel="Y-axis"):
    plt.figure(figsize=(6, 5))
    
    # If mask is provided, the background (facecolor) will show through the True values
    ax = sns.heatmap(data, 
                     mask=mask, 
                     annot=True, 
                     cmap="viridis", 
                     fmt=".2f")
    
    # Set the background color to black (this is what "masked" cells will look like)
    ax.set_facecolor('black')
    
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()

def compute_exploitability_multigroup(solvers, policies, flows, theta_list):
    """
    Per-group exploitability at the Nash equilibrium candidate.
    """
    L_total = torch.stack(flows).sum(dim=0)
    results = {}
    with torch.no_grad():
        for k, solver in enumerate(solvers):
            q = solver.compute_q_values(
                flows[k], L_total, policies[k], theta_list[k]
            )
            pi   = policies[k]
            ent  = -torch.sum(pi * torch.log(pi + 1e-9), dim=-1)
            V_pi = torch.sum(pi * q, dim=-1) + solver.tau * ent
            V_br = solver.tau * torch.logsumexp(q / solver.tau, dim=-1)
            sr, sc = solver.group["source"]
            results[k] = (V_br[0, sr, sc] - V_pi[0, sr, sc]).item()
    return results

def plot_losses(loss_dict, title="Leader Loss Over Training", xlabel="Training Step", ylabel="Loss"):
    plt.figure(figsize=(8, 6))
    for label, losses in loss_dict.items():
        plt.plot(losses, label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

def plot_losses_line(loss_dict, title="Followers Cost Over Training", xlabel="Training Step", ylabel="Cost"):
    plt.figure(figsize=(8, 6))
    for label, losses in loss_dict.items():
        plt.plot(losses, label=label)
    
    # Draw a horizontal dashed line at y = 2.00
    plt.axhline(y=2.00, color='red', linestyle='--', linewidth=1.5, label='No leader, Nash (2.00)')
    plt.axhline(y=1.6172, color='blue', linestyle='--', linewidth=1.5, label='Social optimum (1.617)')  # 1.625 = shortcut closed
    
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ── Thesis figure: 5 seeds, mean ± 1 std ──────────────────────────────
# Colors: validated categorical slots (blue, orange, aqua) + neutral ink for reference lines.
_INK, _INK_2, _GRID, _AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
_SERIES = {"travel_cost": "#257de0", "middle": "#257de0", "top": "#f47230", "bottom": "#00b894"}


def _style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(_AXIS)
    ax.tick_params(colors=_INK_2, labelsize=8, length=3)
    ax.grid(True, axis="y", color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _mean_std_line(ax, data, color, label, linestyle="-", bounds=(None, None)):
    """Mean line with a ±1 std band. The band is clipped to bounds (the feasible range) because
    seeds converge at slightly different epochs, which makes a symmetric band overshoot."""
    epochs = np.arange(data.shape[1])
    mean, std = data.mean(axis=0), data.std(axis=0)
    lo, hi = mean - std, mean + std
    if bounds[0] is not None: lo = np.maximum(lo, bounds[0])
    if bounds[1] is not None: hi = np.minimum(hi, bounds[1])
    ax.fill_between(epochs, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.plot(epochs, mean, color=color, linewidth=1.6, linestyle=linestyle, label=label)
    return mean


_RC = {"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
       "axes.labelcolor": _INK_2, "text.color": _INK, "pdf.fonttype": 42}


def _draw_cost_panel(ax, runs, nash_cost, optimum_cost, title):
    """Total travel cost, mean ± 1 std, with the Nash and social-optimum reference lines."""
    n_seeds, n_epochs = runs["travel_cost"].shape
    x_end = n_epochs - 1
    ax.axhline(nash_cost, color=_INK_2, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
    ax.text(x_end, nash_cost + 0.012, f"No leader (Nash equilibrium): {nash_cost:.3f}",
            ha="right", va="bottom", fontsize=8, color=_INK_2)
    ax.axhline(optimum_cost, color=_INK_2, linestyle=(0, (1, 2)), linewidth=0.9, zorder=1)
    ax.text(x_end, optimum_cost - 0.014, f"Social optimum: {optimum_cost:.3f}",
            ha="right", va="top", fontsize=8, color=_INK_2)
    mean_c = _mean_std_line(ax, runs["travel_cost"], _SERIES["travel_cost"], "AMID leader",
                            bounds=(optimum_cost, None))
    ax.text(x_end, mean_c[-1] + 0.014, f"AMID leader: {mean_c[-1]:.3f}",
            ha="right", va="bottom", fontsize=8, color=_INK)
    ax.text(0.97, 0.58, f"mean ± 1 std over {n_seeds} seeds", transform=ax.transAxes,
            ha="right", va="center", fontsize=8, color=_INK_2)
    ax.set_ylim(optimum_cost - 0.08, nash_cost + 0.07)
    ax.set_xlim(0, x_end)
    ax.set_title(title, loc="left", color=_INK)
    ax.set_xlabel("Leader epoch")
    ax.set_ylabel("Travel cost")
    _style_axis(ax)


def _draw_route_panel(ax, runs, title):
    """Share of drivers on each route, mean ± 1 std."""
    x_end = runs["middle"].shape[1] - 1
    routes = [("middle", "Middle 0→1→2→3", "Middle", "-"),
              ("top", "Top 0→1→3", "Top", "-"),
              ("bottom", "Bottom 0→2→3", "Bottom", (0, (4, 2)))]
    ends = {key: _mean_std_line(ax, runs[key], _SERIES[key], label, ls, bounds=(0.0, 1.0))[-1]
            for key, label, _, ls in routes}
    # short direct labels at the right end; nudge apart when two routes end at the same share
    close = abs(ends["top"] - ends["bottom"]) < 0.08
    nudge = {"middle": 0.06, "top": 0.06 if close else 0.0, "bottom": -0.06 if close else 0.0}
    for key, _, short, _ in routes:
        ax.text(x_end - 1, ends[key] + nudge[key], short, ha="right", va="center", fontsize=8, color=_INK)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlim(0, x_end)
    ax.set_title(title, loc="left", color=_INK)
    ax.set_xlabel("Leader epoch")
    ax.set_ylabel("Share of drivers")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.8), frameon=False, fontsize=8,
              handlelength=2.2, labelcolor=_INK_2)
    _style_axis(ax)


def _save(fig, path):
    fig.savefig(f"{path}.pdf", bbox_inches="tight")             # vector, for LaTeX
    fig.savefig(f"{path}.png", dpi=300, bbox_inches="tight")


def plot_braess_runs(runs, nash_cost, optimum_cost, save_path=None, show=True, separate=False):
    """
    4-node Braess network, mean ± 1 std over seeds.
    runs: dict of arrays (num_seeds, num_epochs) with keys travel_cost, middle, top, bottom.
    nash_cost: no-leader equilibrium cost; optimum_cost: social optimum (lowest feasible cost).
    separate=False: one figure with panels (a) and (b), saved as save_path.pdf / .png. Returns fig.
    separate=True:  two figures, saved as save_path_cost.pdf / .png and save_path_routes.pdf / .png
                    (titles without (a)/(b), use LaTeX subcaptions). Returns (fig_cost, fig_routes).
    Bands are clipped to the feasible range (cost >= optimum, shares in [0, 1]); say so in the caption.
    """
    import matplotlib as mpl
    with mpl.rc_context(_RC):
        if separate:
            fig_c, ax_c = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
            _draw_cost_panel(ax_c, runs, nash_cost, optimum_cost, "Total travel cost")
            fig_r, ax_r = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
            _draw_route_panel(ax_r, runs, "Share of drivers per route")
            if save_path:
                _save(fig_c, f"{save_path}_cost")
                _save(fig_r, f"{save_path}_routes")
            if show:
                plt.show()
            return fig_c, fig_r

        fig, (ax_c, ax_r) = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
        _draw_cost_panel(ax_c, runs, nash_cost, optimum_cost, "(a) Total travel cost")
        _draw_route_panel(ax_r, runs, "(b) Share of drivers per route")
        if save_path:
            _save(fig, save_path)
        if show:
            plt.show()
    return fig