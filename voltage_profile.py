"""Perfis de tensão e fluxos por ramo no IEEE-33: base, LMO e PSO/JAYA.

Coloque este arquivo na raiz do seu projeto, ao lado da pasta `data/`.
Reutiliza os módulos `models.radial_network` e `power_flow.power_sum`.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from models.radial_network import radialNetwork
from power_flow.power_sum import BFSPowerSummation


BARRAS_LMO = [10, 14, 16, 30, 32]
BARRAS_PSO_JAYA = [14, 17, 30, 31, 32]
N_RAMOS_DESTAQUE = 16  # use 32 para incluir todos os ramos no gráfico de destaque


def run_case(feeder_file, dg_buses=None):
    feeder = radialNetwork(feeder_file)
    solver = BFSPowerSummation(feeder, tol=1e-3, max_iter=100)

    if dg_buses is not None:
        n_dg = len(dg_buses)
        if n_dg == 0:
            raise ValueError("A lista de barras das GDs não pode ser vazia.")
        total_load_p = float(np.sum(feeder.P_load))
        P_each = 0.35 * total_load_p / n_dg

        feeder.define_search_space(
            candidate_buses=dg_buses,
            P_min=0.0,
            P_max=P_each,
            n_dg=n_dg,
            decision="P",
            q_mode="pf",
            pf=0.95,
            verbose=False,
        )
        solution = {
            "continuous": np.full(n_dg, P_each),
            "discrete": np.array([]),
        }
        buses, P, Q = feeder.apply_dg_from_optimizer(solution)
        print(f"GD nas barras {buses} | P (MW): {np.asarray(P)} | Q (MVAr): {np.asarray(Q)}")

    losses = solver.solve_power_flow(feeder, verbose=False)
    V_pu = (solver.V_mag / feeder.v_kv).copy()

    # A entrada (origem, destino) está orientada da subestação para jusante.
    # P_branch[j] é a potência na extremidade receptora do ramo;
    # somar a perda fornece o fluxo de potência ativa na extremidade emissora.
    flows = {
        (int(feeder.fathers[j]) + 1, int(j) + 1):
            float(solver.P_branch[j] + solver.delta_P_branch[j])
        for j in feeder.forward
    }

    name = "Caso base" if dg_buses is None else "Caso com GD"
    print(f"{name}: perdas = {losses * 1000:.3f} kW | Vmin = {np.nanmin(V_pu):.4f} p.u.")
    return losses, V_pu, flows


def plot_voltage(V_base, V_lmo, V_pso_jaya):
    buses = np.arange(1, len(V_base) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(buses, V_base, "o-", markersize=3, linewidth=1.2, label="Base case")
    ax.plot(buses, V_lmo, "s-", markersize=3, linewidth=1.2, label="LMO")
    ax.plot(buses, V_pso_jaya, "^-", markersize=3, linewidth=1.2, label="PSO/JAYA")
    ax.axhline(0.95, linestyle="--", linewidth=1, color="gray", label="Minimum voltage limit")
    ax.set(xlabel="Bus", ylabel="Voltage Magnitude (p.u.)", xlim=(1, 33), ylim=(0.89, 1.01))
    ax.set_xticks(np.arange(1, 34, 4))
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    #fig.savefig("voltage_profile_ieee33.pdf", bbox_inches="tight")
    #fig.savefig("voltage_profile_ieee33.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_branch_flows(flows_base, flows_lmo, flows_pso, n_destaque=None):
    edges = list(flows_base)
    if set(edges) != set(flows_lmo) or set(edges) != set(flows_pso):
        raise ValueError("As topologias dos três cenários não coincidem.")

    if n_destaque is not None and n_destaque < len(edges):
        # Seleciona os ramos mais afetados, mas mantém a ordem da topologia.
        changes = {
            e: max(abs(flows_base[e] - flows_lmo[e]),
                   abs(flows_base[e] - flows_pso[e])) for e in edges
        }
        top_edges = set(sorted(edges, key=lambda e: changes[e], reverse=True)[:n_destaque])
        edges = [e for e in edges if e in top_edges]

    x = np.arange(len(edges))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(12, len(edges) * 0.47), 5.1))
    ax.bar(x - width, [flows_base[e] for e in edges], width, label="Sem GD")
    ax.bar(x, [flows_lmo[e] for e in edges], width, label="LMO")
    ax.bar(x + width, [flows_pso[e] for e in edges], width, label="PSO/JAYA")
    ax.set_xticks(x, [f"{u}–{v}" for u, v in edges], rotation=60, ha="right")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Ramo (barra de origem – barra de destino)")
    ax.set_ylabel("Fluxo de potência ativa na extremidade emissora (MW)")
    ax.set_title("Fluxos ativos antes e depois da alocação de GD")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=3)
    fig.tight_layout()
    name = "fluxos_ramos_ieee33" if n_destaque is None else "fluxos_ramos_destaque_ieee33"
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def radial_layout(edges):
    """Obtém posições para desenho de árvore, respeitando a topologia carregada."""
    children = {}
    parent_nodes, child_nodes = set(), set()
    for parent, child in edges:
        children.setdefault(parent, []).append(child)
        parent_nodes.add(parent)
        child_nodes.add(child)
    for ch in children.values():
        ch.sort()
    roots = sorted(parent_nodes - child_nodes)
    if len(roots) != 1:
        raise ValueError("Não foi possível identificar uma única barra raiz.")

    root = roots[0]
    positions = {}
    leaf_counter = [0]

    def visit(node, depth):
        descendants = children.get(node, [])
        if not descendants:
            y = float(leaf_counter[0])
            leaf_counter[0] += 1
        else:
            ys = [visit(ch, depth + 1) for ch in descendants]
            y = float(np.mean(ys))
        positions[node] = (float(depth), y)
        return y

    visit(root, 0)
    if len(positions) != len(parent_nodes | child_nodes):
        raise ValueError("A topologia não é uma árvore conectada.")
    return positions


def plot_topology(flows_base, flows_lmo, flows_pso):
    """Mostra o sentido real do fluxo em cada cenário (inclusive reversões)."""
    edges = list(flows_base)
    positions = radial_layout(edges)
    cases = [
        ("(a) Sem GD", flows_base, []),
        ("(b) Com GD – LMO", flows_lmo, BARRAS_LMO),
        ("(c) Com GD – PSO/JAYA", flows_pso, BARRAS_PSO_JAYA),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(17, 8.2), sharex=True, sharey=True)
    for ax, (title, flows, dg_buses) in zip(axes, cases):
        for u, v in edges:
            start = positions[u]
            end = positions[v]
            p = flows[(u, v)]
            if p < -1e-8:
                start, end = end, start  # fluxo reverso
            if abs(p) < 1e-8:
                ax.plot([start[0], end[0]], [start[1], end[1]], color="0.70", lw=1.3)
            else:
                ax.annotate("", xy=end, xytext=start,
                            arrowprops=dict(arrowstyle="->", mutation_scale=10,
                                            lw=1.25, color="0.40", shrinkA=5, shrinkB=5))

        nodes = sorted(positions)
        ax.scatter([positions[b][0] for b in nodes],
                   [positions[b][1] for b in nodes],
                   s=31, c="white", edgecolors="black", zorder=3)
        if dg_buses:
            ax.scatter([positions[b][0] for b in dg_buses],
                       [positions[b][1] for b in dg_buses],
                       s=78, marker="o", c="tab:orange", edgecolors="black",
                       linewidths=0.7, zorder=4)
        for b in nodes:
            xx, yy = positions[b]
            ax.annotate(str(b), (xx, yy), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_axis_off()
        ax.margins(x=0.025, y=0.2)

    fig.suptitle("IEEE 33 barras — sentido dos fluxos de potência ativa (setas)", y=0.995)
    fig.text(0.5, 0.015,
             "Barras destacadas: GD instalada. Setas orientadas pelo sinal do fluxo ativo calculado.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.98))
    fig.savefig("topologia_fluxos_ieee33.pdf", bbox_inches="tight")
    fig.savefig("topologia_fluxos_ieee33.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    base_dir = Path(__file__).resolve().parent
    feeder_file = base_dir / "data" / "IEEE_feedertest_33Bus.txt"
    if not feeder_file.is_file():
        raise FileNotFoundError(f"Arquivo da rede não encontrado: {feeder_file}")

    _, V_base, flows_base = run_case(feeder_file)
    _, V_lmo, flows_lmo = run_case(feeder_file, BARRAS_LMO)
    _, V_pso, flows_pso = run_case(feeder_file, BARRAS_PSO_JAYA)

    plot_voltage(V_base, V_lmo, V_pso)
    plot_branch_flows(flows_base, flows_lmo, flows_pso)  # todos os 32 ramos
    plot_branch_flows(flows_base, flows_lmo, flows_pso, N_RAMOS_DESTAQUE)
    plot_topology(flows_base, flows_lmo, flows_pso)

    print("\nFiguras salvas: perfil de tensão, fluxos completos, fluxos em destaque e topologia.")


if __name__ == "__main__":
    main()    