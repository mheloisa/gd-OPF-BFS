from pathlib import Path
import numpy as np
from models.radial_network import radialNetwork
from power_flow.power_sum import PowerFlowBFS

def main():
    base_dir = Path(__file__).resolve().parent
    feeder_file = base_dir / "data" / "Rede417barrasAdaptado.txt"

    feeder = radialNetwork(feeder_file)

    print("n_bus =", feeder.n_bus)
    print("n_branches =", len(feeder.branches))
    print("children[0] =", feeder.children[0])

    pf_solver = PowerFlowBFS(feeder, tol=1e-3, max_iter=10)
    result =  pf_solver.solve_power_flow(feeder, verbose=True)

    total_load_p = float(np.sum(feeder.P_load))
    total_load_q = float(np.sum(feeder.Q_load))
    print("\n=== INFORMAÇÕES DO ALIMENTADOR ===")
    print(f"Carga total ativa: {total_load_p:.3f} MW")
    print(f"Carga total reativa: {total_load_q:.3f} Mvar")
    print(f"Tensão base: {feeder.v_kv} kV")

if __name__ == "__main__":
    main()