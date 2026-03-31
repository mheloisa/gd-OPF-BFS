# Optimization Framework for Distributed Generation Allocation in Radial Networks

##  Description

A modular and extensible framework for **optimal planning of Distributed Generation (DG)** in radial distribution networks, using the **Backward-Forward Sweep (Power Sum)** power flow method and metaheuristic optimization algorithms.

### Objetivos

- **Minimize total active losses** in the feeder
- **Improve the voltage profile** (keep within regulatory limits: 0.95 ≤ V ≤ 1.05 p.u.)
- Simultaneously optimize **location and sizing** of DG units

---

## Key features

 **Three implemented metaheuristics:**
- **LMO** (Logarithmic Mean Optimization) - Parameter-free
- **PSO** (Particle Swarm Optimization) - Classic and robust
- **JAYA** - Simple and efficient

 **Flexibility in decision variables:**
- Optimize only power (fixed buses)
- Optimize position + power
- Reactive power control (Q=0, by power factor, or as a variable)

 **Modular object-oriented architecture:**
- Easy extension for new optimizers
- Easy addition of new objectives

---

##  Project Structure

```
gd-opf-bfs/
├── main.py                      # Main execution script
├── models/
│   ├── __init__.py
│   └── radial_network.py        # Radial network model
├── power_flow/
│   ├── __init__.py
│   └── power_sum.py             # BFS power flow
├── optimization/
│   ├── __init__.py
│   ├── base.py                  # Base abstract class
│   ├── lmo.py                   # LMO algorithm
│   ├── pso.py                   # PSO algorithm
│   └── jaya.py                  # JAYA algorithm
├── objectives/
│   ├── __init__.py
│   └── obj_functions.py         # Objective functions
├── data/
│   └── Rede417barrasAdaptado.txt # Network data
└── README.md
```

---

## Installation

### Requirements

- Python 3.8+
- NumPy
- Matplotlib

---

## User Guide

### 1. Basic Setup

Open the `main.py` file and configure the main parameters

```python
# Choose the optimizer
optimizer_name = "LMO"  # Options: "LMO", "PSO", "JAYA"

# Problem setup
n_dg = 10                          # Number of generators
penetration_limit = 0.30 * total_load_p  # Penetration limit (30%)

# Optimizer parameters
N_POP = 100      # Population size
MAX_ITER = 1000  # Number of iterations
```

### 2. Define Search Space

The `define_search_space()` method allows you to configure the decision variables:

#### Example 1: Optimize position and power (default mode)
```python
feeder.define_search_space(
    candidate_buses=None,     # None = all buses (except slack)
    P_min=0.0,                # Minimum power (MW)
    P_max=1.0,                # Maximum power (MW)
    n_dg=10,                  # Number of generators
    decision="pos_P",         # Optimize position + power
    position_mode="free",     # Free buses
    q_mode="zero",            # Q = 0
    verbose=True
)
```

#### Example 2: Optimize only powers (fixed buses)
```python
feeder.define_search_space(
    candidate_buses=[50, 100, 150],  # Predefined fixed buses
    P_min=0.0,
    P_max=2.0,
    n_dg=3,
    decision="P",             # Optimize only powers
    q_mode="zero",
    verbose=True
)
```

#### Example 3: With reactive power control by power factor
```python
feeder.define_search_space(
    candidate_buses=None,
    P_min=0.0,
    P_max=1.5,
    n_dg=5,
    decision="pos_P",
    position_mode="free",
    q_mode="pf",              # Q calculated by power factor
    pf=0.95,                  # Power factor = 0.95
    verbose=True
)
```

### 3. Run the Framework

```bash
python main.py
```

---

##  Configuration Parameters

### Decision Modes (`decision`)

| Mode      | Description    | Optimized Variables     |
| --------- | -------------- | ----------------------- |
| `"P"`     | Fixed buses    | Only active powers      |
| `"pos_P"` | Variable buses | Position + active power |


### Position Modes (`position_mode`)

| Mode      | Description    | Applicable When                                |
| --------- | -------------- | ---------------------------------------------- |
| `"free"`  | Any bus        | `decision="pos_P"`                             |
| `"fixed"` | Restricted set | `decision="pos_P"` + `candidate_buses` defined |


### Reactive Power Modes (`q_mode`)

| Mode       | Description        | Additional Parameters |
| ---------- | ------------------ | --------------------- |
| `"zero"`   | Q = 0              | -                     |
| `"pf"`     | Q via power factor | `pf` (e.g., 0.95)     |
| `"limits"` | Q as a variable    | `Q_min`, `Q_max`      |


---

## MAvailable Metaheuristics

### LMO (Logarithmic Mean Optimization)
- **Parameters:** `beta` (default: 1.0)
- **Complexity:** Medium-High
- **Convergence:** Variable

### PSO (Particle Swarm Optimization)
- **Parameters:** `w`, `c1`, `c2` (default: 0.7, 1.5, 1.5)
- **Complexity:** Medium
- **Convergence:** Fast

### JAYA
- **Parameters:** 0
- **Complexity:** Low
- **Convergence:** Moderate

---

##  Input Data Format

The network file should follow this format:

```
# Line 1: Comment
10.0                           # Base Voltage (kV)
# from_bus to_bus R(Ω) X(Ω) P_load(MW) Q_load(Mvar)
0    1    0.1    0.1    0.100    0.060
1    2    0.2    0.2    0.090    0.040
2    3    0.3    0.1    0.120    0.080
...
```

---

## References

### Metaheuristics
- **LMO:** Dagal et al. (2025). Logarithmic mean optimization algorithm. *Scientific Reports*.
- **PSO:** Kennedy & Eberhart (1995). Particle swarm optimization. *IEEE ICNN*.
- **JAYA:** Rao (2016). Jaya: A simple and new optimization algorithm. *IJIEC*.

---

## Authors

Developed as part of the Master's project in Electrical Engineering (PPgEE - UFCG).

---

## ⚠️ Notas Importantes

1. **Convergence:** Does not always guarantee convergence to the global optimum. It is recommended to run multiple times with different seeds.
2. **Execution Time:** Varies with the network size and optimizer parameters.
3. **Voltage Constraints:** Handled via penalization.
4. **DG Penetration:** Always respect local regulatory limits.

---

**Versiom:** 1.0.0  
**Last Updated:** Março 2026