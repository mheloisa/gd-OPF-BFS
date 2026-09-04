# Optimization Framework for Distributed Generation Allocation in Radial Networks

A modular and extensible framework for **optimal planning of Distributed Generation (DG)** in radial distribution networks, using the **Backward-Forward Sweep (Power Sum)** power flow method and metaheuristic optimization algorithms.

**Flexibility in decision variables:**
- Optimize only power (fixed buses);
- Optimize position + power;
- Reactive power control (Q = 0, by power factor, or as a variable).

**Modular object-oriented architecture:**
- Easy extension for new optimizers;
- Easy addition of new objectives.

**Three implemented metaheuristics:**
- **LMO** (Logarithmic Mean Optimization) - Parameter-free;
- **PSO** (Particle Swarm Optimization) - Classic and robust;
- **JAYA** - Simple and efficient.

---

## 1. Project Objectives

- **Minimize total active losses** in the feeder;
- **Improve the voltage profile** by keeping voltage magnitudes within regulatory limits: 0.95 ≤ V ≤ 1.05 p.u.;
- Simultaneously optimize the **location and sizing** of DG units.

---

## 2. Optimization Problem Formulation

### 2.1 Objective Function

For this implementation, the adopted objective function is the **minimization of total active power losses** in the network, with additional penalty terms applied whenever a candidate solution violates operational constraints. According to the `LossMinimizationObjective` class, the minimized value is given by:


$\min F(\mathbf{x}) = P_{\mathrm{loss}}(\mathbf{x}) + \Pi(\mathbf{x}),$

where:

- $P_{\mathrm{loss}}(\mathbf{x})$ is the total active power loss calculated by the BFS power flow;
- $\Pi(\mathbf{x})$ is the penalty term associated with constraint violations.

In the code, the decision vector $\mathbf{x}$ is composed of:

- **discrete variables**: bus indices where the DG units are installed;
- **continuous variables**: active power outputs of the DG units;
- optionally, the code structure already supports future expansion for reactive power values as continuous variables, although the current objective function is called with `optimize_Q=False`.

### 2.2 Loss Model

The active power losses are obtained from the `PowerFlowBFS` solver, which calculates, for each branch, the following term:

$\Delta P_j = R_j \frac{P_j^2 + Q_j^2}{V_j^2}$

where:

- $R_j$: resistance of the branch associated with bus $j$;
- $P_j$: active power flow in the branch;
- $Q_j$: reactive power flow in the branch;
- $V_j$: voltage magnitude at bus $j$.

The total active power loss of the network is then:

$P_{\mathrm{loss}} = \sum_{j=1}^{N_b-1} \Delta P_j$

where $N_b$ is the total number of buses in the network. This quantity, expressed in MW, is the main performance criterion minimized by the framework. Its implementation follows directly from the calculation performed in the `solve_power_flow()` routine of the `power_sum.py` file.

### 2.3 Net Power Injections

The network is evaluated based on the nodal net power injections:

$P_i^{\mathrm{inj}} = P_i^{\mathrm{load}} - P_i^{\mathrm{dg}}$

$Q_i^{\mathrm{inj}} = Q_i^{\mathrm{load}} - Q_i^{\mathrm{dg}}$

That is, DG reduces the net demand observed by the feeder. This modeling is implemented in the `net_power_injections()` method of the `radialNetwork` class.

---

## 3. Considered Constraints

The current formulation explicitly considers the following constraints.

### 3.1 Voltage Limits

For each bus of the network, except the slack bus, the following limits must be respected:

$V_{\min} \leq V_i \leq V_{\max}$

In `main.py`, the adopted configuration is:

$V_{\min} = 0.95 \; \text{p.u.}, \qquad V_{\max} = 1.05 \; \text{p.u.}$

If any bus violates this interval, a quadratic penalty is applied to the objective function:

$\Pi_V = \sum_i \begin{cases} 10^6 (V_{\min} - V_i)^2, & V_i < V_{\min} \\ 10^6 (V_i - V_{\max})^2, & V_i > V_{\max} \\0, & \text{otherwise} \end{cases}$

This logic is implemented in `LossMinimizationObjective` class.

### 3.2 Total DG Penetration Limit

The sum of the allocated active powers must respect the specified penetration limit:

$\sum_{k=1}^{n_{dg}} P_{dg,k} \leq P_{\mathrm{pen}}$

In the main script, this limit is defined as 30% of the total active load of the network:

$P_{\mathrm{pen}} = 0.30 \cdot P_{\mathrm{load,tot}}$

If the sum of the DG powers exceeds this limit, the code applies a penalty of the following type:

$\Pi_{\mathrm{pen}} = 10^9\left(\sum_{k=1}^{n_{dg}} P_{dg,k} - P_{\mathrm{pen}}\right)^2$

according to the `LossMinimizationObjective` class.

### 3.3 Uniqueness of Allocation Buses

It is not allowed to allocate two DG units at the same bus within the same candidate solution. If repeated buses occur, the solution is considered infeasible and receives a severe penalty. In the objective function, this is handled by directly returning a very high value (`1e9`).

In the case of PSO, there is also an explicit repair routine (`repair_unique`) to avoid duplication in the discrete bus indices.

### 3.4 Decision Variable Limits

Each DG unit must respect the lower and upper bounds defined in the search space:

$P_{\min} \leq P_{dg,k} \leq P_{\max}$

When the position is also a decision variable, each discrete index must belong to the set of candidate buses defined by the user. The `radialNetwork` class allows two main modes:

- `decision="P"`: only the active powers are optimized, with previously fixed buses;
- `decision="pos_P"`: position and active power are simultaneously optimized.

Furthermore, for `position_mode="free"`, all buses except the slack bus may be candidates; for `position_mode="fixed"`, only a subset provided by the user is allowed. These rules are implemented in `define_search_space()` and `get_optimization_parameters()`.

#### Decision Modes (`decision`)

| Mode      | Description    | Optimized Variables     |
| --------- | -------------- | ----------------------- |
| `"P"`     | Fixed buses    | Only active powers      |
| `"pos_P"` | Variable buses | Position + active power |

#### Position Modes (`position_mode`)

| Mode      | Description    | Applicable When                                |
| --------- | -------------- | ---------------------------------------------- |
| `"free"`  | Any bus        | `decision="pos_P"`                             |
| `"fixed"` | Restricted set | `decision="pos_P"` + `candidate_buses` defined |

#### Reactive Power Modes (`q_mode`)

| Mode       | Description        | Additional Parameters |
| ---------- | ------------------ | --------------------- |
| `"zero"`   | Q = 0              | -                     |
| `"pf"`     | Q via power factor | `pf` (e.g., 0.95)     |
| `"limits"` | Q as a variable    | `Q_min`, `Q_max`      |

### 3.5 Electrical Feasibility and Power Flow Convergence

Whenever a candidate solution causes the power flow calculation to fail, the objective function returns an extremely high penalty (`1e12`). Thus, solutions that induce inappropriate numerical behavior or electrically inconsistent operating conditions are automatically rejected by the search process in the `LossMinimizationObjective` class.

---

## 4. Radial Network Modeling

The electrical network model is defined by the `radialNetwork` class, which represents:

- number of buses;
- slack bus;
- active and reactive loads per bus;
- base voltage;
- active and reactive distributed generation vectors;
- branches with resistance and reactance;
- parent-child relationships of the radial topology.

The feeder is read from a text file. During network loading, the code:

1. reads the system parameters;
2. stores the branches as `radialBranch` objects;
3. builds the nodal load vectors;
4. constructs the radial tree;
5. prepares the data structures required by the BFS method.

The topology is validated by checking connectivity and the absence of loops, reinforcing that the framework was specifically designed for **radial networks**.

---

## 5. Backward/Forward Sweep Power Flow

The `power_flow/power_sum.py` module implements the BFS method, which is suitable for radial systems. The process essentially follows two iterative steps:

### 5.1 Backward Sweep

In the backward sweep, branch powers are accumulated from the leaves toward the root:

$P_j = P_j^{\mathrm{inj}} + \sum_{m \in \Omega_j^{\mathrm{child}}} \left(P_m + \Delta P_m\right)$

$Q_j = Q_j^{\mathrm{inj}} + \sum_{m \in \Omega_j^{\mathrm{child}}} \left(Q_m + \Delta Q_m\right)$

### 5.2 Forward Sweep

In the forward sweep, voltage magnitudes are updated from the root toward the leaves, together with the losses of each branch. The implemented algorithm uses the following expressions:

$B = \frac{V_k^2}{2} - R_j P_j - X_j Q_j$

$C = (R_j^2 + X_j^2)(P_j^2 + Q_j^2)$

$V_j = \sqrt{B + \sqrt{B^2 - C}}$

Convergence is monitored through the variation of total active and reactive losses between consecutive iterations.

---

## 6. Implemented Metaheuristics

The project contains an abstract base class (`MetaheuristicBase`) that standardizes attributes such as the objective function, number of variables, bounds, and convergence history. Based on this class, three methods were implemented.

### 6.1 PSO

The `PSO_Optimizer` treats the problem as a mixed-variable optimization problem:

- continuous variables: updated using traditional velocity and position equations;
- discrete variables: updated using a discretized version of the velocity, followed by a repair step to avoid duplicated buses.

Main parameters:

- `w`: inertia weight;
- `c1`: cognitive component;
- `c2`: social component;
- `num_particles`: number of particles;
- `max_iter`: maximum number of iterations.

### 6.2 JAYA

The `JAYA_Optimizer` is an algorithm without specific movement control parameters, based on moving candidate solutions toward the best individual and away from the worst individual. The implementation uses an internal continuous vector for all variables, decoding the discrete components by rounding and saturation within the admissible limits.

### 6.3 LMO

The `LMO_Optimizer` uses the logarithmic mean to generate new solutions and includes a `beta` parameter to control stochastic perturbation. As with the other algorithms, it operates internally in a continuous space and later decodes the discrete variables. The current implementation is already adapted for mixed-variable problems.

---

## 7. Statistical Analysis of Multiple Runs

The `utils/statistical_analysis.py` module adds an important layer to the project: the statistical evaluation of algorithm performance. The `MultipleRunAnalysis` class repeatedly executes the optimizer and stores, for each run:

- best fitness value;
- best solution found;
- execution time;
- convergence history;
- final losses;
- total allocated DG power;
- minimum and maximum voltage magnitudes.

From these results, the code calculates measures such as:

- mean;
- median;
- standard deviation;
- minimum and maximum;
- quartiles.

In addition, the module supports:

- generation of loss boxplots;
- comparison of convergence curves;
- export of results to CSV.

This module is particularly relevant because metaheuristics are stochastic algorithms; therefore, evaluating only a single run may not adequately represent their average behavior.

---

## 8. Project Structure

```
gd-opf-bfs/
├── data/
│ └── Rede417barrasAdaptado.txt # Data from the 417-branch radial feeder
├── models/
│ ├── pycache/
│ ├── init.py
│ └── radial_network.py # Radial network modeling and DG search space
├── objectives/
│ ├── pycache/
│ ├── init.py
│ └── obj_functions.py # Objective function with penalties
├── optimization/
│ ├── pycache/
│ ├── base.py # Abstract base class for metaheuristics
│ ├── init.py
│ ├── jaya.py # JAYA algorithm implementation
│ ├── lmo.py # LMO algorithm implementation
│ └── pso.py # Mixed-variable PSO implementation
├── power_flow/
│ ├── pycache/
│ ├── init.py
│ └── power_sum.py # Backward/Forward Sweep power flow
├── utils/
│ ├── pycache/
│ ├── init.py
│ └── statistical_analysis.py # Multiple runs and statistical analysis
├── main.py # Main execution script
├── output_JAYA.txt # Text output of experiments with JAYA
├── output_LMO.txt # Text output of experiments with LMO
├── output_PSO.txt # Text output of experiments with PSO
└── Readme.md # Project documentation
```

---

## 9. Main Files and Their Responsibilities

### `models/radial_network.py`

Responsible for the electrical and topological modeling of the network. It also defines the DG search space and converts the solution produced by the optimizer into nodal generation vectors.

### `power_flow/power_sum.py`

Executes the BFS power flow, calculates nodal voltages, branch flows, and active and reactive losses.

### `objectives/obj_functions.py`

Defines the loss minimization objective function, including penalties for voltage violation, excessive penetration, and repeated buses.

### `optimization/base.py`

Defines the common abstract interface for the optimization algorithms and provides utilities such as the convergence plot.

### `optimization/pso.py`

Implements PSO for continuous and discrete variables, including a repair strategy to ensure distinct buses.

### `optimization/jaya.py`

Implements the JAYA algorithm with discrete-variable decoding by rounding.

### `optimization/lmo.py`

Implements LMO for the DG allocation problem, using the logarithmic mean and controlled perturbation.

### `utils/statistical_analysis.py`

Executes several independent runs, organizes statistical metrics, exports results, and produces comparative visualizations.

### `main.py`

Orchestrates the complete simulation: network loading, base-case power flow calculation, search space definition, algorithm selection, statistical execution, and printing of final results.

---

## 10. User Guide

### Requirements

- Python 3.8 or higher;
- NumPy;
- Pandas;
- Matplotlib.

### Basic Setup

Open the `main.py` file and configure the main parameters:

```python
# Choose the optimizer
optimizer_name = "LMO"  # Options: "LMO", "PSO", "JAYA"

# Problem setup
n_dg = 10                          # Number of generators
penetration_limit = 0.30 * total_load_p  # Penetration limit (30%)

# Optimizer parameters
N_RUNS = 100     # Number of runs
N_POP = 100      # Population size
MAX_ITER = 1000  # Number of iterations
```

The main script executes:

1. reading of the feeder from data/Rede417barrasAdaptado.txt;
2. calculation of the base-case power flow;
3. definition of the DG search space;
4. selection of the metaheuristic algorithm;
5. execution of multiple independent runs;
6. generation of statistics, plots, and CSV files.

### 10.0 Input Data Format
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

### 10.1 Define Search Space

The `define_search_space()` method allows you to configure the decision variables.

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
In this case, the reactive power is calculated as:

$Q_{dg,k} = P_{dg,k}\tan\big(\arccos(pf)\big)$

according to the `apply_dg_from_optimizer()` routine.

### 10.2 Run the Framework
bash
```python main.py```

## References
 ### Metaheuristics
  - **LMO:** Dagal et al. (2025). Logarithmic mean optimization algorithm. *Scientific Reports*. 
  - **PSO:** Kennedy & Eberhart (1995). Particle swarm optimization. *IEEE ICNN*. 
  - **JAYA:** Rao (2016). Jaya: A simple and new optimization algorithm. *IJIEC*. 
--- 
## Authors 

Developed as part of the Master's project in Electrical Engineering (PPgEE - UFCG). 

--- 

## ⚠️ Important Notes 
  
1. **Convergence:** Does not always guarantee convergence to the global optimum. It is recommended to run multiple times with different seeds; 
2. **Execution Time:** Varies with the network size and optimizer parameters;
3. **Voltage Constraints:** Handled via penalization;
4. **DG Penetration:** Always respect local regulatory limits. 
   
--- 
# First Results

## Simulation Parameters
     
| Parameter                     |               Value |
| ----------------------------- | ------------------: |
| Number of buses               |                 418 |
| Number of branches            |                 417 |
| Total active load             |           27.360 MW |
| Total reactive load           |         13.237 Mvar |
| Base-case active power losses |            0.525 MW |
| Number of DG units            |                  10 |
| DG active power range         |    0.0 to 0.8208 MW |
| DG reactive power model       | Power factor = 0.95 |
| Population size               |                 100 |
| Iterations per run            |                1000 |
| Number of runs per optimizer  |                 100 |

## Statistical Comparison Of the Metaheuristics

| Optimizer | Mean Losses (MW) | Median Losses (MW) | Std Dev (MW) | Min (MW) | Max (MW) |  Q1 (MW) |  Q3 (MW) |
| --------- | ---------------: | -----------------: | -----------: | -------: | -------: | -------: | -------: |
| LMO       |         0.151005 |           0.152078 |     0.002609 | 0.145263 | 0.154643 | 0.148783 | 0.153038 |
| PSO       |         0.156376 |           0.152687 |     0.011137 | 0.144661 | 0.201477 | 0.146868 | 0.161899 |
| JAYA      |         0.152346 |           0.152043 |     0.002829 | 0.147449 | 0.166436 | 0.150760 | 0.153416 |

## Execution Time Comparison

| Optimizer | Mean Time (s) | Median Time (s) | Std Dev (s) |
| --------- | ------------: | --------------: | ----------: |
| LMO       |         83.88 |           80.96 |       11.98 |
| PSO       |        293.12 |          289.64 |       13.43 |
| JAYA      |        159.49 |          161.61 |       16.24 |

## Voltage Profile Comparison

| Optimizer |     Vmin (p.u.) |     Vmax (p.u.) |
| --------- | --------------: | --------------: |
| LMO       | 0.9798 ± 0.0011 | 1.0000 ± 0.0001 |
| PSO       | 0.9805 ± 0.0004 | 1.0000 ± 0.0000 |
| JAYA      | 0.9798 ± 0.0016 | 1.0000 ± 0.0000 |

## Best Solution Found by Each Optimizer

| Optimizer | Total DG Power (MW) | DG Penetration | Losses Without DG (MW) | Losses With DG (MW) | Loss Reduction (MW) | Loss Reduction (%) |
| --------- | ------------------: | -------------: | ---------------------: | ------------------: | ------------------: | -----------------: |
| LMO       |               8.208 |          30.0% |                  0.525 |               0.145 |               0.379 |             72.31% |
| PSO       |               8.207 |          30.0% |                  0.525 |               0.145 |               0.380 |             72.42% |
| JAYA      |               8.170 |          29.9% |                  0.525 |               0.147 |               0.377 |             71.89% |

## DG Allocation - JAYA

| Bus | P_DG (MW) |
| --: | --------: |
|  21 |     0.821 |
|  25 |     0.817 |
|  34 |     0.821 |
|  46 |     0.821 |
|  61 |     0.818 |
|  64 |     0.821 |
|  74 |     0.821 |
| 138 |     0.795 |
| 147 |     0.821 |
| 154 |     0.814 |

## DG Allocation - LMO

| Bus | P_DG (MW) |
| --: | --------: |
|  23 |     0.821 |
|  29 |     0.821 |
|  32 |     0.821 |
|  47 |     0.821 |
|  63 |     0.821 |
|  64 |     0.821 |
|  71 |     0.821 |
| 128 |     0.821 |
| 129 |     0.821 |
| 136 |     0.821 |

## DG Allocation - PSO

| Bus | P_DG (MW) |
| --: | --------: |
|  25 |     0.821 |
|  49 |     0.821 |
|  50 |     0.820 |
|  61 |     0.821 |
|  70 |     0.821 |
|  75 |     0.821 |
| 103 |     0.821 |
| 129 |     0.821 |
| 142 |     0.821 |
| 151 |     0.821 |

## Benchmark Functions
### 1. Ackley Function 
| Método |    Média |  Mediana | Desvio padrão | Valor mínimo | Valor máximo | Tempo médio (s) | Mediana do tempo (s) | std do tempo (s) |
| ------ | -------: | -------: | ------------: | -----------: | -----------: | --------------: | -------------------: | -------------------------: |
| LMO    | 2.958684 | 2.874047 |      0.188153 |     2.641035 |     3.603306 |            5.88 |                 4.68 |                       2.03 |
| PSO    | 5.398165 | 2.637531 |      6.203589 |     2.637531 |    20.757780 |            2.81 |                 2.80 |                       0.04 |
| JAYA   | 2.637531 | 2.637531 |      0.000000 |     2.637531 |     2.637531 |            2.09 |                 2.09 |                       0.05 |

### 2. Rastrigin Function
| Método |     Média |   Mediana | Desvio padrão | Valor mínimo | Valor máximo | Tempo médio (s) | Mediana do tempo (s) | std do tempo (s) |
| ------ | --------: | --------: | ------------: | -----------: | -----------: | --------------: | -------------------: | -------------------------: |
| LMO    | 15.880129 | 15.660704 |      4.101598 |     9.137185 |    24.028837 |            6.38 |                 5.78 |                       2.58 |
| PSO    |  5.242847 |  5.000000 |      0.532900 |     5.000000 |     7.310626 |            2.70 |                 2.67 |                       0.13 |
| JAYA   |  9.393680 |  9.609105 |      1.090051 |     6.583591 |    10.872158 |            1.94 |                 1.93 |                       0.04 |





## 12. Current Limitations

Although functional and well structured, the project still presents some limitations that are inherent to its current development stage:

- the main formulation is single-objective;
- the current objective function calls `optimize_Q=False`, meaning that reactive power is not yet directly optimized in the main experiment;
- an interactive dashboard is still required to make the framework more intuitive and visually attractive.

These points, however, also represent natural directions for future development of the framework.

--- 

**Version:** 1.2.0 

**Last Updated:** Abril 2026
