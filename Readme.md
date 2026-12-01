# Distributed Generation Siting and Sizing in Radial Distribution Networks

**A modular Python framework for mixed-variable optimization using PSO, JAYA, and Logarithmic Mean-Based Optimization (LMO).**

This repository provides a computational framework for the simultaneous **siting** (selection of installation buses) and **sizing** (determination of installed active-power capacities) of distributed generation (DG) units in radial electrical distribution networks. Candidate configurations are evaluated through a **forward–backward sweep power-flow method based on the Sum of Powers Method (MSP)**. The principal optimization objective is to **minimize total active power losses**, subject to DG capacity, penetration, and bus-voltage constraints.


The formulation and comparative methodology are described in the WCNPS 2026 paper:

> M. H. de P. Silva, B. A. de Souza, and N. S. D. Brito, **“Siting and Sizing of Distributed Generation in Distribution Systems Using Metaheuristics: A Comparative Study,”** *11th Workshop on Communication Networks and Power Systems (WCNPS)*, 2026.

---

## Contents

1. [Main capabilities](#1-main-capabilities)
2. [Optimization problem](#2-optimization-problem)
3. [Electrical model and power-flow evaluation](#3-electrical-model-and-power-flow-evaluation)
4. [Optimization algorithms](#4-optimization-algorithms)
5. [Framework architecture](#5-framework-architecture)
6. [Repository organization](#6-repository-organization)
7. [Installation and execution](#7-installation-and-execution)
8. [Example: IEEE 33-bus study configuration](#8-example-ieee-33-bus-study-configuration)
9. [Other configuration options](#9-other-configuration-options)
10. [Multiple-run analysis](#10-multiple-run-analysis)


---

## 1. Main capabilities

- **Joint DG siting and sizing:** optimize discrete installation-bus locations and continuous active-power capacities in the same decision vector.
- **Modular architecture:** reuse one electrical evaluation procedure with different optimization algorithms.
- **Three metaheuristics:** Particle Swarm Optimization (**PSO**), **JAYA**, and Logarithmic Mean-Based Optimization (**LMO**).
- **Radial power-flow solver:** evaluate bus voltages and branch losses with the MSP forward–backward sweep method.
- **Operational constraints:** account for DG capacity limits, aggregate penetration, permissible bus-voltage magnitudes, and uniqueness of installation buses.
- **Configurable DG representation:** use a prescribed power factor, zero reactive injection, or other modes exposed by the network interface, as explained below.
- **Repeated-run analysis:** assess stochastic behavior through descriptive statistics, convergence histories, execution times, CSV exports, and plots.

The framework supports multiple study configurations. However, the WCNPS 2026 experiment specifically optimized a fixed number of DG units with both bus locations and active-power capacities as decision variables, with reactive injection calculated from a fixed power factor of 0.95.

## 2. Optimization problem

### 2.1 Decision variables

For a predefined number of DG units, $N_{\mathrm{DG}}$, the mixed-variable candidate is

$$
\mathbf{x} = \begin{bmatrix}\mathbf{P}_{\mathrm{DG}}^{T} & \mathbf{z}^{T}\end{bmatrix}^{T},
$$

where

- $\mathbf{P}_{\mathrm{DG}} = [P_{\mathrm{DG},1},\ldots,P_{\mathrm{DG},N_{\mathrm{DG}}}]^T$ contains continuous DG active-power capacities;
- $\mathbf{z} = [z_1,\ldots,z_{N_{\mathrm{DG}}}]^T$ contains discrete installation-bus indices.

Each candidate specifies where the DG units are installed and how much active power each unit injects in the modeled operating condition. Bus indices must refer to admissible, distinct non-slack buses.

### 2.2 DG representation

DG units are modeled as **PQ injections**, incorporated into the nodal power balance as negative loads. At bus $i$,

$$
P_{L,i} = P_{D,i} - P_{\mathrm{DG},i},
$$

$$
Q_{L,i} = Q_{D,i} - Q_{\mathrm{DG},i},
$$

where $P_{D,i}$ and $Q_{D,i}$ are the original nodal demands and $P_{L,i}$ and $Q_{L,i}$ are the resulting net demands.

For the fixed-power-factor formulation used in the paper, reactive injection is not independently optimized. It is determined from active injection by

$$
Q_{\mathrm{DG},g} = P_{\mathrm{DG},g}\tan\!\left[\cos^{-1}(\mathrm{pf})\right].
$$

The direction/sign of reactive injection must follow the convention adopted by the network implementation.

### 2.3 Objective function

The objective function is the minimization of total active power losses:

$$
\min_{\mathbf{x}}\;P_{\mathrm{loss}}(\mathbf{x})
=\min_{\mathbf{x}}\;\sum_{\ell\in\Omega_r}\Delta P_{\ell}(\mathbf{x}),
$$

where $\Omega_r$ is the set of network branches and $\Delta P_{\ell}$ is the active loss in branch $\ell$.

Operational-limit violations are handled during the optimization using a penalized fitness function:

$$
F(\mathbf{x}) = P_{\mathrm{loss}}(\mathbf{x})
+\Phi_{\mathrm{DG}}(\mathbf{x})+\Phi_V(\mathbf{x}),
$$

where $\Phi_{\mathrm{DG}}$ and $\Phi_V$ penalize excessive DG penetration and voltage-limit violations, respectively. They are zero for feasible configurations. Candidates with repeated DG buses or non-convergent power flows are treated as infeasible and receive a penalized fitness.

### 2.4 Constraints

The principal constraints are:

 - Individual DG capacity limits

$$
P_{\mathrm{DG},g}^{\min}\le P_{\mathrm{DG},g}\le P_{\mathrm{DG},g}^{\max},
\qquad g=1,\ldots,N_{\mathrm{DG}}.
$$

 - Aggregate DG penetration limit

$$
\sum_{g=1}^{N_{\mathrm{DG}}}P_{\mathrm{DG},g}
\le p\,P_{L}^{\mathrm{tot}},
$$

where $p$ is the user-specified penetration fraction and $P_L^{\mathrm{tot}}$ is total network active demand. 

- Voltage magnitude limits

$$
V^{\min}\le V_i\le V^{\max}, \qquad i\in\Omega_b,
$$

where $\Omega_b$ is the set of monitored buses.

**Location uniqueness and power-flow feasibility**

- The same bus cannot be selected more than once for the DG units in a candidate solution.
- Only admissible installation buses are considered.
- A candidate that produces a non-convergent power flow is infeasible.

The magnitudes and implementation of penalty coefficients are defined in the objective-function code and should be checked when modifying the study configuration.

## 3. Electrical model and power-flow evaluation

### 3.1 Radial network representation

The `radialNetwork` model stores the network topology and electrical data, including branch resistance and reactance, nodal active and reactive demands, slack-bus information, and DG injections. Branches are represented through `radialBranch` objects.

The topology is organized as a radial parent–child structure, allowing the power-flow algorithm to traverse branches from downstream buses to the substation and back.

### 3.2 Sum of Powers Method (MSP)

Each candidate is evaluated using the forward–backward sweep approach implemented in `power_flow/power_sum.py`.

**Step 1 — Apply DG injections.** Decode the candidate vector, map installation indices to buses, and compute the corresponding net active and reactive demands.

**Step 2 — Backward sweep.** Accumulate active and reactive power demands and downstream branch losses toward the substation. For bus $i$,

$$
P_i=P_{L,i}+\sum_{j\in\mathcal{F}_i}(P_j+\Delta P_j),
$$

$$
Q_i=Q_{L,i}+\sum_{j\in\mathcal{F}_i}(Q_j+\Delta Q_j),
$$

where $\mathcal{F}_i$ denotes the set of immediate downstream buses.

**Step 3 — Forward sweep.** Update voltage magnitudes from the substation toward terminal buses. For the branch between an upstream bus $k$ and downstream bus $i$,

$$
V_i=\sqrt{B_i+\sqrt{B_i^2-C_i}},
$$

with

$$
B_i=\frac{V_k^2}{2}-(R_iP_i+X_iQ_i),
\qquad C_i=(R_i^2+X_i^2)(P_i^2+Q_i^2).
$$

**Step 4 — Compute branch losses.** For branch $i$,

$$
\Delta P_i=R_i\frac{P_i^2+Q_i^2}{V_i^2},
\qquad
\Delta Q_i=X_i\frac{P_i^2+Q_i^2}{V_i^2}.
$$

The sweeps are repeated until the convergence criterion is met. The WCNPS study reports a numerical tolerance of $10^{-3}$. The solver returns bus voltages and branch losses for the common objective-function evaluation.

## 4. Optimization algorithms

All three methods use the same network data, DG representation, power-flow solver, objective function, and operational constraints. Their differences are confined to the optimization/search procedures and handling of mixed decision variables.

| Algorithm | Search mechanism | Mixed-variable treatment |
|---|---|---|
| **PSO** | Particle velocity combines inertia, personal best, and swarm best | Continuous capacity updates and integer displacements for installation buses|
| **JAYA** | Moves candidates toward the current best and away from the current worst | Maintains continuous internal variables and rounds/clamps location components for evaluation |
| **LMO** | Uses logarithmic-mean combinations of population members, with increasing influence from the best solution | Maintains continuous internal variables and rounds/clamps location components for evaluation |

**PSO** uses inertia weight $w$ and cognitive/social coefficients $c_1$, $c_2$. The values reported in the paper are $w=0.7$ and $c_1=c_2=1.5$.

**JAYA** does not require algorithm-specific search-control parameters, although general settings such as population size and iteration count are still required.

**LMO** uses a stochastic exploration coefficient $\beta$, set to $\beta=1$ in the reported experiments. 

The optimizer classes are based on the common `MetaheuristicBase` abstraction, which standardizes access to candidate bounds, objective evaluation, and optimization histories.

## 5. Framework architecture

The software is organized into four functional layers:

```text
Network and problem configuration
  └── network topology, DG model, admissible buses,
      decision-variable bounds and operating constraints
                  │
                  ▼
Optimization layer: PSO / JAYA / LMO
  └── propose a mixed-variable candidate x
                  │
                  ▼
Common electrical evaluation
  ├── decode x into DG bus locations and injections
  ├── solve MSP power flow
  ├── calculate active power losses
  └── evaluate constraint penalties and return fitness
                  │
                  ▼
Multiple-run analysis
  └── store candidate solutions, convergence,
      electrical indicators, execution times and statistics
```

This separation is the central feature of the framework: **if two optimizers generate the same physical DG configuration, the electrical evaluation and fitness calculation are identical**, irrespective of which search method produced it.

The architecture therefore supports comparison across algorithms and facilitates the integration of additional optimizers without rewriting the electrical network or the power-flow implementation.

## 6. Repository organization

The following structure is based on the project files described in the original repository documentation:

```text
gd-OPF-BFS/
├── data/                          # Network input files
├── models/
│   └── radial_network.py         # Network, topology, DG search space
├── power_flow/
│   └── power_sum.py              # MSP forward–backward sweep solver
├── objectives/
│   └── obj_functions.py          # Active-loss objective and penalties
├── optimization/
│   ├── base.py                   # Shared metaheuristic interface
│   ├── pso.py                    # Mixed-variable PSO
│   ├── jaya.py                   # Mixed-variable JAYA
│   └── lmo.py                    # Mixed-variable LMO
├── utils/
│   └── statistical_analysis.py   # Repeated-run analysis and plots
└── main.py                       # Study configuration and execution
```

| Component | Responsibility |
|---|---|
| `models/radial_network.py` | Loads and represents radial feeder data, defines the search space, and maps optimizer variables to DG injections |
| `power_flow/power_sum.py` | Computes branch flows, voltages, and network losses using MSP |
| `objectives/obj_functions.py` | Implements `LossMinimizationObjective` and constraint penalties |
| `optimization/base.py` | Defines the shared metaheuristic abstraction |
| `optimization/{pso,jaya,lmo}.py` | Implements the three search methods |
| `utils/statistical_analysis.py` | Manages multiple runs, descriptive statistics, convergence plots, boxplots, and exports |
| `main.py` | Coordinates data loading, problem configuration, algorithm selection, and execution |

 To reproduce the paper's experimental setup, load an IEEE 33-bus dataset with the same branch and nodal-demand data as the cited benchmark and ensure the feeder path in `main.py` points to that file.

## 7. Installation and execution

### Requirements

- Python 3.8 or later (as specified in the original project documentation)
- NumPy
- pandas
- Matplotlib

Clone the repository and install the listed dependencies:

```bash
git clone https://github.com/mheloisa/gd-OPF-BFS.git
cd gd-OPF-BFS
python -m pip install numpy pandas matplotlib
```

The project is configured through `main.py`:

```bash
python main.py
```

Before running, verify the input-feeder path, optimization mode, DG constraints, and the algorithm configuration. Depending on the repository version, additional imports or environment requirements may be necessary.

### Expected feeder-data format

The original README describes a plain-text feeder file with a comment header, base voltage, and one row per branch, containing the sending and receiving buses, branch impedance, and demand at the receiving bus. A minimal illustrative format is:

```text
# Radial feeder example (illustrative data, NOT the IEEE 33-bus benchmark)
12.66
# from_bus to_bus R(ohm) X(ohm) P_load(MW) Q_load(Mvar)
0  1  0.10  0.10  0.100  0.060
1  2  0.20  0.15  0.090  0.040
2  3  0.25  0.12  0.120  0.080
```

Confirm the exact parsing convention and units in the network loader before preparing a new dataset. In particular, internal bus numbering may differ from the physical bus labels used in the paper.

## 8. Example: IEEE 33-bus study configuration

The following illustrates how to configure the WCNPS 2026 study, without reporting its optimization results.

### 8.1 Study assumptions

| Parameter | Example value |
|---|---:|
| Test system | IEEE 33-bus radial distribution network |
| Number of branches | 32 |
| Nominal line voltage | 12.66 kV |
| Total active demand | 3.715 MW |
| Total reactive demand | 2.300 Mvar |
| DG units | 5 |
| Maximum aggregate DG penetration | 35% of total active demand |
| Maximum aggregate DG capacity | 1.30025 MW |
| Individual DG upper limit | 0.26005 MW per unit |
| DG power factor | 0.95 (fixed) |
| Permissible voltage range | 0.95–1.05 p.u. |
| Population size | 100 |
| Maximum iterations | 1,000 |
| Independent runs per algorithm | 100 |

The capacity limits follow the experimental choice

$$
P_{\mathrm{DG}}^{\mathrm{tot,max}}=0.35\times3.715=1.30025\;\mathrm{MW},
$$

$$
P_{\mathrm{DG},g}^{\max}=\frac{1.30025}{5}=0.26005\;\mathrm{MW}.
$$

In this particular benchmark, the five identical individual upper bounds sum to the aggregate cap. This is an experimental modeling choice, not a requirement of the general mathematical formulation. Other investigations may use independent bounds for different units while maintaining the aggregate constraint.

### 8.2 Configure the search space

Once an IEEE 33-bus network has been loaded as `feeder`, a search-space configuration consistent with the paper is:

```python
# Configuration excerpt for main.py (not a standalone script).
n_dg = 5
penetration_limit = 0.35 * total_load_p

feeder.define_search_space(
    candidate_buses=None,
    P_min = 0.0,
    P_max = penetration_limit/n_dg,
    n_dg=n_dg,
    decision="pos_P",
    position_mode="free",
    q_mode="pf",
    pf=0.95,
    verbose=True
)
```

### 8.3 Select an optimizer and protocol

In the relevant configuration section of `main.py`, choose the algorithm and repeated-run settings:

```python
# Example study settings; adapt variable names to the local main.py.
optimizer_name = "JAYA"    # Alternatives: "PSO", "LMO"
N_POP = 100
MAX_ITER = 1000
N_RUNS = 100

```

The fragments above illustrate documented configuration options; they do not claim to be a complete, directly executable `main.py`. The exact constructor calls for the optimizers and objective function should be retained from the repository's current source code.

### 8.4 Execution workflow

1. Load and validate the IEEE 33-bus radial feeder data.
2. Evaluate the network without DG to establish the reference operating condition.
3. Set DG placement/capacity decision variables and electrical constraints.
4. Select PSO, JAYA, or LMO, preserving a common experimental protocol.
5. For each optimization candidate, apply DG injections, solve MSP, and compute the penalized fitness.
6. Repeat the stochastic optimization independently for the specified number of runs.
7. Inspect feasibility, resulting bus locations and sizes, final losses, voltage profiles, convergence histories, and computational effort.

### 8.5 Example interpretation of a candidate solution

With five DG units, a candidate may be represented as

$$
\mathbf{x} = [\,P_{\mathrm{DG},1},\ldots,P_{\mathrm{DG},5},
 z_1,\ldots,z_5\,]^T.
$$

The first five entries specify individual active-power injections in MW; the remaining entries identify five distinct admissible connection buses. The electrical evaluator then:

- converts each active DG injection to reactive injection using the specified power factor;
- subtracts DG injections from nodal demands;
- runs the MSP power flow;
- computes total branch active losses and checks voltage limits;
- returns the corresponding fitness to the optimizer.


## 9. Other configuration options


### Decision variables

| `decision` | Meaning | Variables optimized |
|---|---|---|
| `"pos_P"` | Joint siting and sizing | Installation buses and active DG capacities |
| `"P"` | Fixed DG locations | Active DG capacities only |

### Candidate-bus selection

| `position_mode` | Meaning |
|---|---|
| `"free"` | Eligible non-slack buses are candidates |
| `"fixed"` | Search is restricted to `candidate_buses` |

### Reactive-power treatment

| `q_mode` | Interpretation | Relation to the WCNPS paper |
|---|---|---|
| `"pf"` | Calculate reactive injection from fixed power factor | **Used**, with `pf=0.95` |
| `"zero"` | Set DG reactive injection to zero | Alternative study option |
| `"limits"` | Expose a reactive-power search range through `Q_min` and `Q_max` | **Not evaluated** in the published formulation; verify integration with the objective and optimizer before using |

For example, to optimize only active DG sizes at three predetermined buses, the documented interface uses:

```python
feeder.define_search_space(
    candidate_buses=[5, 14, 30],  # Illustrative bus identifiers
    P_min=0.0,
    P_max=0.5,
    n_dg=3,
    decision="P",
    q_mode="zero",
    verbose=True,
)
```

This is a different study formulation from simultaneous siting and sizing, and its individual and aggregate capacity limits should be selected independently.

## 10. Multiple-run analysis

Because PSO, JAYA, and LMO are stochastic population-based methods, a single optimization run is not sufficient to characterize algorithm behavior. The `MultipleRunAnalysis` class in `utils/statistical_analysis.py` supports repeated experiments and records quantities such as:

- final objective/fitness and best candidate solution;
- active power losses and DG capacity allocation;
- bus-voltage magnitudes and feasibility indicators;
- convergence history and computational time.

The associated analysis can calculate descriptive indicators such as mean, median, standard deviation, minimum, maximum, and quartiles. It also supports CSV export and visual comparisons including boxplots and convergence curves.

For meaningful comparisons, check whether a stored fitness value includes constraint penalties. Penalized fitness is not interchangeable with physical active power losses, particularly for infeasible candidates.


### Authors

**Maria Heloisa de P. Silva**, **Benemar A. de Souza**, and **Núbia S. D. Brito**  
Department of Electrical Engineering, Federal University of Campina Grande (UFCG), Brazil.

This framework was developed in the context of academic research in electrical power distribution systems and optimization.
