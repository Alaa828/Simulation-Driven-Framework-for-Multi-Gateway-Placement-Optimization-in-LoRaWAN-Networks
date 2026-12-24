
import os
import re
import csv
import json
import subprocess
import random
import math
import time
import sys
from math import cos, sin, pi, sqrt


# ============================================================
# 1. PATHS AND COMMAND-LINE ARGUMENTS
#
# Usage:
# python SA.py seed output_folder W_SP W_COVERAGE W_COST
# ============================================================

DEBUG = True


def dbg(msg):
    if DEBUG:
        print(msg, flush=True)


SIM_DIR = (
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows"
    r"\omnetpp-5.2\samples\LoRaSimFINAL"
)

EXE_PATH = os.path.join(SIM_DIR, "LoRaSimFinal.exe")
INI_PATH = os.path.join(SIM_DIR, "omnetpp_run.ini")
CONFIG_NAME = "LoRaSim-MinimalTopology"
HOSTS_FILE = os.path.join(SIM_DIR, "hosts_positions.txt")


# Receive parameters from the main Optimizer.
RNG_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 12345

OUTPUT_DIR = (
    sys.argv[2]
    if len(sys.argv) > 2
    else r"D:\Alaa\Results\SA_UniformCostAware"
)

W_SP = float(sys.argv[3]) if len(sys.argv) > 3 else 1 / 3
W_COVERAGE = float(sys.argv[4]) if len(sys.argv) > 4 else 1 / 3
W_COST = float(sys.argv[5]) if len(sys.argv) > 5 else 1 / 3

if min(W_SP, W_COVERAGE, W_COST) < 0:
    raise ValueError("Fitness weights cannot be negative.")

if W_SP + W_COVERAGE + W_COST <= 0:
    raise ValueError("At least one fitness weight must be positive.")

os.makedirs(OUTPUT_DIR, exist_ok=True)

rand = random.Random(RNG_SEED)


# ============================================================
# 2. WEIGHT CONFIGURATION
# ============================================================

def get_weight_label():

    configurations = {
        "Balanced": (1 / 3, 1 / 3, 1 / 3),
        "Optimization_Performance": (0.6, 0.2, 0.2),
        "Computational_Oriented": (0.2, 0.4, 0.4)
    }

    weights = (W_SP, W_COVERAGE, W_COST)

    for label, expected in configurations.items():

        if all(
            abs(a - b) < 1e-6
            for a, b in zip(weights, expected)
        ):
            return label

    return "Custom_Weights"


WEIGHT_LABEL = get_weight_label()
RUN_ID = f"seed_{RNG_SEED}_{WEIGHT_LABEL}"


# ============================================================
# 3. OMNeT++ ENVIRONMENT
# ============================================================

env = os.environ.copy()

env["PATH"] = (
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows"
    r"\omnetpp-5.2\lib;"
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows"
    r"\omnetpp-5.2\bin;"
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows"
    r"\omnetpp-5.2\tools\win64\mingw64\bin;"
    + env.get("PATH", "")
)

os.chdir(SIM_DIR)


# ============================================================
# 4. OPTIMIZATION PARAMETERS
# ============================================================

AREA_RADIUS = 6333.83
AREA_RADIUS_SQUARED = AREA_RADIUS ** 2

MIN_SERVERS = 3
MAX_SERVERS = 5

MIN_COVERAGE = 0.85

INITIAL_T = 1.0
FINAL_T = 0.001
ALPHA = 0.6166

ITER_PER_T = 15
INITIAL_CANDIDATES = 15

PERTURBATION_SCALE = 0.05
GATEWAY_COUNT_MUTATION_RATE = 0.20

EARLY_STOP_LEVELS = 5
IMPROVEMENT_THRESHOLD = 0.005


# ============================================================
# 5. FLOP COUNTER
# ============================================================

class FLOPCounter:

    def __init__(self):

        self.total = 0

        self.initialization_flops = 0
        self.coverage_flops = 0
        self.perturbation_flops = 0
        self.fitness_flops = 0
        self.acceptance_flops = 0
        self.bookkeeping_flops = 0

        self.distance_evaluations = 0
        self.perturbation_events = 0
        self.boundary_corrections = 0
        self.gateway_count_mutations = 0

        self.valid_evaluations = 0
        self.invalid_evaluations = 0
        self.fitness_evaluations = 0
        self.acceptance_evaluations = 0
        self.termination_checks = 0

    def add_initialization(self, n):
        self.total += n
        self.initialization_flops += n

    def add_coverage(self, n):
        self.total += n
        self.coverage_flops += n

    def add_perturbation(self, n):
        self.total += n
        self.perturbation_flops += n

    def add_fitness(self, n):
        self.total += n
        self.fitness_flops += n

    def add_acceptance(self, n):
        self.total += n
        self.acceptance_flops += n

    def add_bookkeeping(self, n):
        self.total += n
        self.bookkeeping_flops += n

    def report(self):

        print("\n" + "=" * 60)
        print("SA FLOP BREAKDOWN")
        print("=" * 60)

        print(f"Initialization FLOPs : {self.initialization_flops}")
        print(f"Coverage FLOPs       : {self.coverage_flops}")
        print(f"Perturbation FLOPs   : {self.perturbation_flops}")
        print(f"Fitness FLOPs        : {self.fitness_flops}")
        print(f"Acceptance FLOPs     : {self.acceptance_flops}")
        print(f"Bookkeeping FLOPs    : {self.bookkeeping_flops}")

        print("-" * 60)
        print(f"TOTAL FLOPs          : {self.total}")
        print("=" * 60)


# ============================================================
# 6. FITNESS FUNCTION
#
# Fitness = W_SP * SP
#         + W_COVERAGE * Coverage
#         + W_COST * CostScore
#
# CostScore:
# 3 gateways = 1.0
# 4 gateways = 0.5
# 5 gateways = 0.0
# ============================================================

def calculate_cost_score(num_servers, flops):

    cost_score = (
        (MAX_SERVERS - num_servers)
        / (MAX_SERVERS - MIN_SERVERS)
    )

    flops.add_fitness(2)

    return cost_score


def calculate_fitness(sp, coverage, num_servers, flops):

    cost_score = calculate_cost_score(
        num_servers,
        flops
    )

    fitness = (
        W_SP * sp
        + W_COVERAGE * coverage
        + W_COST * cost_score
    )

    flops.add_fitness(5)
    flops.fitness_evaluations += 1

    return fitness, cost_score


# ============================================================
# 7. RANDOM POINT INITIALIZATION
# ============================================================

def sample_point_in_circle(rng, radius, flops):

    r = radius * sqrt(rng.random())
    theta = rng.uniform(0, 2 * pi)

    x = r * cos(theta)
    y = r * sin(theta)

    flops.add_initialization(3)

    return x, y


def random_candidate(num_servers, flops):

    return [
        sample_point_in_circle(
            rand,
            AREA_RADIUS,
            flops
        )
        for _ in range(num_servers)
    ]


# ============================================================
# 8. LOAD HOST POSITIONS
# ============================================================

def load_all_hosts(path):

    hosts = {}

    with open(path, "r") as f:

        for line in f:

            if not line.startswith("host["):
                continue

            idx = int(
                line.split("host[")[1].split("]")[0]
            )

            parts = line.split()

            x = float(parts[1].split("=")[1])
            y = float(parts[2].split("=")[1])

            hosts[idx] = (x, y)

    return [
        hosts[i]
        for i in sorted(hosts.keys())
    ]


HOST_POINTS = load_all_hosts(HOSTS_FILE)

print("Loaded hosts:", len(HOST_POINTS), flush=True)


# ============================================================
# 9. COVERAGE CALCULATION
# ============================================================

def covers_point(candidate, px, py, flops):

    for sx, sy in candidate:

        dx = sx - px
        dy = sy - py

        distance_squared = dx * dx + dy * dy

        flops.add_coverage(5)
        flops.distance_evaluations += 1

        if distance_squared <= AREA_RADIUS_SQUARED:
            return True

    return False


def calculate_coverage(candidate, hosts, flops):

    covered_hosts = 0
    total_hosts = len(hosts)

    if total_hosts == 0:
        return 0.0

    for hx, hy in hosts:

        if covers_point(candidate, hx, hy, flops):
            covered_hosts += 1

    flops.add_coverage(1)

    return covered_hosts / total_hosts


# ============================================================
# 10. SA PERTURBATION
#
# Coordinates are perturbed.
# Gateway count can change between 3 and 5.
# ============================================================

def perturb_candidate(candidate, flops):

    new_candidate = []

    for x, y in candidate:

        dx = rand.gauss(
            0,
            AREA_RADIUS * PERTURBATION_SCALE
        )

        dy = rand.gauss(
            0,
            AREA_RADIUS * PERTURBATION_SCALE
        )

        nx = x + dx
        ny = y + dy

        d2 = nx * nx + ny * ny

        flops.add_perturbation(5)
        flops.perturbation_events += 1

        if d2 > AREA_RADIUS_SQUARED:

            factor = AREA_RADIUS / sqrt(d2)

            nx *= factor
            ny *= factor

            flops.add_perturbation(3)
            flops.boundary_corrections += 1

        new_candidate.append((nx, ny))

    if rand.random() < GATEWAY_COUNT_MUTATION_RATE:

        if len(new_candidate) == MIN_SERVERS:

            new_candidate.append(
                sample_point_in_circle(
                    rand,
                    AREA_RADIUS,
                    flops
                )
            )

        elif len(new_candidate) == MAX_SERVERS:

            remove_index = rand.randrange(
                len(new_candidate)
            )

            new_candidate.pop(remove_index)

        else:

            if rand.random() < 0.5:

                new_candidate.append(
                    sample_point_in_circle(
                        rand,
                        AREA_RADIUS,
                        flops
                    )
                )

            else:

                remove_index = rand.randrange(
                    len(new_candidate)
                )

                new_candidate.pop(remove_index)

        flops.gateway_count_mutations += 1

    return new_candidate


# ============================================================
# 11. OMNeT++ CONFIGURATION
# ============================================================

def write_ini_with_candidate(candidate, ini_template, tmp_path):

    with open(
        ini_template,
        "r",
        encoding="utf-8"
    ) as f:

        ini_text = f.read()

    ini_text = re.sub(
        r"# --- gateway placement "
        r"\(auto-generated by "
        r"(?:GA|ACOR|PSO|SA)\) ---"
        r".*?"
        r"# --------------------------------------------",
        "",
        ini_text,
        flags=re.DOTALL
    )

    block = (
        "# --- gateway placement "
        "(auto-generated by SA) ---\n"
    )

    block += f"LoRa.numServers = {len(candidate)}\n"

    for i, (x, y) in enumerate(candidate):

        block += f"LoRa.server[{i}].x = {x}m\n"
        block += f"LoRa.server[{i}].y = {y}m\n"

    block += "# --------------------------------------------\n"

    ini_text = ini_text.rstrip() + "\n\n" + block

    with open(
        tmp_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(ini_text)


# ============================================================
# 12. RUN OMNeT++
# ============================================================

def run_omnet_with_ini(tmp_path):

    cmd = [
        EXE_PATH,
        "-u",
        "Cmdenv",
        "-f",
        tmp_path,
        "-c",
        CONFIG_NAME
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=SIM_DIR
    )

    out, err = proc.communicate()

    return proc.returncode, out, err


# ============================================================
# 13. EVALUATED CANDIDATE ARCHIVE
# ============================================================

ALL_EVALUATED_CANDIDATES = []


def save_evaluated_candidate(candidate, result):

    ALL_EVALUATED_CANDIDATES.append({

        "Algorithm": "SA",
        "Seed": RNG_SEED,
        "WeightConfiguration": WEIGHT_LABEL,

        "NumServers": len(candidate),

        "SP": result["sp"],
        "Coverage": result["coverage"],
        "CostScore": result["cost_score"],
        "Fitness": result["fit"],

        "SR": result["sr"],

        "GatewayPositions": json.dumps(candidate),

        "PacketCollisions": result["packet_collisions"],
        "UncoveredHosts": result["uncovered_hosts"]
    })


# ============================================================
# 14. CANDIDATE EVALUATION
# ============================================================

def evaluate_candidate(candidate, hosts, flops):

    coverage = calculate_coverage(
        candidate,
        hosts,
        flops
    )

    # Reject candidates below the coverage threshold.
    if coverage < MIN_COVERAGE:

        flops.invalid_evaluations += 1
        return None

    tmp_ini = os.path.join(
        SIM_DIR,
        "SA_run.ini"
    )

    write_ini_with_candidate(
        candidate,
        INI_PATH,
        tmp_ini
    )

    code, out, err = run_omnet_with_ini(tmp_ini)

    if code != 0:

        flops.invalid_evaluations += 1

        dbg(f"OMNeT++ failed with return code {code}")
        dbg(err[-1000:] if err else "")

        return None

    # Extract SR.
    sr_vals = [
        float(x)
        for x in re.findall(
            r"totalSuccessRate\s*=\s*"
            r"([0-9eE\+\-\.]+)",
            out
        )
    ]

    # Extract SP.
    sp_vals = [
        float(x)
        for x in re.findall(
            r"totalSuccessProb\s*=\s*"
            r"([0-9eE\+\-\.]+)",
            out
        )
    ]

    if not sp_vals:

        flops.invalid_evaluations += 1
        return None

    if not all(math.isfinite(x) for x in sp_vals):

        flops.invalid_evaluations += 1
        return None

    # Average SP.
    sp_sum = sum(sp_vals)

    sp_additions = max(0, len(sp_vals) - 1)

    sp = sp_sum / len(sp_vals)

    flops.add_fitness(sp_additions + 1)

    # Average SR.
    sr = (
        sum(sr_vals) / len(sr_vals)
        if sr_vals
        else 0.0
    )

    # Weighted fitness.
    fitness, cost_score = calculate_fitness(
        sp,
        coverage,
        len(candidate),
        flops
    )

    # SF distribution.
    sf_counts = {}

    sf_pattern = re.compile(
        r"Server\[(\d+)\]: "
        r"Number of connected hosts at SF"
        r"(7|8|9|10|11|12)\s*=\s*(\d+)"
    )

    for match in sf_pattern.finditer(out):

        server_id = int(match.group(1))
        sf = int(match.group(2))
        count = int(match.group(3))

        sf_counts.setdefault(server_id, {})
        sf_counts[server_id][sf] = count

    # Gateway load.
    gateway_hosts = {}

    gateway_pattern = re.compile(
        r"Server\[(\d+)\]: "
        r"Number of connected hosts\s*=\s*(\d+)"
    )

    for match in gateway_pattern.finditer(out):

        gateway_hosts[int(match.group(1))] = int(
            match.group(2)
        )

    # Uncovered hosts.
    uncovered_match = re.search(
        r"Number of hosts not covered "
        r"by any server:\s*(\d+)",
        out
    )

    uncovered_hosts = (
        int(uncovered_match.group(1))
        if uncovered_match
        else None
    )

    # Packet collisions.
    collision_patterns = [
        r"totalCollisionCounter\s*=\s*(\d+)",
        r"totalCollisionCount\s*=\s*(\d+)",
        r"collisionCounter\s*=\s*(\d+)",
        r"collisionCount\s*=\s*(\d+)",
        r"totalCollisions\s*=\s*(\d+)"
    ]

    packet_collisions = None

    for pattern in collision_patterns:

        match = re.search(
            pattern,
            out,
            re.IGNORECASE
        )

        if match:

            packet_collisions = int(match.group(1))
            break

    result = {

        "sr": sr,
        "sp": sp,
        "coverage": coverage,

        "cost_score": cost_score,
        "fit": fitness,

        "sf_counts": sf_counts,
        "gateway_hosts": gateway_hosts,

        "uncovered_hosts": uncovered_hosts,
        "packet_collisions": packet_collisions
    }

    flops.valid_evaluations += 1

    save_evaluated_candidate(
        candidate,
        result
    )

    return result


# ============================================================
# 15. SA ACCEPTANCE
# ============================================================

def calculate_acceptance(
    new_fit,
    current_fit,
    temperature,
    flops
):

    delta = new_fit - current_fit

    exponent = delta / temperature

    probability = math.exp(
        min(0.0, exponent)
    )

    random_value = rand.random()

    accepted = (
        delta >= 0
        or random_value < probability
    )

    flops.add_acceptance(2)
    flops.acceptance_evaluations += 1

    return accepted, delta


# ============================================================
# 16. UPDATE BEST SOLUTION
# ============================================================

def update_best(new, result, best, best_result):

    if (
        best_result is None
        or result["fit"] > best_result["fit"]
    ):

        return list(new), result, True

    return best, best_result, False


# ============================================================
# 17. PARETO DOMINANCE
#
# Maximize SP
# Maximize coverage
# Minimize gateway count
# ============================================================

def dominates(a, b):

    no_worse = (
        a["SP"] >= b["SP"]
        and a["Coverage"] >= b["Coverage"]
        and a["NumServers"] <= b["NumServers"]
    )

    strictly_better = (
        a["SP"] > b["SP"]
        or a["Coverage"] > b["Coverage"]
        or a["NumServers"] < b["NumServers"]
    )

    return no_worse and strictly_better


def extract_non_dominated_solutions(candidates):

    pareto = []

    for candidate in candidates:

        dominated = False

        for other in candidates:

            if other is candidate:
                continue

            if dominates(other, candidate):

                dominated = True
                break

        if not dominated:
            pareto.append(candidate)

    return pareto


# ============================================================
# 18. CSV HELPERS
# ============================================================

def save_csv(path, rows, fieldnames=None):

    if not rows and not fieldnames:
        return

    if fieldnames is None:
        fieldnames = list(rows[0].keys())

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 19. SAVE EVALUATED CANDIDATES AND PARETO ARCHIVES
# ============================================================

def save_archives():

    all_path = os.path.join(
        OUTPUT_DIR,
        "SA_all_evaluated_candidates.csv"
    )

    pareto_path = os.path.join(
        OUTPUT_DIR,
        f"SA_seed_{RNG_SEED}_{WEIGHT_LABEL}_Pareto.csv"
    )

    combined_pareto_path = os.path.join(
        OUTPUT_DIR,
        "SA_combined_non_dominated_solutions.csv"
    )

    candidate_fields = [
        "Algorithm",
        "Seed",
        "WeightConfiguration",
        "NumServers",
        "SP",
        "Coverage",
        "CostScore",
        "Fitness",
        "SR",
        "GatewayPositions",
        "PacketCollisions",
        "UncoveredHosts"
    ]

    save_csv(
        all_path,
        ALL_EVALUATED_CANDIDATES,
        candidate_fields
    )

    pareto = extract_non_dominated_solutions(
        ALL_EVALUATED_CANDIDATES
    )

    save_csv(
        pareto_path,
        pareto,
        candidate_fields
    )

    save_csv(
        combined_pareto_path,
        pareto,
        candidate_fields
    )

    print(
        f"\nSaved evaluated candidates: "
        f"{len(ALL_EVALUATED_CANDIDATES)}"
    )

    print(f"Non-dominated solutions: {len(pareto)}")

    return pareto


# ============================================================
# 20. PER-RUN SUMMARY CSV
#
# Same summary structure as GA and PSO.
# One row per Seed + Configuration.
# ============================================================

SUMMARY_FIELDS = [

    "Algorithm",
    "Seed",
    "Configuration",

    "W_SP",
    "W_COVERAGE",
    "W_COST",

    "Best_SP",
    "Best_SR",
    "Best_Coverage",

    "Gateway_Count",
    "Cost_Score",
    "Weighted_Fitness",

    "Runtime_s",
    "FLOPs",

    "Valid_Evaluations",
    "Invalid_Evaluations",

    "Pareto_Solutions"
]


def save_run_summary(
    best_result,
    best_candidate,
    elapsed_total,
    flops,
    pareto_count
):

    summary_path = os.path.join(
        OUTPUT_DIR,
        "SA_Run_Summary.csv"
    )

    if best_result is not None:

        best_sp = best_result["sp"]
        best_sr = best_result["sr"]
        best_coverage = best_result["coverage"]
        gateway_count = len(best_candidate)
        cost_score = best_result["cost_score"]
        weighted_fitness = best_result["fit"]

    else:

        best_sp = ""
        best_sr = ""
        best_coverage = ""
        gateway_count = ""
        cost_score = ""
        weighted_fitness = ""

    new_row = {

        "Algorithm": "SA",
        "Seed": RNG_SEED,
        "Configuration": WEIGHT_LABEL,

        "W_SP": W_SP,
        "W_COVERAGE": W_COVERAGE,
        "W_COST": W_COST,

        "Best_SP": best_sp,
        "Best_SR": best_sr,
        "Best_Coverage": best_coverage,

        "Gateway_Count": gateway_count,
        "Cost_Score": cost_score,
        "Weighted_Fitness": weighted_fitness,

        "Runtime_s": round(elapsed_total, 4),
        "FLOPs": flops.total,

        "Valid_Evaluations": flops.valid_evaluations,
        "Invalid_Evaluations": flops.invalid_evaluations,

        "Pareto_Solutions": pareto_count
    }

    existing_rows = []

    if os.path.exists(summary_path):

        with open(
            summary_path,
            "r",
            newline="",
            encoding="utf-8"
        ) as f:

            reader = csv.DictReader(f)
            existing_rows = list(reader)

    # Replace an existing row with the same seed and configuration.
    updated_rows = []

    for row in existing_rows:

        same_run = (
            str(row.get("Seed", "")) == str(RNG_SEED)
            and row.get("Configuration", "") == WEIGHT_LABEL
        )

        if not same_run:
            updated_rows.append(row)

    updated_rows.append(new_row)

    save_csv(
        summary_path,
        updated_rows,
        SUMMARY_FIELDS
    )

    print(f"Per-run summary saved: {summary_path}")


# ============================================================
# 21. MAIN SA RUN
# ============================================================

def run_sa():

    start_time_total = time.time()

    flops = FLOPCounter()

    print("\n" + "=" * 70)
    print("STARTING SA")
    print(f"Seed: {RNG_SEED}")

    print(
        f"Weights: SP={W_SP}, "
        f"Coverage={W_COVERAGE}, Cost={W_COST}"
    )

    print(f"Weight configuration: {WEIGHT_LABEL}")
    print(f"Gateway range: {MIN_SERVERS}–{MAX_SERVERS}")
    print("=" * 70)

    evaluated = []

    # ========================================================
    # INITIALIZATION
    # ========================================================

    for i in range(INITIAL_CANDIDATES):

        num_servers = rand.randint(
            MIN_SERVERS,
            MAX_SERVERS
        )

        candidate = random_candidate(
            num_servers,
            flops
        )

        result = evaluate_candidate(
            candidate,
            HOST_POINTS,
            flops
        )

        if result is not None:
            evaluated.append((candidate, result))

        print(
            f"Initial candidate {i + 1}/"
            f"{INITIAL_CANDIDATES}: "
            f"{'Valid' if result is not None else 'Invalid'}",
            flush=True
        )

    # ========================================================
    # INITIAL SOLUTION
    # ========================================================

    best = None
    best_result = None

    convergence_invalid = []
    convergence_average_fitness = []
    convergence_best_fitness = []

    output_file = os.path.join(
        OUTPUT_DIR,
        f"SA_seed_{RNG_SEED}_{WEIGHT_LABEL}.txt"
    )

    # ========================================================
    # NO VALID INITIAL SOLUTION
    # ========================================================

    if not evaluated:

        print(
            "\nNo valid initial solution was found. "
            "SA cannot proceed.",
            flush=True
        )

        elapsed_total = time.time() - start_time_total

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as f:

            f.write("SIMULATED ANNEALING RUN\n")
            f.write("Algorithm: SA\n")
            f.write(f"Random Seed: {RNG_SEED}\n")
            f.write(f"Weight Configuration: {WEIGHT_LABEL}\n")
            f.write(f"W_SP: {W_SP}\n")
            f.write(f"W_COVERAGE: {W_COVERAGE}\n")
            f.write(f"W_COST: {W_COST}\n")
            f.write("No valid initial solution was found.\n")
            f.write(f"Total Time for SA: {elapsed_total:.2f}s\n")
            f.write(f"TOTAL SA FLOPs: {flops.total}\n")

        pareto = save_archives()

        save_run_summary(
            None,
            None,
            elapsed_total,
            flops,
            len(pareto)
        )

        return

    current, current_result = max(
        evaluated,
        key=lambda item: item[1]["fit"]
    )

    best = list(current)
    best_result = current_result

    best_fit_so_far = best_result["fit"]

    # ========================================================
    # DETAILED OUTPUT FILE
    # ========================================================

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("============================================\n")
        f.write("SIMULATED ANNEALING RUN\n")
        f.write("============================================\n")

        f.write("Algorithm: SA\n")
        f.write(f"Random Seed: {RNG_SEED}\n")

        f.write(f"Minimum Servers: {MIN_SERVERS}\n")
        f.write(f"Maximum Servers: {MAX_SERVERS}\n")
        f.write(f"Minimum Coverage: {MIN_COVERAGE:.2f}\n")

        f.write(f"W_SP: {W_SP}\n")
        f.write(f"W_COVERAGE: {W_COVERAGE}\n")
        f.write(f"W_COST: {W_COST}\n")

        f.write(f"Weight Configuration: {WEIGHT_LABEL}\n")

        f.write(
            "Fitness Function: "
            "W_SP*SP + W_COVERAGE*Coverage + W_COST*CostScore\n"
        )

        f.write(
            "CostScore = (MAX_SERVERS - K) / "
            "(MAX_SERVERS - MIN_SERVERS)\n"
        )

        f.write(f"Initial Temperature: {INITIAL_T}\n")
        f.write(f"Final Temperature: {FINAL_T}\n")
        f.write(f"Cooling Factor: {ALPHA}\n")
        f.write(f"Iterations per Temperature: {ITER_PER_T}\n")

        f.write(
            f"Gateway Count Mutation Probability: "
            f"{GATEWAY_COUNT_MUTATION_RATE}\n"
        )

        f.write(f"Start Time: {time.ctime()}\n\n")

        # ====================================================
        # TEMPERATURE LOOP
        # ====================================================

        T = INITIAL_T
        generation = 0
        no_improve_count = 0

        while T > FINAL_T:

            generation += 1
            start_time_level = time.time()

            f.write(
                f"\n===== Generation {generation} =====\n"
            )

            f.write(f"Temperature: {T:.6f}\n")

            best_fit_before_level = best_fit_so_far

            level_fitness_values = []
            invalid_count = 0

            # =================================================
            # INNER SA ITERATIONS
            # =================================================

            for inner_iter in range(ITER_PER_T):

                start_time_cand = time.time()

                # Generate neighboring solution.
                new = perturb_candidate(
                    current,
                    flops
                )

                candidate_flops_before = flops.total

                # Evaluate neighboring solution.
                result = evaluate_candidate(
                    new,
                    HOST_POINTS,
                    flops
                )

                elapsed_cand = time.time() - start_time_cand

                candidate_flops = (
                    flops.total - candidate_flops_before
                )

                accepted = False
                delta = None

                # =================================================
                # VALID SOLUTION
                # =================================================

                if result is not None:

                    level_fitness_values.append(
                        result["fit"]
                    )

                    accepted, delta = calculate_acceptance(
                        result["fit"],
                        current_result["fit"],
                        T,
                        flops
                    )

                    if accepted:

                        current = new
                        current_result = result

                    best, best_result, improved = update_best(
                        new,
                        result,
                        best,
                        best_result
                    )

                    if improved:
                        best_fit_so_far = best_result["fit"]

                # =================================================
                # INVALID SOLUTION
                # =================================================

                else:

                    invalid_count += 1

                # =================================================
                # SCENARIO OUTPUT
                # =================================================

                f.write(
                    f"\nScenario {inner_iter + 1}:\n"
                )

                f.write(
                    f"  Number of gateways: {len(new)}\n"
                )

                for j, (sx, sy) in enumerate(new):

                    f.write(
                        f"  Server {j + 1}: "
                        f"({sx:.4f}, {sy:.4f})\n"
                    )

                if result is not None:

                    f.write(
                        f"  SR={result['sr']:.6f}, "
                        f"SP={result['sp']:.6f}, "
                        f"C={result['coverage']:.6f}, "
                        f"CostScore={result['cost_score']:.6f}, "
                        f"Fit={result['fit']:.6f}\n"
                    )

                    # SF distribution.
                    f.write("  SF distribution by gateway:\n")

                    for server_id in range(len(new)):

                        sf_data = result["sf_counts"].get(
                            server_id,
                            {}
                        )

                        sf_values = [
                            f"SF{sf}={sf_data.get(sf, 0)}"
                            for sf in range(7, 13)
                        ]

                        f.write(
                            f"    Server[{server_id}]: "
                            + ", ".join(sf_values)
                            + "\n"
                        )

                    # Gateway load.
                    f.write("  Gateway connected hosts:\n")

                    for server_id in range(len(new)):

                        count = result["gateway_hosts"].get(
                            server_id,
                            0
                        )

                        f.write(
                            f"    Server[{server_id}]: {count}\n"
                        )

                    if result["packet_collisions"] is not None:

                        f.write(
                            f"  Packet collisions: "
                            f"{result['packet_collisions']}\n"
                        )

                    if result["uncovered_hosts"] is not None:

                        f.write(
                            f"  Uncovered hosts: "
                            f"{result['uncovered_hosts']}\n"
                        )

                    f.write(
                        f"  Delta={delta:.6f}, "
                        f"Accepted={accepted}\n"
                    )

                else:

                    f.write(
                        f"  Invalid scenario "
                        f"(coverage < {MIN_COVERAGE:.2f} "
                        f"or simulation failure).\n"
                    )

                f.write(
                    f"  Time taken: {elapsed_cand:.2f}s\n"
                )

                f.write(
                    f"  Analytical SA FLOPs: "
                    f"{candidate_flops}\n"
                )

            # =================================================
            # TEMPERATURE-LEVEL CONVERGENCE
            # =================================================

            convergence_invalid.append(invalid_count)

            if level_fitness_values:

                average_fitness = (
                    sum(level_fitness_values)
                    / len(level_fitness_values)
                )

            else:

                average_fitness = 0.0

            level_best_fitness = best_fit_so_far

            convergence_average_fitness.append(
                average_fitness
            )

            convergence_best_fitness.append(
                level_best_fitness
            )

            f.write("\n--- Generation Convergence ---\n")

            f.write(f"Invalid solutions: {invalid_count}\n")

            f.write(
                f"Average fitness: "
                f"{average_fitness:.10f}\n"
            )

            f.write(
                f"Best fitness: "
                f"{level_best_fitness:.10f}\n"
            )

            # =================================================
            # IMPROVEMENT CHECK
            # =================================================

            if best_fit_before_level != 0:

                numerator = (
                    best_fit_so_far - best_fit_before_level
                )

                level_improvement = (
                    numerator / best_fit_before_level
                )

                flops.add_bookkeeping(2)

            else:

                level_improvement = 0.0

            if (
                best_fit_before_level == 0
                or level_improvement > IMPROVEMENT_THRESHOLD
            ):

                no_improve_count = 0

            else:

                no_improve_count += 1

            flops.termination_checks += 1

            # =================================================
            # COOLING
            # =================================================

            T *= ALPHA
            flops.add_bookkeeping(1)

            elapsed_level = time.time() - start_time_level

            f.write(
                f"Time for Generation {generation}: "
                f"{elapsed_level:.2f}s\n"
            )

            f.write(
                f"Analytical FLOPs for Generation "
                f"{generation}: {flops.total}\n"
            )

            # =================================================
            # EARLY TERMINATION
            # =================================================

            if no_improve_count >= EARLY_STOP_LEVELS:

                f.write(
                    "\nTermination: No improvement greater than "
                    f"{IMPROVEMENT_THRESHOLD:.1%} in fitness for "
                    f"{EARLY_STOP_LEVELS} consecutive "
                    "temperature levels.\n"
                )

                break

        # ====================================================
        # CONVERGENCE DATA
        # ====================================================

        f.write("\n=============================\n")
        f.write("CONVERGENCE DATA\n")
        f.write("=============================\n")

        f.write(
            "Generation,InvalidSolutions,"
            "AverageFitness,BestFitness\n"
        )

        for i in range(len(convergence_invalid)):

            f.write(
                f"{i + 1},"
                f"{convergence_invalid[i]},"
                f"{convergence_average_fitness[i]:.10f},"
                f"{convergence_best_fitness[i]:.10f}\n"
            )

        # ====================================================
        # BEST OVERALL SOLUTION
        # ====================================================

        f.write("\n=============================\n")
        f.write("BEST OVERALL SOLUTION\n")
        f.write("=============================\n")

        f.write(
            f"Fitness: {best_result['fit']:.6f}, "
            f"SR: {best_result['sr']:.6f}, "
            f"SP: {best_result['sp']:.6f}, "
            f"C: {best_result['coverage']:.6f}, "
            f"CostScore: {best_result['cost_score']:.6f}\n"
        )

        f.write(f"Number of gateways: {len(best)}\n")
        f.write("Server positions:\n")

        for j, (sx, sy) in enumerate(best):

            f.write(
                f"  Server {j + 1}: "
                f"({sx:.4f}, {sy:.4f})\n"
            )

        # ====================================================
        # FLOP BREAKDOWN
        # ====================================================

        f.write("\n=============================\n")
        f.write("ANALYTICAL FLOP BREAKDOWN\n")
        f.write("=============================\n")

        f.write(
            f"Initialization FLOPs: "
            f"{flops.initialization_flops}\n"
        )

        f.write(
            f"Coverage FLOPs: "
            f"{flops.coverage_flops}\n"
        )

        f.write(
            f"Perturbation FLOPs: "
            f"{flops.perturbation_flops}\n"
        )

        f.write(
            f"Fitness-processing FLOPs: "
            f"{flops.fitness_flops}\n"
        )

        f.write(
            f"Acceptance FLOPs: "
            f"{flops.acceptance_flops}\n"
        )

        f.write(
            f"Bookkeeping/termination FLOPs: "
            f"{flops.bookkeeping_flops}\n"
        )

        f.write(f"TOTAL SA FLOPs: {flops.total}\n")

        # ====================================================
        # FLOP EVENT STATISTICS
        # ====================================================

        f.write("\n=============================\n")
        f.write("FLOP EVENT STATISTICS\n")
        f.write("=============================\n")

        f.write(
            f"Distance evaluations: "
            f"{flops.distance_evaluations}\n"
        )

        f.write(
            f"Perturbation events: "
            f"{flops.perturbation_events}\n"
        )

        f.write(
            f"Boundary corrections: "
            f"{flops.boundary_corrections}\n"
        )

        f.write(
            f"Gateway count mutations: "
            f"{flops.gateway_count_mutations}\n"
        )

        f.write(
            f"Fitness evaluations: "
            f"{flops.fitness_evaluations}\n"
        )

        f.write(
            f"Acceptance evaluations: "
            f"{flops.acceptance_evaluations}\n"
        )

        f.write(
            f"Valid evaluations: "
            f"{flops.valid_evaluations}\n"
        )

        f.write(
            f"Invalid evaluations: "
            f"{flops.invalid_evaluations}\n"
        )

        f.write(
            f"Termination checks: "
            f"{flops.termination_checks}\n"
        )

        # ====================================================
        # RUNTIME
        # ====================================================

        elapsed_total = time.time() - start_time_total

        f.write(
            f"\nTotal Time for SA: "
            f"{elapsed_total:.2f}s\n"
        )

        # ====================================================
        # DEFINITIONS
        # ====================================================

        f.write("\nFLOP definition:\n")

        f.write(
            "The analytical FLOP count represents floating-point "
            "arithmetic operations executed by the SA optimization logic.\n"
        )

        f.write(
            "Addition, subtraction, multiplication, and division "
            "are counted as one FLOP each.\n"
        )

        f.write(
            "sqrt(), sin(), cos(), exp(), random-number generation, "
            "comparisons, assignments, indexing, sorting, list operations, "
            "file I/O, subprocess overhead, and OMNeT++ simulation "
            "computation are excluded.\n"
        )

        f.write(
            "Measured execution time includes the complete "
            "simulation-driven optimization process, including "
            "OMNeT++ execution and Python/process overhead.\n"
        )

        f.write("\nOptimization objective:\n")

        f.write(
            "Fitness = W_SP*SP + W_COVERAGE*Coverage "
            "+ W_COST*CostScore.\n"
        )

        f.write(
            "CostScore = (MAX_SERVERS - K) / "
            "(MAX_SERVERS - MIN_SERVERS).\n"
        )

        f.write(
            "The optimization objectives are to maximize SP, "
            "maximize coverage, and minimize the number of gateways.\n"
        )

        f.write(
            "SR is retained only as a reporting metric and does not "
            "contribute to the fitness calculation. SRP is not used.\n"
        )

        f.write("\nCoverage constraint:\n")

        f.write(
            f"A candidate is valid only if coverage is at least "
            f"{MIN_COVERAGE:.0%}. Candidates below this threshold "
            "are discarded before OMNeT++ simulation.\n"
        )

        f.write("\nConvergence recording:\n")

        f.write(
            "Each SA temperature level is represented as one "
            "Generation for compatibility with the unified Optimizer parser.\n"
        )

        f.write(
            "Each inner SA iteration is represented as one Scenario "
            "within that Generation.\n"
        )

        f.write(
            "Average fitness is the mean fitness of valid neighboring "
            "solutions evaluated during the corresponding temperature level.\n"
        )

        f.write(
            "Best fitness is the best fitness found by SA up to and "
            "including the corresponding temperature level.\n"
        )

    # ========================================================
    # SAVE ARCHIVES AND PER-RUN SUMMARY
    # ========================================================

    pareto = save_archives()

    elapsed_total = time.time() - start_time_total

    save_run_summary(
        best_result,
        best,
        elapsed_total,
        flops,
        len(pareto)
    )

    # ========================================================
    # CONSOLE SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("SA RUN COMPLETED")
    print("=" * 70)

    print(f"Best fitness: {best_result['fit']:.6f}")
    print(f"Best SP: {best_result['sp']:.6f}")
    print(f"Best coverage: {best_result['coverage']:.6f}")
    print(f"Best gateway count: {len(best)}")

    print(f"Total SA FLOPs: {flops.total}")
    print(f"Total runtime: {elapsed_total:.2f}s")

    print(f"Output file: {output_file}")

    flops.report()


# ============================================================
# 22. EXECUTION
# ============================================================

if __name__ == "__main__":

    run_sa()

    dbg("\nSA run completed.")
