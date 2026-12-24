
import os
import re
import csv
import subprocess
import sys
import random
import math
import time
from math import cos, sin, pi


# =========================================================
# 1. COMMAND-LINE ARGUMENTS
# =========================================================

# Usage:
# python GA.py seed output_folder W_SP W_COVERAGE W_COST

if len(sys.argv) != 6:
    raise ValueError(
        "Usage: python GA.py seed output_folder "
        "W_SP W_COVERAGE W_COST"
    )

RNG_SEED = int(sys.argv[1])
OUTPUT_DIR = os.path.abspath(sys.argv[2])

W_SP = float(sys.argv[3])
W_COVERAGE = float(sys.argv[4])
W_COST = float(sys.argv[5])

if min(W_SP, W_COVERAGE, W_COST) < 0:
    raise ValueError("Weights cannot be negative.")

if not math.isclose(
    W_SP + W_COVERAGE + W_COST,
    1.0,
    abs_tol=1e-6
):
    raise ValueError("Weights must sum to 1.")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# The optimizer supplies folders named:
# Balanced
# Optimization_Performance
# Computational_Oriented

weight_label = os.path.basename(
    os.path.normpath(OUTPUT_DIR)
)

rand = random.Random(RNG_SEED)


# =========================================================
# 2. USER PATHS AND SETTINGS
# =========================================================

SIM_DIR = (
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows"
    r"\omnetpp-5.2\samples\LoRaSimFINAL"
)

EXE_PATH = os.path.join(SIM_DIR, "LoRaSimFinal.exe")
INI_PATH = os.path.join(SIM_DIR, "omnetpp_run.ini")
CONFIG_NAME = "LoRaSim-MinimalTopology"
HOSTS_FILE = os.path.join(SIM_DIR, "hosts_positions.txt")

TMP_INI_PATH = os.path.join(SIM_DIR, "GA_run.ini")

env = os.environ.copy()

env["PATH"] = (
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows\omnetpp-5.2\lib;"
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows\omnetpp-5.2\bin;"
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows\omnetpp-5.2\tools\win64\mingw64\bin;"
    + env.get("PATH", "")
)

os.chdir(SIM_DIR)


# =========================================================
# 3. GA PARAMETERS
# =========================================================

AREA_RADIUS = 6333.83
AREA_RADIUS_SQUARED = AREA_RADIUS ** 2

POP_SIZE = 15
NUM_GENERATIONS = 15

MUTATION_RATE = 0.25
MUTATION_SCALE = AREA_RADIUS * 0.2

GATEWAY_COUNT_MUTATION_RATE = 0.20

MIN_SERVERS = 3
MAX_SERVERS = 5

MIN_COVERAGE = 0.85

COST_DENOMINATOR = MAX_SERVERS - MIN_SERVERS

if COST_DENOMINATOR <= 0:
    raise ValueError(
        "MAX_SERVERS must be greater than MIN_SERVERS."
    )


# =========================================================
# 4. FLOP COUNTER
# =========================================================

class FLOPCounter:

    def __init__(self):

        self.total = 0

        self.initialization_flops = 0
        self.coverage_flops = 0
        self.selection_flops = 0
        self.crossover_flops = 0
        self.mutation_flops = 0
        self.fitness_flops = 0
        self.bookkeeping_flops = 0

        self.distance_evaluations = 0
        self.mutations = 0
        self.boundary_corrections = 0

        self.valid_evaluations = 0
        self.invalid_evaluations = 0

        self.termination_checks = 0

    def add_initialization(self, n):
        self.total += n
        self.initialization_flops += n

    def add_coverage(self, n):
        self.total += n
        self.coverage_flops += n

    def add_selection(self, n):
        self.total += n
        self.selection_flops += n

    def add_crossover(self, n):
        self.total += n
        self.crossover_flops += n

    def add_mutation(self, n):
        self.total += n
        self.mutation_flops += n

    def add_fitness(self, n):
        self.total += n
        self.fitness_flops += n

    def add_bookkeeping(self, n):
        self.total += n
        self.bookkeeping_flops += n


# =========================================================
# 5. RANDOM HELPERS
# =========================================================

def sample_point_in_circle(
    rng,
    radius,
    flops,
    category="initialization"
):

    r = radius * math.sqrt(rng.random())
    theta = rng.uniform(0, 2 * pi)

    x = r * cos(theta)
    y = r * sin(theta)

    if category == "mutation":
        flops.add_mutation(3)
    else:
        flops.add_initialization(3)

    return x, y


def random_candidate(flops):

    num_servers = rand.randint(
        MIN_SERVERS,
        MAX_SERVERS
    )

    return [
        sample_point_in_circle(
            rand,
            AREA_RADIUS,
            flops
        )
        for _ in range(num_servers)
    ]


# =========================================================
# 6. MUTATION
# =========================================================

def mutate_candidate(candidate, flops):

    new = []

    for x, y in candidate:

        if rand.random() < MUTATION_RATE:

            dx = rand.uniform(
                -MUTATION_SCALE,
                MUTATION_SCALE
            )

            dy = rand.uniform(
                -MUTATION_SCALE,
                MUTATION_SCALE
            )

            x += dx
            y += dy

            flops.add_mutation(5)
            flops.mutations += 1

            d2 = x * x + y * y

            if d2 > AREA_RADIUS_SQUARED:

                factor = (
                    AREA_RADIUS
                    / math.sqrt(d2)
                )

                x *= factor
                y *= factor

                flops.add_mutation(3)
                flops.boundary_corrections += 1

        new.append((x, y))

    # Gateway-count mutation

    if rand.random() < GATEWAY_COUNT_MUTATION_RATE:

        can_add = len(new) < MAX_SERVERS
        can_remove = len(new) > MIN_SERVERS

        if can_add and can_remove:
            add_gateway = rand.random() < 0.5
        else:
            add_gateway = can_add

        if add_gateway:

            new.append(
                sample_point_in_circle(
                    rand,
                    AREA_RADIUS,
                    flops,
                    category="mutation"
                )
            )

        elif can_remove:

            remove_index = rand.randrange(len(new))
            new.pop(remove_index)

    return new


# =========================================================
# 7. CROSSOVER
# =========================================================

def crossover(p1, p2, flops):

    target_size = (
        len(p1)
        if rand.random() < 0.5
        else len(p2)
    )

    child = []

    for i in range(target_size):

        available = []

        if i < len(p1):
            available.append(p1[i])

        if i < len(p2):
            available.append(p2[i])

        child.append(
            rand.choice(available)
        )

    # Approximate arithmetic bookkeeping.
    flops.add_crossover(0)

    return child


# =========================================================
# 8. OMNeT++ HELPERS
# =========================================================

def write_ini_with_candidate(
    candidate,
    ini_template,
    tmp_path
):

    with open(
        ini_template,
        "r",
        encoding="utf-8"
    ) as f:

        ini_text = f.read()

    ini_text = re.sub(
        r"# --- gateway placement "
        r"\(auto-generated by GA\) ---"
        r".*?"
        r"# --------------------------------------------",
        "",
        ini_text,
        flags=re.DOTALL,
    )

    block = (
        "# --- gateway placement "
        "(auto-generated by GA) ---\n"
    )

    block += (
        f"LoRa.numServers = {len(candidate)}\n"
    )

    for i, (x, y) in enumerate(candidate):

        block += (
            f"LoRa.server[{i}].x = {x}m\n"
        )

        block += (
            f"LoRa.server[{i}].y = {y}m\n"
        )

    block += (
        "# --------------------------------------------\n"
    )

    ini_text = (
        ini_text.rstrip()
        + "\n\n"
        + block
    )

    with open(
        tmp_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(ini_text)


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
        cwd=SIM_DIR,
    )

    out, err = proc.communicate()

    return proc.returncode, out, err


# =========================================================
# 9. LOAD HOSTS
# =========================================================

def load_all_hosts(path):

    hosts = {}

    with open(path, "r") as f:

        for line in f:

            if not line.startswith("host["):
                continue

            idx = int(
                line.split("host[")[1]
                .split("]")[0]
            )

            parts = line.split()

            x = float(
                parts[1].split("=")[1]
            )

            y = float(
                parts[2].split("=")[1]
            )

            hosts[idx] = (x, y)

    return [
        hosts[i]
        for i in sorted(hosts.keys())
    ]


HOST_POINTS = load_all_hosts(HOSTS_FILE)

print("Loaded hosts:", len(HOST_POINTS))


# =========================================================
# 10. COVERAGE CALCULATION
# =========================================================

def covers_point(
    candidate,
    px,
    py,
    flops
):

    for sx, sy in candidate:

        dx = sx - px
        dy = sy - py

        dx2 = dx ** 2
        dy2 = dy ** 2

        distance_squared = dx2 + dy2

        flops.add_coverage(5)
        flops.distance_evaluations += 1

        if distance_squared <= AREA_RADIUS_SQUARED:
            return True

    return False


def calculate_coverage(
    candidate,
    hosts,
    flops
):

    if not hosts:
        return 0.0

    covered_hosts = 0

    for hx, hy in hosts:

        if covers_point(
            candidate,
            hx,
            hy,
            flops
        ):

            covered_hosts += 1

    flops.add_coverage(1)

    coverage = (
        covered_hosts
        / len(hosts)
    )

    return coverage


# =========================================================
# 11. COST SCORE
# =========================================================

def calculate_cost_score(
    num_servers,
    flops
):

    score = (
        MAX_SERVERS - num_servers
    ) / COST_DENOMINATOR

    flops.add_fitness(2)

    return score


# =========================================================
# 12. CANDIDATE EVALUATION
# =========================================================

def evaluate_candidate(
    candidate,
    hosts,
    flops
):

    coverage = calculate_coverage(
        candidate,
        hosts,
        flops
    )

    # Reject candidates below 85%.

    if coverage < MIN_COVERAGE:

        flops.invalid_evaluations += 1
        return None

    write_ini_with_candidate(
        candidate,
        INI_PATH,
        TMP_INI_PATH
    )

    code, out, err = run_omnet_with_ini(
        TMP_INI_PATH
    )

    sr_vals = [
        float(x)
        for x in re.findall(
            r"totalSuccessRate\s*=\s*"
            r"([0-9eE\+\-\.]+)",
            out
        )
    ]

    sp_vals = [
        float(x)
        for x in re.findall(
            r"totalSuccessProb\s*=\s*"
            r"([0-9eE\+\-\.]+)",
            out
        )
    ]

    if code != 0 or not sr_vals or not sp_vals:

        flops.invalid_evaluations += 1
        return None

    # SF distribution per gateway.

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

        if server_id not in sf_counts:
            sf_counts[server_id] = {}

        sf_counts[server_id][sf] = count

    # Gateway connected-host counts.

    gateway_hosts = {}

    gateway_pattern = re.compile(
        r"Server\[(\d+)\]: "
        r"Number of connected hosts\s*=\s*(\d+)"
    )

    for match in gateway_pattern.finditer(out):

        server_id = int(match.group(1))
        count = int(match.group(2))

        gateway_hosts[server_id] = count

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
        r"totalCollisions\s*=\s*(\d+)",
    ]

    packet_collisions = None

    for pattern in collision_patterns:

        collision_match = re.search(
            pattern,
            out,
            re.IGNORECASE
        )

        if collision_match:

            packet_collisions = int(
                collision_match.group(1)
            )

            break

    # SP and SR.

    sr = sum(sr_vals)

    sp = (
        sum(sp_vals)
        / len(sp_vals)
    )

    result_processing_flops = (
        max(0, len(sr_vals) - 1)
        + max(0, len(sp_vals) - 1)
        + 1
    )

    flops.add_fitness(
        result_processing_flops
    )

    # Normalized gateway cost.

    cost_score = calculate_cost_score(
        len(candidate),
        flops
    )

    # Weighted fitness.

    fit = (
        W_SP * sp
        + W_COVERAGE * coverage
        + W_COST * cost_score
    )

    flops.add_fitness(5)
    flops.valid_evaluations += 1

    return {
        "sr": sr,
        "sp": sp,
        "coverage": coverage,
        "cost_score": cost_score,
        "num_servers": len(candidate),
        "fit": fit,
        "sf_counts": sf_counts,
        "gateway_hosts": gateway_hosts,
        "uncovered_hosts": uncovered_hosts,
        "packet_collisions": packet_collisions
    }


# =========================================================
# 13. NON-DOMINATED SOLUTION HELPERS
# =========================================================

def is_dominated(a, b):

    # Maximize SP.
    # Maximize coverage.
    # Minimize gateway count.

    no_worse = (
        b["sp"] >= a["sp"]
        and b["coverage"] >= a["coverage"]
        and b["num_servers"] <= a["num_servers"]
    )

    strictly_better = (
        b["sp"] > a["sp"]
        or b["coverage"] > a["coverage"]
        or b["num_servers"] < a["num_servers"]
    )

    return no_worse and strictly_better


def extract_non_dominated_solutions(archive):

    front = []

    for candidate in archive:

        dominated = any(
            is_dominated(candidate, other)
            for other in archive
            if other is not candidate
        )

        if not dominated:
            front.append(candidate)

    unique = {}

    for item in front:

        key = (
            round(item["sp"], 10),
            round(item["coverage"], 10),
            item["num_servers"]
        )

        unique[key] = item

    return list(unique.values())


# =========================================================
# 14. COMBINED ARCHIVE HELPERS
# =========================================================

def format_gateway_positions(candidate):

    if isinstance(candidate, str):
        return candidate

    return "; ".join(
        f"({x:.4f},{y:.4f})"
        for x, y in candidate
    )


def load_combined_archive(path):

    records = []

    if not os.path.exists(path):
        return records

    with open(
        path,
        "r",
        newline="",
        encoding="utf-8"
    ) as csvfile:

        reader = csv.DictReader(csvfile)

        for row in reader:

            records.append({
                "run_id": row["RunID"],
                "seed": row["Seed"],
                "weights": row["Weights"],
                "sp": float(row["SP"]),
                "coverage": float(row["Coverage"]),
                "num_servers": int(row["GatewayCount"]),
                "cost_score": float(row["CostScore"]),
                "fit": float(row["WeightedFitness"]),
                "candidate": row["GatewayPositions"]
            })

    return records


def save_combined_archive(
    path,
    current_archive,
    run_id
):

    combined = load_combined_archive(path)

    # Replace an earlier copy of this run.

    combined = [
        item
        for item in combined
        if item["run_id"] != run_id
    ]

    for item in current_archive:

        combined.append({
            "run_id": run_id,
            "seed": RNG_SEED,
            "weights": weight_label,
            "sp": item["sp"],
            "coverage": item["coverage"],
            "num_servers": item["num_servers"],
            "cost_score": item["cost_score"],
            "fit": item["fit"],
            "candidate": format_gateway_positions(
                item["candidate"]
            )
        })

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csvfile:

        fieldnames = [
            "RunID",
            "Seed",
            "Weights",
            "SP",
            "Coverage",
            "GatewayCount",
            "CostScore",
            "WeightedFitness",
            "GatewayPositions"
        ]

        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for item in combined:

            writer.writerow({
                "RunID": item["run_id"],
                "Seed": item["seed"],
                "Weights": item["weights"],
                "SP": item["sp"],
                "Coverage": item["coverage"],
                "GatewayCount": item["num_servers"],
                "CostScore": item["cost_score"],
                "WeightedFitness": item["fit"],
                "GatewayPositions": item["candidate"]
            })

    return combined


def export_combined_pareto(
    combined_archive,
    output_path
):

    pareto_front = extract_non_dominated_solutions(
        combined_archive
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csvfile:

        fieldnames = [
            "RunID",
            "Seed",
            "Weights",
            "SP",
            "Coverage",
            "GatewayCount",
            "CostScore",
            "WeightedFitness",
            "GatewayPositions"
        ]

        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for item in pareto_front:

            writer.writerow({
                "RunID": item["run_id"],
                "Seed": item["seed"],
                "Weights": item["weights"],
                "SP": item["sp"],
                "Coverage": item["coverage"],
                "GatewayCount": item["num_servers"],
                "CostScore": item["cost_score"],
                "WeightedFitness": item["fit"],
                "GatewayPositions": item["candidate"]
            })

    return pareto_front


# =========================================================
# 15. MAIN GA RUN
# =========================================================

start_time_total = time.time()

flops = FLOPCounter()

population = [
    random_candidate(flops)
    for _ in range(POP_SIZE)
]

best_overall = None

best_fit_so_far = None
no_improve_count = 0

convergence_invalid = []
convergence_average_fitness = []
convergence_best_fitness = []

# All valid candidates evaluated during this run.

archive = []

run_id = f"Seed{RNG_SEED}_{weight_label}"

output_file = os.path.join(
    OUTPUT_DIR,
    f"GA_seed_{RNG_SEED}_{weight_label}.txt"
)


with open(
    output_file,
    "w",
    encoding="utf-8"
) as f:

    f.write("GA VARIABLE-GATEWAY OPTIMIZATION\n")
    f.write("================================\n")

    f.write(f"Random seed: {RNG_SEED}\n")
    f.write(f"Run ID: {run_id}\n")
    f.write(f"Configuration: {weight_label}\n")

    f.write(
        f"Gateway range: "
        f"{MIN_SERVERS}-{MAX_SERVERS}\n"
    )

    f.write(f"Population size: {POP_SIZE}\n")

    f.write(
        f"Maximum generations: "
        f"{NUM_GENERATIONS}\n"
    )

    f.write(
        f"Minimum coverage: "
        f"{MIN_COVERAGE:.2f}\n"
    )

    f.write("\nFitness function:\n")

    f.write(
        "F(X) = "
        f"{W_SP:.6f}*SP + "
        f"{W_COVERAGE:.6f}*Coverage + "
        f"{W_COST:.6f}*CostScore\n"
    )

    f.write(
        "CostScore = "
        "(MAX_SERVERS - K) / "
        "(MAX_SERVERS - MIN_SERVERS)\n"
    )

    f.write(
        "\nNormalized gateway cost = "
        "one unit per gateway.\n"
    )

    f.write(
        f"\nStart time: {time.ctime()}\n"
    )

    # =====================================================
    # GENERATIONS
    # =====================================================

    for gen in range(
        1,
        NUM_GENERATIONS + 1
    ):

        start_time_gen = time.time()

        generation_flops_before = flops.total

        f.write(
            f"\n\n===== GENERATION {gen} =====\n"
        )

        evaluated = []

        invalid_count = 0

        # Evaluate population.

        for i, cand in enumerate(population):

            start_time_cand = time.time()

            candidate_flops_before = flops.total

            res = evaluate_candidate(
                cand,
                HOST_POINTS,
                flops
            )

            elapsed_cand = (
                time.time() - start_time_cand
            )

            candidate_flops = (
                flops.total
                - candidate_flops_before
            )

            f.write(
                f"\nScenario {i + 1}:\n"
            )

            f.write(
                f"  Gateway count: {len(cand)}\n"
            )

            for j, (sx, sy) in enumerate(cand):

                f.write(
                    f"  Gateway {j + 1}: "
                    f"({sx:.4f}, {sy:.4f})\n"
                )

            if res is None:

                invalid_count += 1

                f.write(
                    "  Invalid scenario "
                    "(coverage constraint or "
                    "simulation failure).\n"
                )

            else:

                f.write(
                    f"  SR={res['sr']:.6f}, "
                    f"SP={res['sp']:.6f}, "
                    f"Coverage={res['coverage']:.6f}\n"
                )

                f.write(
                    f"  Cost score="
                    f"{res['cost_score']:.6f}\n"
                )

                f.write(
                    f"  Fitness={res['fit']:.6f}\n"
                )

                # SF distribution.

                if res["sf_counts"]:

                    f.write(
                        "  SF distribution:\n"
                    )

                    for server_id in sorted(
                        res["sf_counts"]
                    ):

                        sf_values = []

                        for sf in range(7, 13):

                            count = res[
                                "sf_counts"
                            ][server_id].get(
                                sf,
                                0
                            )

                            sf_values.append(
                                f"SF{sf}={count}"
                            )

                        f.write(
                            f"    Gateway[{server_id}]: "
                            + ", ".join(sf_values)
                            + "\n"
                        )

                # Gateway load.

                if res["gateway_hosts"]:

                    f.write(
                        "  Gateway connected hosts:\n"
                    )

                    for server_id in sorted(
                        res["gateway_hosts"]
                    ):

                        f.write(
                            f"    Gateway[{server_id}]: "
                            f"{res['gateway_hosts'][server_id]}\n"
                        )

                # Packet collisions.

                if res["packet_collisions"] is not None:

                    f.write(
                        f"  Packet collisions: "
                        f"{res['packet_collisions']}\n"
                    )

                # Uncovered hosts.

                if res["uncovered_hosts"] is not None:

                    f.write(
                        f"  Uncovered hosts: "
                        f"{res['uncovered_hosts']}\n"
                    )

                # Store candidate.

                record = {
                    "fit": res["fit"],
                    "sr": res["sr"],
                    "sp": res["sp"],
                    "coverage": res["coverage"],
                    "cost_score": res["cost_score"],
                    "num_servers": len(cand),
                    "candidate": [
                        tuple(p) for p in cand
                    ],
                    "sf_counts": res["sf_counts"],
                    "gateway_hosts": res["gateway_hosts"],
                    "packet_collisions": res[
                        "packet_collisions"
                    ]
                }

                evaluated.append(record)
                archive.append(record)

            f.write(
                f"  Time taken: "
                f"{elapsed_cand:.2f}s\n"
            )

            f.write(
                f"  Analytical GA FLOPs: "
                f"{candidate_flops}\n"
            )

        # =================================================
        # GENERATION METRICS
        # =================================================

        valid = evaluated

        convergence_invalid.append(
            invalid_count
        )

        if valid:

            generation_best = max(
                valid,
                key=lambda x: x["fit"]
            )

            generation_best_fitness = (
                generation_best["fit"]
            )

            generation_average_fitness = (
                sum(
                    item["fit"]
                    for item in valid
                )
                / len(valid)
            )

            if (
                best_overall is None
                or generation_best_fitness
                > best_overall["fit"]
            ):

                best_overall = generation_best

            # Improvement-based termination.

            improvement_threshold = 0.005

            if best_fit_so_far is None:

                best_fit_so_far = (
                    generation_best_fitness
                )

            elif generation_best_fitness > (
                best_fit_so_far
                * (1 + improvement_threshold)
            ):

                flops.add_bookkeeping(2)
                flops.termination_checks += 1

                best_fit_so_far = (
                    generation_best_fitness
                )

                no_improve_count = 0

            else:

                flops.add_bookkeeping(2)
                flops.termination_checks += 1

                no_improve_count += 1

        else:

            generation_best_fitness = 0.0
            generation_average_fitness = 0.0

            f.write(
                "No valid scenarios in this generation.\n"
            )

        convergence_best_fitness.append(
            generation_best_fitness
        )

        convergence_average_fitness.append(
            generation_average_fitness
        )

        # Convergence information.

        f.write(
            "\n--- Generation Convergence ---\n"
        )

        f.write(
            f"Invalid solutions: "
            f"{invalid_count}\n"
        )

        f.write(
            f"Average fitness: "
            f"{generation_average_fitness:.10f}\n"
        )

        f.write(
            f"Best fitness: "
            f"{generation_best_fitness:.10f}\n"
        )

        # Generation FLOPs.

        generation_flops = (
            flops.total
            - generation_flops_before
        )

        f.write(
            f"Generation FLOPs: "
            f"{generation_flops}\n"
        )

        # Termination.

        if no_improve_count >= 5:

            f.write(
                "\nTermination: No improvement "
                "greater than 0.5% for five "
                "consecutive generations.\n"
            )

            break

        # Selection.

        parents = [
            item["candidate"]
            for item in sorted(
                valid,
                key=lambda x: x["fit"],
                reverse=True
            )[
                :max(
                    1,
                    len(valid) // 2
                )
            ]
        ]

        new_population = parents.copy()

        # Reproduction.

        while len(new_population) < POP_SIZE:

            if parents:

                parent1 = rand.choice(parents)
                parent2 = rand.choice(parents)

                child = crossover(
                    parent1,
                    parent2,
                    flops
                )

                child = mutate_candidate(
                    child,
                    flops
                )

            else:

                child = random_candidate(
                    flops
                )

            new_population.append(child)

        population = new_population

        elapsed_gen = (
            time.time() - start_time_gen
        )

        f.write(
            f"Time for generation {gen}: "
            f"{elapsed_gen:.2f}s\n"
        )

    # =====================================================
    # TOTAL RUNTIME
    # =====================================================

    elapsed_total = (
        time.time() - start_time_total
    )

    # =====================================================
    # CONVERGENCE DATA
    # =====================================================

    f.write(
        "\n\n=============================\n"
    )

    f.write("CONVERGENCE DATA\n")

    f.write(
        "=============================\n"
    )

    f.write(
        "Generation,InvalidSolutions,"
        "AverageFitness,BestFitness\n"
    )

    for i in range(
        len(convergence_invalid)
    ):

        f.write(
            f"{i + 1},"
            f"{convergence_invalid[i]},"
            f"{convergence_average_fitness[i]:.10f},"
            f"{convergence_best_fitness[i]:.10f}\n"
        )

    # =====================================================
    # BEST OVERALL SOLUTION
    # =====================================================

    if best_overall:

        f.write(
            "\n\n=============================\n"
        )

        f.write("BEST OVERALL SOLUTION\n")

        f.write(
            "=============================\n"
        )

        f.write(
            f"Gateway count: "
            f"{best_overall['num_servers']}\n"
        )

        f.write(
            f"Fitness: "
            f"{best_overall['fit']:.6f}\n"
        )

        f.write(
            f"SR: {best_overall['sr']:.6f}\n"
        )

        f.write(
            f"SP: {best_overall['sp']:.6f}\n"
        )

        f.write(
            f"Coverage: "
            f"{best_overall['coverage']:.6f}\n"
        )

        f.write(
            f"Cost score: "
            f"{best_overall['cost_score']:.6f}\n"
        )

        f.write("Gateway positions:\n")

        for j, (sx, sy) in enumerate(
            best_overall["candidate"]
        ):

            f.write(
                f"  Gateway {j + 1}: "
                f"({sx:.4f}, {sy:.4f})\n"
            )

    else:

        f.write(
            "\nNo valid solution found.\n"
        )

    # =====================================================
    # FLOP BREAKDOWN
    # =====================================================

    f.write(
        "\n\n=============================\n"
    )

    f.write("ANALYTICAL FLOP BREAKDOWN\n")

    f.write(
        "=============================\n"
    )

    f.write(
        f"Initialization FLOPs: "
        f"{flops.initialization_flops}\n"
    )

    f.write(
        f"Coverage FLOPs: "
        f"{flops.coverage_flops}\n"
    )

    f.write(
        f"Selection FLOPs: "
        f"{flops.selection_flops}\n"
    )

    f.write(
        f"Crossover FLOPs: "
        f"{flops.crossover_flops}\n"
    )

    f.write(
        f"Mutation FLOPs: "
        f"{flops.mutation_flops}\n"
    )

    f.write(
        f"Fitness-processing FLOPs: "
        f"{flops.fitness_flops}\n"
    )

    f.write(
        f"Bookkeeping/termination FLOPs: "
        f"{flops.bookkeeping_flops}\n"
    )

    f.write(
        f"TOTAL GA FLOPs: "
        f"{flops.total}\n"
    )

    # =====================================================
    # FLOP EVENT STATISTICS
    # =====================================================

    f.write(
        "\n=============================\n"
    )

    f.write("FLOP EVENT STATISTICS\n")

    f.write(
        "=============================\n"
    )

    f.write(
        f"Distance evaluations: "
        f"{flops.distance_evaluations}\n"
    )

    f.write(
        f"Mutation events: "
        f"{flops.mutations}\n"
    )

    f.write(
        f"Boundary corrections: "
        f"{flops.boundary_corrections}\n"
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

    # =====================================================
    # RUNTIME
    # =====================================================

    f.write(
        f"\nTotal runtime: "
        f"{elapsed_total:.2f}s\n"
    )

    # =====================================================
    # METHODOLOGICAL NOTES
    # =====================================================

    f.write(
        "\n\nMETHODOLOGICAL NOTES\n"
    )

    f.write(
        "Gateway count is optimized within each GA run "
        f"between {MIN_SERVERS} and {MAX_SERVERS}.\n"
    )

    f.write(
        "Candidates with coverage below 0.85 are "
        "rejected before OMNeT++ simulation.\n"
    )

    f.write(
        "The fitness function is a weighted scalarization "
        "of SP, coverage, and normalized gateway-count cost.\n"
    )

    f.write(
        "Each gateway represents one normalized deployment "
        "cost unit, assuming equal cost per gateway. "
        "Actual country-specific CAPEX/OPEX values are "
        "not modeled.\n"
    )

    f.write(
        "The cost score is linear: every additional gateway "
        "produces the same decrease in the normalized score.\n"
    )

    f.write(
        "The analytical FLOP count includes Python-side "
        "floating-point arithmetic and excludes OMNeT++ "
        "simulation computation, random generation, "
        "comparisons, sorting, I/O, and process-launch overhead.\n"
    )

    f.write(
        "Measured runtime includes Python and OMNeT++ execution.\n"
    )

    f.write(
        "The per-run non-dominated solutions represent "
        "non-dominated candidates evaluated during this "
        "GA run, not a guaranteed global Pareto front.\n"
    )

    f.write(
        "The combined non-dominated analysis includes "
        "valid evaluated candidates from previous runs "
        "stored in the same output directory.\n"
    )


# =========================================================
# 16. EXPORT PER-RUN NON-DOMINATED SOLUTIONS
# =========================================================

pareto_front = extract_non_dominated_solutions(
    archive
)

pareto_file = os.path.join(
    OUTPUT_DIR,
    f"GA_seed_{RNG_SEED}_{weight_label}_Pareto.csv"
)

with open(
    pareto_file,
    "w",
    newline="",
    encoding="utf-8"
) as csvfile:

    writer = csv.writer(csvfile)

    writer.writerow([
        "SP",
        "Coverage",
        "GatewayCount",
        "CostScore",
        "WeightedFitness",
        "GatewayPositions"
    ])

    for item in pareto_front:

        positions = format_gateway_positions(
            item["candidate"]
        )

        writer.writerow([
            item["sp"],
            item["coverage"],
            item["num_servers"],
            item["cost_score"],
            item["fit"],
            positions
        ])


# =========================================================
# 17. UPDATE COMBINED ARCHIVE AND PARETO RESULTS
# =========================================================

combined_archive_file = os.path.join(
    OUTPUT_DIR,
    "GA_all_evaluated_candidates.csv"
)

combined_pareto_file = os.path.join(
    OUTPUT_DIR,
    "GA_combined_non_dominated_solutions.csv"
)

combined_archive = save_combined_archive(
    combined_archive_file,
    archive,
    run_id
)

combined_pareto = export_combined_pareto(
    combined_archive,
    combined_pareto_file
)


# =========================================================
# 18. EXPORT RUN SUMMARY CSV
# =========================================================

summary_file = os.path.join(
    OUTPUT_DIR,
    "GA_Run_Summary.csv"
)

summary_row = {
    "Algorithm": "GA",
    "Seed": RNG_SEED,
    "Configuration": weight_label,
    "W_SP": W_SP,
    "W_COVERAGE": W_COVERAGE,
    "W_COST": W_COST,

    "Best_SP": (
        best_overall["sp"]
        if best_overall else None
    ),

    "Best_SR": (
        best_overall["sr"]
        if best_overall else None
    ),

    "Best_Coverage": (
        best_overall["coverage"]
        if best_overall else None
    ),

    "Gateway_Count": (
        best_overall["num_servers"]
        if best_overall else None
    ),

    "Cost_Score": (
        best_overall["cost_score"]
        if best_overall else None
    ),

    "Weighted_Fitness": (
        best_overall["fit"]
        if best_overall else None
    ),

    "Runtime_s": round(elapsed_total, 4),
    "FLOPs": flops.total,
    "Valid_Evaluations": flops.valid_evaluations,
    "Invalid_Evaluations": flops.invalid_evaluations,
    "Pareto_Solutions": len(pareto_front)
}

summary_fields = list(summary_row.keys())

existing_rows = []

if os.path.exists(summary_file):

    with open(
        summary_file,
        "r",
        newline="",
        encoding="utf-8"
    ) as csvfile:

        reader = csv.DictReader(csvfile)
        existing_rows = list(reader)

# Replace an earlier execution with the same seed
# and configuration.

existing_rows = [
    row for row in existing_rows
    if not (
        str(row["Seed"]) == str(RNG_SEED)
        and row["Configuration"] == weight_label
    )
]

existing_rows.append(summary_row)

with open(
    summary_file,
    "w",
    newline="",
    encoding="utf-8"
) as csvfile:

    writer = csv.DictWriter(
        csvfile,
        fieldnames=summary_fields
    )

    writer.writeheader()
    writer.writerows(existing_rows)


# =========================================================
# 19. FINAL CONSOLE OUTPUT
# =========================================================

print("\nGA run completed.")

print(f"Seed: {RNG_SEED}")
print(f"Configuration: {weight_label}")

print(
    f"Weights: "
    f"{W_SP}, {W_COVERAGE}, {W_COST}"
)

print(
    f"Valid evaluations: "
    f"{flops.valid_evaluations}"
)

print(
    f"Invalid evaluations: "
    f"{flops.invalid_evaluations}"
)

print(
    f"Total GA FLOPs: "
    f"{flops.total}"
)

print(
    f"Total runtime: "
    f"{elapsed_total:.2f}s"
)

print(
    f"Non-dominated solutions in this run: "
    f"{len(pareto_front)}"
)

print(
    f"Total candidates in combined archive: "
    f"{len(combined_archive)}"
)

print(
    f"Combined non-dominated solutions: "
    f"{len(combined_pareto)}"
)

print(f"Results saved in: {OUTPUT_DIR}")

print(f"Run log: {output_file}")
print(f"Per-run Pareto CSV: {pareto_file}")
print(f"Combined candidate archive: {combined_archive_file}")
print(f"Combined non-dominated CSV: {combined_pareto_file}")
print(f"Run summary CSV: {summary_file}")
