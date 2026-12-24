import os
import re
import sys
import csv
import json
import random
import subprocess
import time
import math
from math import cos, sin, pi, sqrt


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

SIM_DIR = (
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows"
    r"\omnetpp-5.2\samples\LoRaSimFINAL"
)

EXE_PATH = os.path.join(SIM_DIR, "LoRaSimFinal.exe")
INI_PATH = os.path.join(SIM_DIR, "omnetpp_run.ini")
CONFIG_NAME = "LoRaSim-MinimalTopology"
HOSTS_FILE = os.path.join(SIM_DIR, "hosts_positions.txt")

OUTPUT_DIR = (
    sys.argv[2]
    if len(sys.argv) > 2
    else r"D:\Alaa\Results\ACOR_UniformCostAware"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

env = os.environ.copy()

env["PATH"] = (
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows\omnetpp-5.2\lib;"
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows\omnetpp-5.2\bin;"
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows\omnetpp-5.2\tools\win64\mingw64\bin;"
    + env.get("PATH", "")
)

os.chdir(SIM_DIR)


# ============================================================
# 2. SEED AND OBJECTIVE WEIGHTS
# ============================================================

RNG_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 12345

W_SP = float(sys.argv[3]) if len(sys.argv) > 3 else 1 / 3
W_COVERAGE = float(sys.argv[4]) if len(sys.argv) > 4 else 1 / 3
W_COST = float(sys.argv[5]) if len(sys.argv) > 5 else 1 / 3

if min(W_SP, W_COVERAGE, W_COST) < 0:
    raise ValueError("Objective weights cannot be negative.")

WEIGHT_SUM = W_SP + W_COVERAGE + W_COST

if WEIGHT_SUM <= 0:
    raise ValueError("The sum of objective weights must be positive.")

W_SP /= WEIGHT_SUM
W_COVERAGE /= WEIGHT_SUM
W_COST /= WEIGHT_SUM

rand = random.Random(RNG_SEED)

WEIGHT_LABEL = (
    f"SP{W_SP:.3f}_"
    f"C{W_COVERAGE:.3f}_"
    f"Cost{W_COST:.3f}"
)

RUN_ID = f"ACOR_seed_{RNG_SEED}_{WEIGHT_LABEL}"


# ============================================================
# 3. OPTIMIZATION SETTINGS
# ============================================================

AREA_RADIUS = 6333.83
AREA_RADIUS_SQUARED = AREA_RADIUS ** 2

MIN_SERVERS = 3
MAX_SERVERS = 5

MIN_COVERAGE = 0.85

NUM_ANTS = 15
ARCHIVE_SIZE = 6
NUM_ITERATIONS = 15

Q = 0.5
XI = 0.85
EPS = 1e-12

GATEWAY_COUNT_MUTATION_RATE = 0.20

IMPROVEMENT_THRESHOLD = 0.005
EARLY_STOP_GENERATIONS = 5


# ============================================================
# 4. FLOP COUNTER
# ============================================================

class FLOPCounter:

    def __init__(self):

        self.total = 0

        self.initialization_flops = 0
        self.coverage_flops = 0
        self.selection_flops = 0
        self.sampling_flops = 0
        self.fitness_flops = 0
        self.bookkeeping_flops = 0

        self.distance_evaluations = 0
        self.archive_statistics = 0
        self.probability_calculations = 0
        self.archive_selections = 0
        self.boundary_corrections = 0
        self.valid_evaluations = 0
        self.invalid_evaluations = 0
        self.termination_checks = 0

    def add(self, category, n):

        self.total += n

        attribute = f"{category}_flops"

        setattr(
            self,
            attribute,
            getattr(self, attribute) + n
        )


flops = FLOPCounter()


# ============================================================
# 5. RANDOM CANDIDATE GENERATION
# ============================================================

def sample_point_in_circle():

    r = AREA_RADIUS * sqrt(rand.random())
    theta = rand.uniform(0, 2 * pi)

    x = r * cos(theta)
    y = r * sin(theta)

    flops.add("initialization", 3)

    return x, y


def random_candidate(num_servers):

    return [
        sample_point_in_circle()
        for _ in range(num_servers)
    ]


# ============================================================
# 6. LOAD HOST LOCATIONS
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
        for i in sorted(hosts)
    ]


HOST_POINTS = load_all_hosts(HOSTS_FILE)

if not HOST_POINTS:
    raise RuntimeError("No host positions were loaded.")

print("Loaded hosts:", len(HOST_POINTS))


# ============================================================
# 7. COVERAGE CALCULATION
# ============================================================

def covers_point(candidate, px, py):

    for sx, sy in candidate:

        dx = sx - px
        dy = sy - py

        distance_squared = dx ** 2 + dy ** 2

        flops.add("coverage", 5)
        flops.distance_evaluations += 1

        if distance_squared <= AREA_RADIUS_SQUARED:
            return True

    return False


def calculate_coverage(candidate, hosts):

    covered_hosts = 0

    for hx, hy in hosts:

        if covers_point(candidate, hx, hy):
            covered_hosts += 1

    if not hosts:
        return 0.0

    flops.add("coverage", 1)

    return covered_hosts / len(hosts)


# ============================================================
# 8. COST SCORE AND FITNESS
# ============================================================

def calculate_cost_score(num_servers):

    flops.add("fitness", 2)

    return (
        (MAX_SERVERS - num_servers)
        / (MAX_SERVERS - MIN_SERVERS)
    )


def calculate_fitness(sp, coverage, num_servers):

    cost_score = calculate_cost_score(num_servers)

    fitness = (
        W_SP * sp
        + W_COVERAGE * coverage
        + W_COST * cost_score
    )

    flops.add("fitness", 5)

    return fitness, cost_score


# ============================================================
# 9. OMNeT++ CONFIGURATION
# ============================================================

def write_ini_with_candidate(candidate, tmp_path):

    with open(INI_PATH, "r", encoding="utf-8") as f:
        ini_text = f.read()

    ini_text = re.sub(
        r"# --- gateway placement "
        r"\(auto-generated by (?:GA|PSO|ACOR)\) ---"
        r".*?"
        r"# --------------------------------------------",
        "",
        ini_text,
        flags=re.DOTALL
    )

    block = (
        "# --- gateway placement "
        "(auto-generated by ACOR) ---\n"
    )

    block += f"LoRa.numServers = {len(candidate)}\n"

    for i, (x, y) in enumerate(candidate):

        block += f"LoRa.server[{i}].x = {x}m\n"
        block += f"LoRa.server[{i}].y = {y}m\n"

    block += "# --------------------------------------------\n"

    ini_text = ini_text.rstrip() + "\n\n" + block

    with open(tmp_path, "w", encoding="utf-8") as f:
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
        cwd=SIM_DIR
    )

    out, err = proc.communicate()

    return proc.returncode, out, err


# ============================================================
# 10. OMNeT++ RESULT EXTRACTION
# ============================================================

def extract_simulation_results(out):

    sr_vals = [
        float(x)
        for x in re.findall(
            r"totalSuccessRate\s*=\s*([0-9eE+\-.]+)",
            out
        )
    ]

    sp_vals = [
        float(x)
        for x in re.findall(
            r"totalSuccessProb\s*=\s*([0-9eE+\-.]+)",
            out
        )
    ]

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

    gateway_hosts = {}

    gateway_pattern = re.compile(
        r"Server\[(\d+)\]: "
        r"Number of connected hosts\s*=\s*(\d+)"
    )

    for match in gateway_pattern.finditer(out):

        gateway_hosts[int(match.group(1))] = int(match.group(2))

    uncovered_match = re.search(
        r"Number of hosts not covered by any server:\s*(\d+)",
        out
    )

    uncovered_hosts = (
        int(uncovered_match.group(1))
        if uncovered_match
        else None
    )

    collision_patterns = [
        r"totalCollisionCounter\s*=\s*(\d+)",
        r"totalCollisionCount\s*=\s*(\d+)",
        r"collisionCounter\s*=\s*(\d+)",
        r"collisionCount\s*=\s*(\d+)",
        r"totalCollisions\s*=\s*(\d+)"
    ]

    packet_collisions = None

    for pattern in collision_patterns:

        match = re.search(pattern, out, re.IGNORECASE)

        if match:
            packet_collisions = int(match.group(1))
            break

    if not sr_vals or not sp_vals:
        return None

    if not all(math.isfinite(x) for x in sr_vals + sp_vals):
        return None

    sr = sum(sr_vals)
    sp = sum(sp_vals) / len(sp_vals)

    flops.add("fitness", max(0, len(sr_vals) - 1))
    flops.add("fitness", max(0, len(sp_vals) - 1) + 1)

    return {
        "sr": sr,
        "sp": sp,
        "sf_counts": sf_counts,
        "gateway_hosts": gateway_hosts,
        "uncovered_hosts": uncovered_hosts,
        "packet_collisions": packet_collisions
    }


# ============================================================
# 11. CANDIDATE EVALUATION
# ============================================================

def evaluate_candidate(candidate):

    coverage = calculate_coverage(
        candidate,
        HOST_POINTS
    )

    if coverage < MIN_COVERAGE:

        flops.invalid_evaluations += 1
        return None

    tmp_ini = os.path.join(SIM_DIR, "ACOR_run.ini")

    write_ini_with_candidate(
        candidate,
        tmp_ini
    )

    code, out, err = run_omnet_with_ini(tmp_ini)

    if code != 0:

        flops.invalid_evaluations += 1

        print("OMNeT++ execution failed.")

        if err:
            print(err[-1000:])

        return None

    results = extract_simulation_results(out)

    if results is None:

        flops.invalid_evaluations += 1

        print("Invalid simulation results: missing or non-finite SR/SP.")

        return None

    sp = results["sp"]
    sr = results["sr"]

    fitness, cost_score = calculate_fitness(
        sp,
        coverage,
        len(candidate)
    )

    flops.valid_evaluations += 1

    return {
        "candidate": candidate,
        "num_servers": len(candidate),
        "sr": sr,
        "sp": sp,
        "coverage": coverage,
        "cost_score": cost_score,
        "fitness": fitness,
        "sf_counts": results["sf_counts"],
        "gateway_hosts": results["gateway_hosts"],
        "uncovered_hosts": results["uncovered_hosts"],
        "packet_collisions": results["packet_collisions"]
    }


# ============================================================
# 12. ACOR SELECTION PROBABILITIES
# ============================================================

def compute_selection_probabilities(m):

    if m <= 1:
        return [1.0]

    base = 1 - Q
    denominator = 1 - base ** m

    probabilities = []

    for i in range(1, m + 1):

        numerator = Q * (base ** (i - 1))

        probability = numerator / (denominator + EPS)

        probabilities.append(probability)

    total = sum(probabilities)

    probabilities = [
        p / total
        for p in probabilities
    ]

    flops.add("selection", m * 4 + max(0, m - 1))
    flops.probability_calculations += m

    return probabilities


# ============================================================
# 13. GATEWAY COUNT MUTATION
# ============================================================

def mutate_gateway_count(num_servers):

    if rand.random() >= GATEWAY_COUNT_MUTATION_RATE:
        return num_servers

    if num_servers == MIN_SERVERS:
        return MIN_SERVERS + 1

    if num_servers == MAX_SERVERS:
        return MAX_SERVERS - 1

    return rand.choice([
        num_servers - 1,
        num_servers + 1
    ])


# ============================================================
# 14. ACOR ARCHIVE SAMPLING
# ============================================================

def sample_candidate_from_archive(archive):

    valid_archive = [
        entry for entry in archive
        if entry is not None
    ]

    if not valid_archive:

        num_servers = rand.randint(
            MIN_SERVERS,
            MAX_SERVERS
        )

        return random_candidate(num_servers)

    probabilities = compute_selection_probabilities(
        len(valid_archive)
    )

    selected_index = rand.choices(
        range(len(valid_archive)),
        weights=probabilities,
        k=1
    )[0]

    selected_entry = valid_archive[selected_index]

    num_servers = mutate_gateway_count(
        selected_entry["num_servers"]
    )

    same_dimension_archive = [
        entry for entry in valid_archive
        if entry["num_servers"] == num_servers
    ]

    if not same_dimension_archive:
        return random_candidate(num_servers)

    same_dimension_archive.sort(
        key=lambda x: x["fitness"],
        reverse=True
    )

    probabilities = compute_selection_probabilities(
        len(same_dimension_archive)
    )

    new_candidate = []

    for gateway_idx in range(num_servers):

        centers_x = [
            entry["candidate"][gateway_idx][0]
            for entry in same_dimension_archive
        ]

        centers_y = [
            entry["candidate"][gateway_idx][1]
            for entry in same_dimension_archive
        ]

        selected_coordinate_index = rand.choices(
            range(len(same_dimension_archive)),
            weights=probabilities,
            k=1
        )[0]

        center_x = centers_x[selected_coordinate_index]
        center_y = centers_y[selected_coordinate_index]

        if len(same_dimension_archive) <= 1:

            sigma_x = AREA_RADIUS * 0.2
            sigma_y = AREA_RADIUS * 0.2

            flops.add("sampling", 2)

        else:

            sigma_x = (
                XI
                * sum(abs(x - center_x) for x in centers_x)
                / len(centers_x)
            )

            sigma_y = (
                XI
                * sum(abs(y - center_y) for y in centers_y)
                / len(centers_y)
            )

            flops.add(
                "sampling",
                2 * len(same_dimension_archive) + 4
            )

            flops.archive_statistics += 2

            if sigma_x <= EPS:
                sigma_x = AREA_RADIUS * 0.2
                flops.add("sampling", 1)

            if sigma_y <= EPS:
                sigma_y = AREA_RADIUS * 0.2
                flops.add("sampling", 1)

        sigma_x = max(sigma_x, EPS)
        sigma_y = max(sigma_y, EPS)

        nx = rand.gauss(center_x, sigma_x)
        ny = rand.gauss(center_y, sigma_y)

        distance_squared = nx * nx + ny * ny

        flops.add("sampling", 3)

        if distance_squared > AREA_RADIUS_SQUARED:

            factor = AREA_RADIUS / sqrt(distance_squared)

            nx *= factor
            ny *= factor

            flops.add("sampling", 3)
            flops.boundary_corrections += 1

        new_candidate.append((nx, ny))

        flops.archive_selections += 1

    return new_candidate


# ============================================================
# 15. PARETO DOMINANCE
# ============================================================

def dominates(a, b):

    no_worse = (
        a["sp"] >= b["sp"]
        and a["coverage"] >= b["coverage"]
        and a["num_servers"] <= b["num_servers"]
    )

    strictly_better = (
        a["sp"] > b["sp"]
        or a["coverage"] > b["coverage"]
        or a["num_servers"] < b["num_servers"]
    )

    return no_worse and strictly_better


def extract_non_dominated_solutions(candidates):

    pareto_solutions = []

    for candidate in candidates:

        dominated = False

        for other in candidates:

            if other is candidate:
                continue

            if dominates(other, candidate):
                dominated = True
                break

        if not dominated:
            pareto_solutions.append(candidate)

    return pareto_solutions


# ============================================================
# 16. CSV EXPORT
# ============================================================

def export_candidates_csv(candidates, filepath):

    fieldnames = [
        "Fitness",
        "SP",
        "SR",
        "Coverage",
        "GatewayCount",
        "CostScore",
        "GatewayPositions"
    ]

    with open(filepath, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for candidate in candidates:

            writer.writerow({
                "Fitness": candidate["fitness"],
                "SP": candidate["sp"],
                "SR": candidate["sr"],
                "Coverage": candidate["coverage"],
                "GatewayCount": candidate["num_servers"],
                "CostScore": candidate["cost_score"],
                "GatewayPositions": json.dumps(
                    candidate["candidate"]
                )
            })


def export_convergence_csv(data, filepath):

    fieldnames = [
        "Iteration",
        "InvalidSolutions",
        "AverageFitness",
        "BestFitness"
    ]

    with open(filepath, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for item in data:

            writer.writerow({
                "Iteration": item["iteration"],
                "InvalidSolutions": item["invalid"],
                "AverageFitness": item["average_fitness"],
                "BestFitness": item["best_fitness"]
            })


# ============================================================
# 17. INITIALIZE ACOR ARCHIVE
# ============================================================

def initialize_archive():

    archive = []

    for _ in range(ARCHIVE_SIZE):

        num_servers = rand.randint(
            MIN_SERVERS,
            MAX_SERVERS
        )

        candidate = random_candidate(num_servers)

        result = evaluate_candidate(candidate)

        if result is not None:
            archive.append(result)

    archive.sort(
        key=lambda x: x["fitness"],
        reverse=True
    )

    return archive


# ============================================================
# 18. MAIN ACOR RUN
# ============================================================

start_time_total = time.time()

all_evaluated_candidates = []
convergence_data = []

archive = initialize_archive()

all_evaluated_candidates.extend(archive)

best_overall = (
    max(archive, key=lambda x: x["fitness"])
    if archive
    else None
)

best_fit_so_far = (
    best_overall["fitness"]
    if best_overall is not None
    else None
)

no_improve_count = 0

output_file = os.path.join(
    OUTPUT_DIR,
    f"{RUN_ID}.txt"
)

with open(output_file, "w", encoding="utf-8") as f:

    f.write("ACOR OPTIMIZATION RUN\n")
    f.write("=============================\n")
    f.write(f"Random Seed: {RNG_SEED}\n")
    f.write(f"Weight Configuration: {WEIGHT_LABEL}\n")
    f.write(f"W_SP: {W_SP}\n")
    f.write(f"W_COVERAGE: {W_COVERAGE}\n")
    f.write(f"W_COST: {W_COST}\n")
    f.write(f"Minimum Coverage: {MIN_COVERAGE}\n")
    f.write(f"Gateway Range: {MIN_SERVERS}-{MAX_SERVERS}\n")
    f.write(f"Number of Ants: {NUM_ANTS}\n")
    f.write(f"Archive Size: {ARCHIVE_SIZE}\n")
    f.write(f"Maximum Iterations: {NUM_ITERATIONS}\n")
    f.write(f"Start Time: {time.ctime()}\n\n")

    # --------------------------------------------------------
    # ITERATIONS
    # --------------------------------------------------------

    for iteration in range(1, NUM_ITERATIONS + 1):

        start_time_iteration = time.time()
        iteration_flops_before = flops.total

        evaluated = []
        invalid_count = 0

        f.write(
            f"\n========== Iteration {iteration} ==========\n"
        )

        # ----------------------------------------------------
        # ANT GENERATION AND EVALUATION
        # ----------------------------------------------------

        for ant in range(1, NUM_ANTS + 1):

            start_time_candidate = time.time()
            candidate_flops_before = flops.total

            candidate = sample_candidate_from_archive(archive)

            result = evaluate_candidate(candidate)

            elapsed_candidate = (
                time.time() - start_time_candidate
            )

            candidate_flops = (
                flops.total - candidate_flops_before
            )

            f.write(f"\nAnt {ant}:\n")
            f.write(f"  Gateway count: {len(candidate)}\n")

            for j, (x, y) in enumerate(candidate):

                f.write(
                    f"  Gateway {j + 1}: "
                    f"({x:.4f}, {y:.4f})\n"
                )

            if result is not None:

                evaluated.append(result)
                all_evaluated_candidates.append(result)

                f.write(f"  SR: {result['sr']:.6f}\n")
                f.write(f"  SP: {result['sp']:.6f}\n")
                f.write(f"  Coverage: {result['coverage']:.6f}\n")
                f.write(f"  Cost Score: {result['cost_score']:.6f}\n")
                f.write(f"  Fitness: {result['fitness']:.6f}\n")

                if result["sf_counts"]:

                    f.write("  SF distribution by gateway:\n")

                    for server_id in sorted(result["sf_counts"]):

                        sf_values = []

                        for sf in range(7, 13):

                            count = result["sf_counts"][
                                server_id
                            ].get(sf, 0)

                            sf_values.append(f"SF{sf}={count}")

                        f.write(
                            f"    Server[{server_id}]: "
                            + ", ".join(sf_values)
                            + "\n"
                        )

                if result["gateway_hosts"]:

                    f.write("  Gateway connected hosts:\n")

                    for server_id in sorted(result["gateway_hosts"]):

                        f.write(
                            f"    Server[{server_id}]: "
                            f"{result['gateway_hosts'][server_id]}\n"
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

            else:

                invalid_count += 1

                f.write(
                    "  Invalid candidate "
                    "(coverage below 85% or simulation failure).\n"
                )

            f.write(
                f"  Time taken: {elapsed_candidate:.2f}s\n"
            )

            f.write(
                f"  Analytical ACOR FLOPs: {candidate_flops}\n"
            )

            f.flush()

        # ----------------------------------------------------
        # ITERATION METRICS
        # ----------------------------------------------------

        valid_fitness = [
            x["fitness"]
            for x in evaluated
        ]

        if valid_fitness:

            generation_best = max(valid_fitness)

            generation_average = (
                sum(valid_fitness) / len(valid_fitness)
            )

            flops.add(
                "bookkeeping",
                max(0, len(valid_fitness) - 1) + 1
            )

        else:

            generation_best = 0.0
            generation_average = 0.0

        convergence_data.append({
            "iteration": iteration,
            "invalid": invalid_count,
            "average_fitness": generation_average,
            "best_fitness": generation_best
        })

        f.write("\n--- Iteration Metrics ---\n")
        f.write(f"Invalid solutions: {invalid_count}\n")
        f.write(f"Average fitness: {generation_average:.10f}\n")
        f.write(f"Best fitness: {generation_best:.10f}\n")

        # ----------------------------------------------------
        # UPDATE GLOBAL BEST
        # ----------------------------------------------------

        if evaluated:

            iteration_best = max(
                evaluated,
                key=lambda x: x["fitness"]
            )

            if (
                best_overall is None
                or iteration_best["fitness"] > best_overall["fitness"]
            ):
                best_overall = iteration_best

            if best_fit_so_far is None:

                best_fit_so_far = iteration_best["fitness"]
                no_improve_count = 0

            else:

                flops.add("bookkeeping", 2)
                flops.termination_checks += 1

                if (
                    iteration_best["fitness"]
                    >
                    best_fit_so_far * (1 + IMPROVEMENT_THRESHOLD)
                ):

                    best_fit_so_far = iteration_best["fitness"]
                    no_improve_count = 0

                else:

                    no_improve_count += 1

        # ----------------------------------------------------
        # ARCHIVE UPDATE
        # ----------------------------------------------------

        combined_archive = archive + evaluated

        combined_archive.sort(
            key=lambda x: x["fitness"],
            reverse=True
        )

        archive = combined_archive[:ARCHIVE_SIZE]

        # ----------------------------------------------------
        # ITERATION RUNTIME AND FLOPS
        # ----------------------------------------------------

        iteration_flops = flops.total - iteration_flops_before

        elapsed_iteration = (
            time.time() - start_time_iteration
        )

        f.write(
            f"\nIteration time: {elapsed_iteration:.2f}s\n"
        )

        f.write(
            f"Iteration FLOPs: {iteration_flops}\n"
        )

        # ----------------------------------------------------
        # EARLY TERMINATION
        # ----------------------------------------------------

        if no_improve_count >= EARLY_STOP_GENERATIONS:

            f.write(
                "\nTermination: No improvement greater than "
                "0.5% for 5 consecutive iterations.\n"
            )

            break

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    elapsed_total = time.time() - start_time_total

    pareto_solutions = extract_non_dominated_solutions(
        all_evaluated_candidates
    )

    f.write("\n=============================\n")
    f.write("CONVERGENCE DATA\n")
    f.write("=============================\n")

    f.write(
        "Iteration,InvalidSolutions,AverageFitness,BestFitness\n"
    )

    for item in convergence_data:

        f.write(
            f"{item['iteration']},"
            f"{item['invalid']},"
            f"{item['average_fitness']:.10f},"
            f"{item['best_fitness']:.10f}\n"
        )

    # --------------------------------------------------------
    # BEST SOLUTION
    # --------------------------------------------------------

    if best_overall is not None:

        f.write("\n=============================\n")
        f.write("BEST OVERALL SOLUTION\n")
        f.write("=============================\n")

        f.write(f"Fitness: {best_overall['fitness']:.6f}\n")
        f.write(f"SR: {best_overall['sr']:.6f}\n")
        f.write(f"SP: {best_overall['sp']:.6f}\n")
        f.write(f"Coverage: {best_overall['coverage']:.6f}\n")
        f.write(f"Gateway Count: {best_overall['num_servers']}\n")
        f.write(f"Cost Score: {best_overall['cost_score']:.6f}\n")

        f.write("Gateway positions:\n")

        for j, (x, y) in enumerate(best_overall["candidate"]):

            f.write(
                f"  Gateway {j + 1}: "
                f"({x:.4f}, {y:.4f})\n"
            )

    else:

        f.write("\nNo valid solution found.\n")

    # --------------------------------------------------------
    # PARETO SOLUTIONS
    # --------------------------------------------------------

    f.write("\n=============================\n")
    f.write("PARETO NON-DOMINATED SOLUTIONS\n")
    f.write("=============================\n")

    f.write(
        f"Number of non-dominated solutions: "
        f"{len(pareto_solutions)}\n"
    )

    for i, solution in enumerate(pareto_solutions, 1):

        f.write(
            f"\nSolution {i}:\n"
            f"  SP: {solution['sp']:.6f}\n"
            f"  Coverage: {solution['coverage']:.6f}\n"
            f"  Gateway count: {solution['num_servers']}\n"
            f"  Fitness: {solution['fitness']:.6f}\n"
        )

    # --------------------------------------------------------
    # FLOP BREAKDOWN
    # --------------------------------------------------------

    f.write("\n=============================\n")
    f.write("ANALYTICAL FLOP BREAKDOWN\n")
    f.write("=============================\n")

    f.write(f"Initialization FLOPs: {flops.initialization_flops}\n")
    f.write(f"Coverage FLOPs: {flops.coverage_flops}\n")
    f.write(f"Selection FLOPs: {flops.selection_flops}\n")
    f.write(f"Sampling FLOPs: {flops.sampling_flops}\n")
    f.write(f"Fitness-processing FLOPs: {flops.fitness_flops}\n")
    f.write(f"Bookkeeping FLOPs: {flops.bookkeeping_flops}\n")
    f.write(f"TOTAL ACOR FLOPs: {flops.total}\n")

    # --------------------------------------------------------
    # FLOP EVENT STATISTICS
    # --------------------------------------------------------

    f.write("\n=============================\n")
    f.write("FLOP EVENT STATISTICS\n")
    f.write("=============================\n")

    f.write(f"Distance evaluations: {flops.distance_evaluations}\n")
    f.write(f"Archive statistics calculations: {flops.archive_statistics}\n")
    f.write(f"Probability calculations: {flops.probability_calculations}\n")
    f.write(f"Archive selections: {flops.archive_selections}\n")
    f.write(f"Boundary corrections: {flops.boundary_corrections}\n")
    f.write(f"Valid evaluations: {flops.valid_evaluations}\n")
    f.write(f"Invalid evaluations: {flops.invalid_evaluations}\n")
    f.write(f"Termination checks: {flops.termination_checks}\n")

    # --------------------------------------------------------
    # METHODOLOGICAL NOTES
    # --------------------------------------------------------

    f.write(f"\nTotal ACOR runtime: {elapsed_total:.2f}s\n")

    f.write("\nObjective function:\n")

    f.write(
        "Fitness = W_SP * SP + W_COVERAGE * Coverage "
        "+ W_COST * CostScore\n"
    )

    f.write(
        "CostScore = (MAX_SERVERS - GatewayCount) "
        "/ (MAX_SERVERS - MIN_SERVERS)\n"
    )

    f.write(
        f"The optimization searches gateway counts from "
        f"{MIN_SERVERS} to {MAX_SERVERS}.\n"
    )

    f.write(
        f"Candidates with coverage below "
        f"{MIN_COVERAGE * 100:.0f}% are rejected before "
        "OMNeT++ execution.\n"
    )

    f.write(
        "Candidates with failed simulations or missing "
        "SR/SP results are discarded.\n"
    )

    f.write(
        "The Pareto objectives are to maximize SP, "
        "maximize coverage, and minimize gateway count.\n"
    )

    f.write(
        "ACOR uses archive-based probabilistic selection "
        "and Gaussian sampling. Gateway count is selected "
        "from the archive and can be changed using the "
        "gateway-count mutation operator.\n"
    )

    f.write(
        "Measured runtime includes Python optimization "
        "operations, OMNeT++ execution, and process overhead.\n"
    )

    f.write(
        "Analytical FLOPs represent counted floating-point "
        "operations in the Python optimization logic. "
        "OMNeT++ computation is excluded.\n"
    )


# ============================================================
# 19. EXPORT RUN-SPECIFIC CSV FILES
# ============================================================

run_pareto = extract_non_dominated_solutions(
    all_evaluated_candidates
)

export_candidates_csv(
    all_evaluated_candidates,
    os.path.join(
        OUTPUT_DIR,
        f"{RUN_ID}_all_evaluated_candidates.csv"
    )
)

export_candidates_csv(
    run_pareto,
    os.path.join(
        OUTPUT_DIR,
        f"{RUN_ID}_non_dominated_solutions.csv"
    )
)

export_convergence_csv(
    convergence_data,
    os.path.join(
        OUTPUT_DIR,
        f"{RUN_ID}_convergence.csv"
    )
)


# ============================================================
# 20. FINAL CONSOLE OUTPUT
# ============================================================

print("\nACOR RUN COMPLETED")

print("Seed:", RNG_SEED)
print("Weights:", WEIGHT_LABEL)

print("Valid evaluations:", flops.valid_evaluations)
print("Invalid evaluations:", flops.invalid_evaluations)
print("Total ACOR FLOPs:", flops.total)
print("Total runtime:", f"{elapsed_total:.2f}s")

if best_overall is not None:

    print("Best fitness:", f"{best_overall['fitness']:.6f}")
    print("Best SP:", f"{best_overall['sp']:.6f}")
    print("Best coverage:", f"{best_overall['coverage']:.6f}")
    print("Best gateway count:", best_overall["num_servers"])

else:

    print("No valid solution was found.")

print("Pareto solutions:", len(run_pareto))
print("Output folder:", OUTPUT_DIR)