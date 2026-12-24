import os
import re
import csv
import subprocess
import random
import sys
import math
import time
from math import cos, sin, pi, sqrt


# ============================================================
# 1. USER PATHS AND SETTINGS
# ============================================================

SIM_DIR = (
    r"D:\Alaa\Omnet\omnetpp-5.2-src-windows"
    r"\omnetpp-5.2\samples\LoRaSimFINAL"
)

EXE_PATH = os.path.join(SIM_DIR, "LoRaSimFinal.exe")
INI_PATH = os.path.join(SIM_DIR, "omnetpp_run.ini")
CONFIG_NAME = "LoRaSim-MinimalTopology"
HOSTS_FILE = os.path.join(SIM_DIR, "hosts_positions.txt")


# ============================================================
# 2. OUTPUT DIRECTORY
# ============================================================

# The optimizer must provide:
#   1. Random seed
#   2. Output directory
#   3. SP weight
#   4. Coverage weight
#   5. Gateway-cost weight

if len(sys.argv) != 6:
    raise SystemExit(
        "Usage: python PSO.py <seed> <output_folder> "
        "<W_SP> <W_COVERAGE> <W_COST>"
    )

OUTPUT_DIR = sys.argv[2]
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONFIGURATION_LABEL = os.path.basename(
    os.path.normpath(OUTPUT_DIR)
)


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
# 4. RANDOM SEED AND FITNESS WEIGHTS
# ============================================================

RNG_SEED = int(sys.argv[1])

W_SP = float(sys.argv[3])
W_C = float(sys.argv[4])
W_COST = float(sys.argv[5])

if min(W_SP, W_C, W_COST) < 0:
    raise ValueError("Fitness weights must be non-negative.")

if not math.isclose(W_SP + W_C + W_COST, 1.0, abs_tol=1e-6):
    raise ValueError("Fitness weights must sum to 1.")

rand = random.Random(RNG_SEED)

WEIGHT_LABEL = (
    f"SP{W_SP:.2f}_C{W_C:.2f}_Cost{W_COST:.2f}"
)

RUN_ID = f"Seed{RNG_SEED}_{CONFIGURATION_LABEL}"


# ============================================================
# 5. PSO PARAMETERS
# ============================================================

AREA_RADIUS = 6333.83
AREA_RADIUS_SQUARED = AREA_RADIUS ** 2

NUM_PARTICLES = 15
MAX_ITERATIONS = 15

W = 0.7
C1 = 1.5
C2 = 1.5

MIN_SERVERS = 3
MAX_SERVERS = 5

MIN_COVERAGE = 0.85

GATEWAY_COUNT_MUTATION_RATE = 0.20

COST_DENOMINATOR = MAX_SERVERS - MIN_SERVERS


# ============================================================
# 6. ANALYTICAL FLOP COUNTER
# ============================================================

class FLOPCounter:

    def __init__(self):

        self.total = 0

        self.initialization_flops = 0
        self.coverage_flops = 0
        self.velocity_position_flops = 0
        self.fitness_flops = 0
        self.bookkeeping_flops = 0

        self.distance_evaluations = 0
        self.boundary_corrections = 0
        self.gateway_count_mutations = 0

        self.valid_evaluations = 0
        self.invalid_evaluations = 0
        self.termination_checks = 0

    def add_initialization(self, n):
        self.total += n
        self.initialization_flops += n

    def add_coverage(self, n):
        self.total += n
        self.coverage_flops += n

    def add_velocity_position(self, n):
        self.total += n
        self.velocity_position_flops += n

    def add_fitness(self, n):
        self.total += n
        self.fitness_flops += n

    def add_bookkeeping(self, n):
        self.total += n
        self.bookkeeping_flops += n


# ============================================================
# 7. RANDOM INITIALIZATION
# ============================================================

def sample_point_in_circle(
    rng,
    radius,
    flops,
    category="initialization"
):

    r = radius * sqrt(rng.random())

    if category == "initialization":
        flops.add_initialization(1)
    else:
        flops.add_velocity_position(1)

    theta = rng.uniform(0, 2 * pi)

    x = r * cos(theta)

    if category == "initialization":
        flops.add_initialization(1)
    else:
        flops.add_velocity_position(1)

    y = r * sin(theta)

    if category == "initialization":
        flops.add_initialization(1)
    else:
        flops.add_velocity_position(1)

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


def random_particle(flops):

    num_servers = rand.randint(
        MIN_SERVERS,
        MAX_SERVERS
    )

    return random_candidate(
        num_servers,
        flops
    )


def zero_velocity(num_servers):

    return [
        (0.0, 0.0)
        for _ in range(num_servers)
    ]


# ============================================================
# 8. VARIABLE-DIMENSION REFERENCE ALIGNMENT
# ============================================================

def align_reference(
    reference,
    current_position
):

    """
    Aligns a personal-best or global-best solution with the
    current particle's gateway count.

    Existing coordinates are matched by index.

    If the reference has fewer gateways, the current particle's
    coordinates are used for the missing dimensions. This makes
    the corresponding attraction component zero.

    The original reference solution is never modified.
    """

    if reference is None:
        return [
            tuple(point)
            for point in current_position
        ]

    aligned = []

    for i in range(len(current_position)):

        if i < len(reference):

            aligned.append(
                tuple(reference[i])
            )

        else:

            aligned.append(
                tuple(current_position[i])
            )

    return aligned


# ============================================================
# 9. GATEWAY COUNT MUTATION
# ============================================================

def mutate_gateway_count(
    position,
    velocity,
    flops
):

    if rand.random() >= GATEWAY_COUNT_MUTATION_RATE:
        return position, velocity

    can_add = len(position) < MAX_SERVERS
    can_remove = len(position) > MIN_SERVERS

    if not can_add and not can_remove:
        return position, velocity

    if can_add and can_remove:
        add_gateway = rand.random() < 0.5
    else:
        add_gateway = can_add

    position = list(position)
    velocity = list(velocity)

    if add_gateway:

        new_gateway = sample_point_in_circle(
            rand,
            AREA_RADIUS,
            flops,
            category="velocity_position"
        )

        position.append(new_gateway)
        velocity.append((0.0, 0.0))

    else:

        remove_index = rand.randrange(len(position))

        position.pop(remove_index)
        velocity.pop(remove_index)

    flops.gateway_count_mutations += 1

    return position, velocity


# ============================================================
# 10. OMNeT++ INI GENERATION
# ============================================================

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
        "(auto-generated by PSO) ---\n"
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


# ============================================================
# 11. RUN OMNeT++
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
# 12. LOAD HOST POSITIONS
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


# ============================================================
# 13. COVERAGE CHECK
# ============================================================

def covers_point(
    candidate,
    px,
    py,
    flops
):

    for sx, sy in candidate:

        dx = sx - px
        dy = sy - py

        dx2 = dx * dx
        dy2 = dy * dy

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

    covered_hosts = 0
    total_hosts = len(hosts)

    if total_hosts == 0:
        return 0.0

    for hx, hy in hosts:

        if covers_point(
            candidate,
            hx,
            hy,
            flops
        ):

            covered_hosts += 1

    flops.add_coverage(1)

    return covered_hosts / total_hosts


# ============================================================
# 14. PARSE OMNeT++ OUTPUT
# ============================================================

def parse_simulation_output(out):

    sr_vals = [
        float(x)
        for x in re.findall(
            r"totalSuccessRate\s*=\s*"
            r"([0-9eE+\-.]+)",
            out
        )
    ]

    sp_vals = [
        float(x)
        for x in re.findall(
            r"totalSuccessProb\s*=\s*"
            r"([0-9eE+\-.]+)",
            out
        )
    ]

    # --------------------------------------------------------
    # SF DISTRIBUTION
    # --------------------------------------------------------

    sf_counts = {}

    sf_pattern = re.compile(
        r"Server\[(\d+)\]:\s*"
        r"Number of connected hosts at SF"
        r"(7|8|9|10|11|12)\s*=\s*(\d+)",
        re.IGNORECASE
    )

    for match in sf_pattern.finditer(out):

        server_id = int(match.group(1))
        sf = int(match.group(2))
        count = int(match.group(3))

        if server_id not in sf_counts:
            sf_counts[server_id] = {}

        sf_counts[server_id][sf] = count

    # --------------------------------------------------------
    # GATEWAY CONNECTED HOSTS
    # --------------------------------------------------------

    gateway_hosts = {}

    gateway_pattern = re.compile(
        r"Server\[(\d+)\]:\s*"
        r"Number of connected hosts\s*=\s*(\d+)",
        re.IGNORECASE
    )

    for match in gateway_pattern.finditer(out):

        server_id = int(match.group(1))
        count = int(match.group(2))

        gateway_hosts[server_id] = count

    # --------------------------------------------------------
    # UNCOVERED HOSTS
    # --------------------------------------------------------

    uncovered_match = re.search(
        r"Number of hosts not covered "
        r"by any server:\s*(\d+)",
        out,
        re.IGNORECASE
    )

    uncovered_hosts = (
        int(uncovered_match.group(1))
        if uncovered_match
        else None
    )

    # --------------------------------------------------------
    # COLLISIONS
    # --------------------------------------------------------

    collision_patterns = [
        r"totalCollisionCounter\s*=\s*([0-9eE+\-.]+)",
        r"totalCollisionCount\s*=\s*([0-9eE+\-.]+)",
        r"collisionCounter\s*=\s*([0-9eE+\-.]+)",
        r"collisionCount\s*=\s*([0-9eE+\-.]+)",
        r"totalCollisions\s*=\s*([0-9eE+\-.]+)"
    ]

    packet_collisions = None

    for pattern in collision_patterns:

        collision_match = re.search(
            pattern,
            out,
            re.IGNORECASE
        )

        if collision_match:

            packet_collisions = float(
                collision_match.group(1)
            )

            break

    # --------------------------------------------------------
    # SUCCESS RATE
    # --------------------------------------------------------

    sr = sum(sr_vals) if sr_vals else None

    # --------------------------------------------------------
    # SUCCESS PROBABILITY
    # --------------------------------------------------------

    sp = (
        sum(sp_vals) / len(sp_vals)
        if sp_vals
        else None
    )

    return {
        "sr": sr,
        "sp": sp,

        "sr_count": len(sr_vals),
        "sp_count": len(sp_vals),

        "sf_counts": sf_counts,
        "gateway_hosts": gateway_hosts,
        "uncovered_hosts": uncovered_hosts,
        "packet_collisions": packet_collisions
    }


# ============================================================
# 15. COST SCORE AND WEIGHTED FITNESS
# ============================================================

def calculate_cost_score(num_servers):

    return (
        MAX_SERVERS - num_servers
    ) / COST_DENOMINATOR


def calculate_fitness(
    sp,
    coverage,
    num_servers,
    flops
):

    cost_score = calculate_cost_score(
        num_servers
    )

    # Cost score calculation: subtraction and division.
    flops.add_fitness(2)

    # Three multiplications and two additions.
    fitness = (
        W_SP * sp
        + W_C * coverage
        + W_COST * cost_score
    )

    flops.add_fitness(5)

    return fitness, cost_score


# ============================================================
# 16. CANDIDATE EVALUATION
# ============================================================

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

    # --------------------------------------------------------
    # MINIMUM COVERAGE CONSTRAINT
    # --------------------------------------------------------

    if coverage < MIN_COVERAGE:

        flops.invalid_evaluations += 1

        return None

    # --------------------------------------------------------
    # RUN OMNeT++
    # --------------------------------------------------------

    tmp_ini = os.path.join(
        SIM_DIR,
        "PSO_run.ini"
    )

    write_ini_with_candidate(
        candidate,
        INI_PATH,
        tmp_ini
    )

    code, out, err = run_omnet_with_ini(
        tmp_ini
    )

    result = parse_simulation_output(out)

    # --------------------------------------------------------
    # INVALID SIMULATION
    # --------------------------------------------------------

    if (
        code != 0
        or result["sr"] is None
        or result["sp"] is None
        or not math.isfinite(result["sr"])
        or not math.isfinite(result["sp"])
    ):

        flops.invalid_evaluations += 1

        return None

    # --------------------------------------------------------
    # FLOPs FOR SR AND SP PROCESSING
    # --------------------------------------------------------

    if result["sr_count"] > 1:

        flops.add_fitness(
            result["sr_count"] - 1
        )

    if result["sp_count"] > 1:

        flops.add_fitness(
            result["sp_count"] - 1
        )

    if result["sp_count"] > 0:

        flops.add_fitness(1)

    # --------------------------------------------------------
    # WEIGHTED FITNESS
    # --------------------------------------------------------

    fit, cost_score = calculate_fitness(
        result["sp"],
        coverage,
        len(candidate),
        flops
    )

    flops.valid_evaluations += 1

    result["coverage"] = coverage
    result["cost_score"] = cost_score
    result["num_servers"] = len(candidate)
    result["fit"] = fit

    return result


# ============================================================
# 17. PSO VELOCITY AND POSITION UPDATE
# ============================================================

def update_particle(
    pos,
    vel,
    pbest,
    gbest,
    flops
):

    new_pos = []
    new_vel = []

    aligned_pbest = align_reference(
        pbest,
        pos
    )

    aligned_gbest = align_reference(
        gbest,
        pos
    )

    for i in range(len(pos)):

        x, y = pos[i]
        vx, vy = vel[i]

        px, py = aligned_pbest[i]
        gx, gy = aligned_gbest[i]

        r1 = rand.random()
        r2 = rand.random()

        # ----------------------------------------------------
        # COGNITIVE COMPONENT
        # ----------------------------------------------------

        cognitive_x = C1 * r1 * (px - x)
        cognitive_y = C1 * r1 * (py - y)

        flops.add_velocity_position(6)

        # ----------------------------------------------------
        # SOCIAL COMPONENT
        # ----------------------------------------------------

        social_x = C2 * r2 * (gx - x)
        social_y = C2 * r2 * (gy - y)

        if gbest is not None:
            flops.add_velocity_position(6)

        # ----------------------------------------------------
        # VELOCITY UPDATE
        # ----------------------------------------------------

        vx_new = (
            W * vx
            + cognitive_x
            + social_x
        )

        vy_new = (
            W * vy
            + cognitive_y
            + social_y
        )

        flops.add_velocity_position(6)

        # ----------------------------------------------------
        # POSITION UPDATE
        # ----------------------------------------------------

        x_new = x + vx_new
        y_new = y + vy_new

        flops.add_velocity_position(2)

        # ----------------------------------------------------
        # BOUNDARY CHECK
        # ----------------------------------------------------

        x_squared = x_new * x_new
        y_squared = y_new * y_new

        d2 = x_squared + y_squared

        flops.add_velocity_position(3)

        # ----------------------------------------------------
        # BOUNDARY CORRECTION
        # ----------------------------------------------------

        if d2 > AREA_RADIUS_SQUARED:

            factor = AREA_RADIUS / sqrt(d2)

            flops.add_velocity_position(1)

            x_new *= factor
            y_new *= factor

            flops.add_velocity_position(2)

            flops.boundary_corrections += 1

        new_pos.append(
            (x_new, y_new)
        )

        new_vel.append(
            (vx_new, vy_new)
        )

    return new_pos, new_vel


# ============================================================
# 18. NON-DOMINATED SOLUTIONS
# ============================================================

def extract_non_dominated_solutions(solutions):

    non_dominated = []

    for candidate in solutions:

        dominated = False

        for other in solutions:

            if other is candidate:
                continue

            no_worse = (
                other["sp"] >= candidate["sp"]
                and other["coverage"] >= candidate["coverage"]
                and other["num_servers"] <= candidate["num_servers"]
            )

            strictly_better = (
                other["sp"] > candidate["sp"]
                or other["coverage"] > candidate["coverage"]
                or other["num_servers"] < candidate["num_servers"]
            )

            if no_worse and strictly_better:

                dominated = True
                break

        if not dominated:
            non_dominated.append(candidate)

    return non_dominated


def format_gateway_positions(candidate):

    return "; ".join(
        f"({x:.4f},{y:.4f})"
        for x, y in candidate
    )


# ============================================================
# 19. PER-RUN PARETO EXPORT
# ============================================================

def export_run_pareto(
    archive,
    output_dir
):

    pareto = extract_non_dominated_solutions(
        archive
    )

    output_path = os.path.join(
        output_dir,
        f"PSO_{RUN_ID}_non_dominated_solutions.csv"
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "SP",
            "Coverage",
            "GatewayCount",
            "CostScore",
            "WeightedFitness",
            "GatewayPositions"
        ])

        for item in pareto:

            writer.writerow([
                item["sp"],
                item["coverage"],
                item["num_servers"],
                item["cost_score"],
                item["fit"],
                format_gateway_positions(
                    item["candidate"]
                )
            ])

    return output_path


# ============================================================
# 20. COMBINED ARCHIVE
# ============================================================

COMBINED_ARCHIVE_PATH = os.path.join(
    OUTPUT_DIR,
    "PSO_all_evaluated_candidates.csv"
)

RUN_SUMMARY_PATH = os.path.join(
    OUTPUT_DIR,
    "PSO_Run_Summary.csv"
)


def load_combined_archive():

    if not os.path.exists(COMBINED_ARCHIVE_PATH):
        return []

    records = []

    with open(
        COMBINED_ARCHIVE_PATH,
        "r",
        newline="",
        encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            records.append({
                "run_id": row["RunID"],
                "seed": int(row["Seed"]),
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
    archive
):

    existing = load_combined_archive()

    # Replace the previous entry for this exact run.
    existing = [
        item
        for item in existing
        if item["run_id"] != RUN_ID
    ]

    for item in archive:

        existing.append({
            "run_id": RUN_ID,
            "seed": RNG_SEED,
            "weights": WEIGHT_LABEL,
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
        COMBINED_ARCHIVE_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "RunID",
            "Seed",
            "Weights",
            "SP",
            "Coverage",
            "GatewayCount",
            "CostScore",
            "WeightedFitness",
            "GatewayPositions"
        ])

        for item in existing:

            writer.writerow([
                item["run_id"],
                item["seed"],
                item["weights"],
                item["sp"],
                item["coverage"],
                item["num_servers"],
                item["cost_score"],
                item["fit"],
                item["candidate"]
            ])


def export_combined_pareto():

    records = load_combined_archive()

    pareto = extract_non_dominated_solutions(
        records
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        "PSO_combined_non_dominated_solutions.csv"
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "RunID",
            "Seed",
            "Weights",
            "SP",
            "Coverage",
            "GatewayCount",
            "CostScore",
            "WeightedFitness",
            "GatewayPositions"
        ])

        for item in pareto:

            writer.writerow([
                item["run_id"],
                item["seed"],
                item["weights"],
                item["sp"],
                item["coverage"],
                item["num_servers"],
                item["cost_score"],
                item["fit"],
                item["candidate"]
            ])

    return output_path


def export_run_summary(
    best_metrics,
    elapsed_seconds,
    flops_counter,
    pareto_count,
    iterations_completed
):
    summary_row = {
        "RunID": RUN_ID,
        "Algorithm": "PSO",
        "Seed": RNG_SEED,
        "Configuration": CONFIGURATION_LABEL,
        "W_SP": W_SP,
        "W_COVERAGE": W_C,
        "W_COST": W_COST,
        "Best_SP": best_metrics["sp"] if best_metrics else "",
        "Best_SR": best_metrics["sr"] if best_metrics else "",
        "Best_Coverage": best_metrics["coverage"] if best_metrics else "",
        "Gateway_Count": best_metrics["num_servers"] if best_metrics else "",
        "Cost_Score": best_metrics["cost_score"] if best_metrics else "",
        "Weighted_Fitness": best_metrics["fit"] if best_metrics else "",
        "Runtime_s": elapsed_seconds,
        "FLOPs": flops_counter.total,
        "Valid_Evaluations": flops_counter.valid_evaluations,
        "Invalid_Evaluations": flops_counter.invalid_evaluations,
        "Pareto_Solutions": pareto_count,
        "Iterations_Completed": iterations_completed
    }

    fieldnames = list(summary_row.keys())
    existing_rows = []

    if os.path.exists(RUN_SUMMARY_PATH):
        with open(
            RUN_SUMMARY_PATH,
            "r",
            newline="",
            encoding="utf-8"
        ) as f:
            reader = csv.DictReader(f)
            existing_rows = [
                row for row in reader
                if row.get("RunID") != RUN_ID
            ]

    with open(
        RUN_SUMMARY_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(existing_rows)
        writer.writerow(summary_row)

    return RUN_SUMMARY_PATH


# ============================================================
# 21. MAIN PSO
# ============================================================

start_time_total = time.time()

flops = FLOPCounter()

print("\n==========================================")
print("Running Variable-Gateway PSO")
print("==========================================")
print(f"Seed: {RNG_SEED}")
print(f"Weights: {WEIGHT_LABEL}")
print(f"Gateway range: {MIN_SERVERS}-{MAX_SERVERS}")
print("==========================================\n")


# ============================================================
# INITIAL POPULATION
# ============================================================

particles = [
    random_particle(flops)
    for _ in range(NUM_PARTICLES)
]

velocities = [
    zero_velocity(len(particle))
    for particle in particles
]


# ============================================================
# PERSONAL BEST
# ============================================================

pbest = [
    [
        tuple(point)
        for point in particle
    ]
    for particle in particles
]

pbest_fit = [
    None
    for _ in range(NUM_PARTICLES)
]


# ============================================================
# GLOBAL BEST
# ============================================================

gbest = None
gbest_fit = None
gbest_metrics = None


# ============================================================
# TERMINATION
# ============================================================

no_improve_count = 0
best_fit_so_far = None


# ============================================================
# CONVERGENCE DATA
# ============================================================

convergence_invalid = []
convergence_average_fitness = []
convergence_best_fitness = []


# ============================================================
# VALID CANDIDATE ARCHIVE
# ============================================================

archive = []


# ============================================================
# OUTPUT FILE
# ============================================================

output_file = os.path.join(
    OUTPUT_DIR,
    f"PSO_seed_{RNG_SEED}_{WEIGHT_LABEL}.txt"
)

with open(
    output_file,
    "w",
    encoding="utf-8"
) as f:

    f.write("VARIABLE-GATEWAY PSO RUN\n")
    f.write("========================\n\n")

    f.write(f"Random Seed: {RNG_SEED}\n")
    f.write(f"Fitness Weights: {WEIGHT_LABEL}\n")
    f.write(f"Minimum Gateways: {MIN_SERVERS}\n")
    f.write(f"Maximum Gateways: {MAX_SERVERS}\n")
    f.write(f"Minimum Coverage: {MIN_COVERAGE:.2f}\n")

    f.write(f"Particles: {NUM_PARTICLES}\n")
    f.write(f"Maximum Iterations: {MAX_ITERATIONS}\n")
    f.write(f"Inertia Weight: {W}\n")
    f.write(f"Cognitive Coefficient: {C1}\n")
    f.write(f"Social Coefficient: {C2}\n")

    f.write(
        f"Gateway Count Mutation Rate: "
        f"{GATEWAY_COUNT_MUTATION_RATE}\n"
    )

    f.write(
        "Fitness Function: "
        "F(X) = W_SP*SP + W_C*C + W_COST*CostScore(K)\n"
    )

    f.write(
        f"Start Time: {time.ctime()}\n\n"
    )

    # ========================================================
    # ITERATIONS
    # ========================================================

    for it in range(
        1,
        MAX_ITERATIONS + 1
    ):

        start_time_it = time.time()

        iteration_flops_before = flops.total

        f.write(
            f"\n===== Iteration {it} =====\n"
        )

        evaluated = []
        invalid_count = 0

        # ====================================================
        # EVALUATE PARTICLES
        # ====================================================

        for i in range(NUM_PARTICLES):

            start_time_cand = time.time()

            candidate_flops_before = flops.total

            res = evaluate_candidate(
                particles[i],
                HOST_POINTS,
                flops
            )

            elapsed_cand = (
                time.time() - start_time_cand
            )

            candidate_flops = (
                flops.total - candidate_flops_before
            )

            f.write(
                f"\nScenario {i + 1}:\n"
            )

            f.write(
                f"  Gateway count: {len(particles[i])}\n"
            )

            for j, (sx, sy) in enumerate(particles[i]):

                f.write(
                    f"  Server {j + 1}: "
                    f"({sx:.4f}, {sy:.4f})\n"
                )

            # =================================================
            # VALID CANDIDATE
            # =================================================

            if res is not None:

                fit = res["fit"]

                f.write(
                    f"  SR={res['sr']:.6f}, "
                    f"SP={res['sp']:.6f}, "
                    f"C={res['coverage']:.6f}, "
                    f"CostScore={res['cost_score']:.6f}, "
                    f"Fit={fit:.6f}\n"
                )

                # ---------------------------------------------
                # SF DISTRIBUTION
                # ---------------------------------------------

                if res["sf_counts"]:

                    f.write(
                        "  SF distribution by gateway:\n"
                    )

                    for server_id in sorted(
                        res["sf_counts"]
                    ):

                        values = []

                        for sf in range(7, 13):

                            count = (
                                res["sf_counts"][server_id]
                                .get(sf, 0)
                            )

                            values.append(
                                f"SF{sf}={count}"
                            )

                        f.write(
                            f"    Server[{server_id}]: "
                            f"{', '.join(values)}\n"
                        )

                # ---------------------------------------------
                # GATEWAY LOAD
                # ---------------------------------------------

                if res["gateway_hosts"]:

                    f.write(
                        "  Gateway connected hosts:\n"
                    )

                    for server_id in sorted(
                        res["gateway_hosts"]
                    ):

                        f.write(
                            f"    Server[{server_id}]: "
                            f"{res['gateway_hosts'][server_id]}\n"
                        )

                # ---------------------------------------------
                # UNCOVERED HOSTS
                # ---------------------------------------------

                if res["uncovered_hosts"] is not None:

                    f.write(
                        f"  Uncovered hosts: "
                        f"{res['uncovered_hosts']}\n"
                    )

                # ---------------------------------------------
                # COLLISIONS
                # ---------------------------------------------

                if res["packet_collisions"] is not None:

                    f.write(
                        f"  Packet collisions: "
                        f"{res['packet_collisions']}\n"
                    )

                # ---------------------------------------------
                # PERSONAL BEST
                # ---------------------------------------------

                if (
                    pbest_fit[i] is None
                    or fit > pbest_fit[i]
                ):

                    pbest_fit[i] = fit

                    pbest[i] = [
                        tuple(point)
                        for point in particles[i]
                    ]

                # ---------------------------------------------
                # GLOBAL BEST
                # ---------------------------------------------

                if (
                    gbest_fit is None
                    or fit > gbest_fit
                ):

                    gbest_fit = fit

                    gbest = [
                        tuple(point)
                        for point in particles[i]
                    ]

                    gbest_metrics = {
                        "sr": res["sr"],
                        "sp": res["sp"],
                        "coverage": res["coverage"],
                        "cost_score": res["cost_score"],
                        "num_servers": res["num_servers"],
                        "fit": res["fit"]
                    }

                # ---------------------------------------------
                # SAVE VALID CANDIDATE
                # ---------------------------------------------

                archive.append({
                    "candidate": [
                        tuple(point)
                        for point in particles[i]
                    ],
                    "sr": res["sr"],
                    "sp": res["sp"],
                    "coverage": res["coverage"],
                    "cost_score": res["cost_score"],
                    "num_servers": res["num_servers"],
                    "fit": res["fit"]
                })

                evaluated.append(
                    (
                        fit,
                        particles[i],
                        res["sr"],
                        res["sp"],
                        res["coverage"]
                    )
                )

            # =================================================
            # INVALID CANDIDATE
            # =================================================

            else:

                invalid_count += 1

                f.write(
                    "  Invalid scenario "
                    "(coverage constraint or simulation failure).\n"
                )

                evaluated.append(
                    (
                        None,
                        particles[i],
                        None,
                        None,
                        None
                    )
                )

            # =================================================
            # TIME AND FLOPs
            # =================================================

            f.write(
                f"  Time taken: {elapsed_cand:.2f}s\n"
            )

            f.write(
                f"  Analytical FLOPs: {candidate_flops}\n"
            )

        # ====================================================
        # VALID SOLUTIONS
        # ====================================================

        valid = [
            item
            for item in evaluated
            if item[0] is not None
        ]

        # ====================================================
        # CONVERGENCE
        # ====================================================

        convergence_invalid.append(
            invalid_count
        )

        if valid:

            valid_fitness = [
                item[0]
                for item in valid
            ]

            if len(valid_fitness) > 1:

                flops.add_bookkeeping(
                    len(valid_fitness) - 1
                )

            flops.add_bookkeeping(1)

            average_fitness = (
                sum(valid_fitness)
                / len(valid_fitness)
            )

            best_fitness = max(valid_fitness)

        else:

            average_fitness = 0.0
            best_fitness = 0.0

        convergence_average_fitness.append(
            average_fitness
        )

        convergence_best_fitness.append(
            best_fitness
        )

        # ====================================================
        # WRITE CONVERGENCE
        # ====================================================

        f.write(
            "\n--- Iteration Convergence ---\n"
        )

        f.write(
            f"Invalid solutions: {invalid_count}\n"
        )

        f.write(
            f"Average fitness: {average_fitness:.10f}\n"
        )

        f.write(
            f"Best fitness: {best_fitness:.10f}\n"
        )

        # ====================================================
        # TERMINATION CHECK
        # ====================================================

        improvement_threshold = 0.005

        if gbest_fit is not None:

            if best_fit_so_far is None:

                best_fit_so_far = gbest_fit
                no_improve_count = 0

            else:

                flops.add_bookkeeping(2)
                flops.termination_checks += 1

                if (
                    gbest_fit
                    >
                    best_fit_so_far
                    * (1 + improvement_threshold)
                ):

                    best_fit_so_far = gbest_fit
                    no_improve_count = 0

                else:

                    no_improve_count += 1

        # ====================================================
        # EARLY TERMINATION
        # ====================================================

        if no_improve_count >= 5:

            f.write(
                "\nTermination: No improvement >0.5% "
                "for 5 consecutive iterations.\n"
            )

            elapsed_it = (
                time.time() - start_time_it
            )

            f.write(
                f"Time for Iteration {it}: "
                f"{elapsed_it:.2f}s\n"
            )

            f.write(
                f"Analytical FLOPs for Iteration {it}: "
                f"{flops.total - iteration_flops_before}\n"
            )

            break

        # ====================================================
        # PSO UPDATE AND GATEWAY COUNT MUTATION
        # ====================================================

        for i in range(NUM_PARTICLES):

            particles[i], velocities[i] = update_particle(
                particles[i],
                velocities[i],
                pbest[i],
                gbest,
                flops
            )

            particles[i], velocities[i] = mutate_gateway_count(
                particles[i],
                velocities[i],
                flops
            )

        # ====================================================
        # ITERATION SUMMARY
        # ====================================================

        elapsed_it = (
            time.time() - start_time_it
        )

        iteration_flops = (
            flops.total - iteration_flops_before
        )

        f.write(
            f"Time for Iteration {it}: "
            f"{elapsed_it:.2f}s\n"
        )

        f.write(
            f"Analytical FLOPs for Iteration {it}: "
            f"{iteration_flops}\n"
        )

    # ========================================================
    # TOTAL TIME
    # ========================================================

    elapsed_total = (
        time.time() - start_time_total
    )

    # ========================================================
    # CONVERGENCE DATA
    # ========================================================

    f.write(
        "\n=============================\n"
    )

    f.write("CONVERGENCE DATA\n")

    f.write(
        "=============================\n"
    )

    f.write(
        "Iteration,InvalidSolutions,"
        "AverageFitness,BestFitness\n"
    )

    for i in range(len(convergence_invalid)):

        f.write(
            f"{i + 1},"
            f"{convergence_invalid[i]},"
            f"{convergence_average_fitness[i]:.10f},"
            f"{convergence_best_fitness[i]:.10f}\n"
        )

    # ========================================================
    # BEST OVERALL
    # ========================================================

    if gbest is not None:

        f.write(
            "\n=============================\n"
        )

        f.write("BEST OVERALL SOLUTION\n")

        f.write(
            f"Weighted Fitness: "
            f"{gbest_metrics['fit']:.6f}\n"
        )

        f.write(
            f"SR: {gbest_metrics['sr']:.6f}\n"
        )

        f.write(
            f"SP: {gbest_metrics['sp']:.6f}\n"
        )

        f.write(
            f"Coverage: {gbest_metrics['coverage']:.6f}\n"
        )

        f.write(
            f"Cost Score: {gbest_metrics['cost_score']:.6f}\n"
        )

        f.write(
            f"Gateway Count: {gbest_metrics['num_servers']}\n"
        )

        f.write("Server positions:\n")

        for j, (sx, sy) in enumerate(gbest):

            f.write(
                f"  Server {j + 1}: "
                f"({sx:.4f}, {sy:.4f})\n"
            )

    else:

        f.write(
            "\nNo valid solution found.\n"
        )

    # ========================================================
    # ANALYTICAL FLOP BREAKDOWN
    # ========================================================

    f.write(
        "\n=============================\n"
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
        f"Velocity/Position FLOPs: "
        f"{flops.velocity_position_flops}\n"
    )

    f.write(
        f"Fitness FLOPs: "
        f"{flops.fitness_flops}\n"
    )

    f.write(
        f"Bookkeeping FLOPs: "
        f"{flops.bookkeeping_flops}\n"
    )

    f.write(
        f"\nTOTAL PSO FLOPs: {flops.total}\n"
    )

    # ========================================================
    # FLOP EVENT STATISTICS
    # ========================================================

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
        f"Boundary corrections: "
        f"{flops.boundary_corrections}\n"
    )

    f.write(
        f"Gateway count mutations: "
        f"{flops.gateway_count_mutations}\n"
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

    # ========================================================
    # FLOP FORMULA
    # ========================================================

    f.write(
        "\n=============================\n"
    )

    f.write("PSO FLOP FORMULA\n")

    f.write(
        "=============================\n"
    )

    f.write(
        "F_PSO = F_initialization + F_coverage + "
        "F_velocity_position + F_fitness + F_bookkeeping\n"
    )

    f.write(
        f"F_PSO = {flops.initialization_flops} + "
        f"{flops.coverage_flops} + "
        f"{flops.velocity_position_flops} + "
        f"{flops.fitness_flops} + "
        f"{flops.bookkeeping_flops}\n"
    )

    f.write(
        f"F_PSO = {flops.total}\n"
    )

    # ========================================================
    # EXECUTION TIME
    # ========================================================

    f.write(
        "\n=============================\n"
    )

    f.write("EXECUTION TIME\n")

    f.write(
        "=============================\n"
    )

    f.write(
        f"Total execution time: "
        f"{elapsed_total:.6f}s\n"
    )

    # ========================================================
    # METHODOLOGICAL NOTE
    # ========================================================

    f.write(
        "\n=============================\n"
    )

    f.write("METHODOLOGICAL NOTE\n")

    f.write(
        "=============================\n"
    )

    f.write(
        "The analytical FLOP count represents the "
        "floating-point arithmetic workload of the "
        "PSO optimization algorithm.\n"
    )

    f.write(
        "Each floating-point addition, subtraction, "
        "multiplication, and division is counted as one FLOP.\n"
    )

    f.write(
        "Comparisons, assignments, integer arithmetic, "
        "indexing, random-number generation, sorting, "
        "list operations, file I/O, subprocess execution, "
        "OMNeT++ simulation computation, sqrt(), sin(), "
        "and cos() are excluded.\n"
    )

    f.write(
        "The OMNeT++ simulation itself is therefore "
        "not included in the analytical FLOP count.\n"
    )

    f.write(
        "Execution time includes the complete "
        "simulation-driven optimization process.\n"
    )

    f.write(
        f"Candidate solutions with coverage below "
        f"{MIN_COVERAGE:.0%} are rejected before "
        f"OMNeT++ simulation.\n"
    )

    f.write(
        "The gateway count is optimized internally "
        f"between {MIN_SERVERS} and {MAX_SERVERS}.\n"
    )

    f.write(
        "The cost score is calculated as "
        "(MAX_SERVERS - K) / (MAX_SERVERS - MIN_SERVERS).\n"
    )

    f.write(
        "The weighted fitness is defined as "
        "F(X) = W_SP*SP(X) + W_C*C(X) + "
        "W_COST*CostScore(K).\n"
    )

    f.write(
        "Particles may have different gateway counts. "
        "Personal-best and global-best coordinates are "
        "aligned by index during velocity updates. "
        "Gateway-count mutation can add or remove a gateway "
        "while respecting the minimum and maximum counts.\n"
    )

    # ========================================================
    # CONVERGENCE DEFINITION
    # ========================================================

    f.write(
        "\n=============================\n"
    )

    f.write("CONVERGENCE DEFINITION\n")

    f.write(
        "=============================\n"
    )

    f.write(
        f"Invalid solutions represent candidates rejected "
        f"by the {MIN_COVERAGE:.0%} coverage constraint "
        "or unsuccessful/missing simulation results.\n"
    )

    f.write(
        "Average fitness represents the mean weighted "
        "fitness of valid particle candidates in each iteration.\n"
    )

    f.write(
        "Best fitness represents the maximum weighted "
        "fitness among valid particle candidates in each iteration.\n"
    )

    f.write(
        "The global best represents the highest weighted "
        "fitness found throughout the complete run.\n"
    )


# ============================================================
# 22. EXPORT PER-RUN AND COMBINED ARCHIVES
# ============================================================

run_pareto_path = export_run_pareto(
    archive,
    OUTPUT_DIR
)

save_combined_archive(
    archive
)

combined_pareto_path = export_combined_pareto()

run_pareto_count = len(
    extract_non_dominated_solutions(archive)
)

summary_path = export_run_summary(
    gbest_metrics,
    elapsed_total,
    flops,
    run_pareto_count,
    len(convergence_invalid)
)


# ============================================================
# 23. CONSOLE SUMMARY
# ============================================================

print("\n==========================================")
print("PSO RUN COMPLETED")
print("==========================================")

print(f"Seed: {RNG_SEED}")
print(f"Weights: {WEIGHT_LABEL}")
print(f"Valid evaluated candidates: {len(archive)}")
print(f"Total PSO FLOPs: {flops.total}")
print(f"Total execution time: {elapsed_total:.2f}s")

if gbest is not None:

    print(
        f"Best fitness: {gbest_metrics['fit']:.6f}"
    )

    print(
        f"Best gateway count: "
        f"{gbest_metrics['num_servers']}"
    )

print("\nGenerated files:")
print(output_file)
print(run_pareto_path)
print(COMBINED_ARCHIVE_PATH)
print(combined_pareto_path)
print(summary_path)

print("==========================================")