import subprocess
import sys
import re
import math
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon, ttest_rel, t


# ============================================================
# SETTINGS
# ============================================================

SCRIPTS = [
    "GAcostAware.py",
    "ACORcostAware.py",
    "PSOcostAware.py",
    "SAcostAware.py",
]

RUNS_PER_SCRIPT = 5

BASE_OUTPUT_DIR = Path(r"D:\Alaa\paper submission part 2\ClusteredCostAware")
STATISTICAL_ANALYSIS_DIR = BASE_OUTPUT_DIR / "Statistical_Analysis"

SEED_BASE = 20260820000

MIN_GATEWAYS = 3
MAX_GATEWAYS = 5

# Stop an algorithm if a run fails.
STOP_ALGORITHM_ON_ERROR = True


# ============================================================
# OBJECTIVE WEIGHT CONFIGURATIONS
#
# These weights are passed to the optimization algorithms.
#
# Fitness = W_SP * SP
#         + W_COVERAGE * Coverage
#         + W_COST * CostScore
# ============================================================

OBJECTIVE_CONFIGS = {
    "Balanced": {
        "SP": 1 / 3,
        "Coverage": 1 / 3,
        "Cost": 1 / 3,
    },

    "Optimization_Performance": {
        "SP": 0.6,
        "Coverage": 0.2,
        "Cost": 0.2,
    },

    "Computational_Oriented": {
        "SP": 0.2,
        "Coverage": 0.4,
        "Cost": 0.4,
    },
}

OBJECTIVE_ORDER = [
    "Balanced",
    "Computational_Oriented",
    "Optimization_Performance",
]


# ============================================================
# UPS CONFIGURATIONS
#
# FLOPs are deliberately excluded from UPS.
#
# The old three-metric proportions are renormalized
# using only SP and Runtime.
# ============================================================

UPS_CONFIGS = {
    "Balanced": {
        "SP": 0.5,
        "Runtime": 0.5,
    },

    "Optimization_Performance": {
        "SP": 0.75,
        "Runtime": 0.25,
    },

    "Computational_Oriented": {
        "SP": 1 / 3,
        "Runtime": 2 / 3,
    },
}

UPS_ORDER = [
    "Balanced",
    "Computational_Oriented",
    "Optimization_Performance",
]


# ============================================================
# SEEDS
# ============================================================

def get_seed(run_number):
    return SEED_BASE + run_number


# ============================================================
# RUN ALGORITHM
# ============================================================

def run_algorithm(script):

    algorithm = Path(script).stem

    algo_dir = BASE_OUTPUT_DIR / algorithm
    algo_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 75)
    print(f"STARTING {algorithm}")
    print(f"RUNS: {RUNS_PER_SCRIPT}")
    print(f"OBJECTIVE CONFIGURATIONS: {len(OBJECTIVE_CONFIGS)}")
    print("=" * 75)

    completed_runs = 0
    failed_runs = 0

    for run_number in range(1, RUNS_PER_SCRIPT + 1):

        seed = get_seed(run_number)

        for config_name, weights in OBJECTIVE_CONFIGS.items():

            run_dir = (
                algo_dir
                / f"{algorithm}{run_number}"
                / config_name
            )

            run_dir.mkdir(parents=True, exist_ok=True)

            print("\n" + "-" * 75)
            print(
                f"{algorithm} | Run {run_number}/{RUNS_PER_SCRIPT}"
                f" | Seed {seed}"
                f" | Configuration: {config_name}"
            )
            print("-" * 75)

            command = [
                sys.executable,
                script,
                str(seed),
                str(run_dir),
                str(weights["SP"]),
                str(weights["Coverage"]),
                str(weights["Cost"]),
            ]

            try:

                result = subprocess.run(command)

            except Exception as error:

                print(f"ERROR running {algorithm}: {error}")
                failed_runs += 1

                if STOP_ALGORITHM_ON_ERROR:
                    return

                continue

            if result.returncode != 0:

                print(
                    f"ERROR: {algorithm} failed "
                    f"on run {run_number}, {config_name}."
                )

                failed_runs += 1

                if STOP_ALGORITHM_ON_ERROR:
                    return

                continue

            print(
                f"{algorithm} completed successfully: "
                f"Run {run_number}, {config_name}"
            )

            completed_runs += 1

    print("\n" + "=" * 75)
    print(f"{algorithm} FINISHED")
    print(f"Successful executions: {completed_runs}")
    print(f"Failed executions: {failed_runs}")
    print("=" * 75)


# ============================================================
# DISCOVER RUN LOG
#
# Each optimizer now performs one run with a variable
# gateway count between 3 and 5.
#
# Expected preferred filename:
# Algorithm_seed_SEED_CONFIGURATION.txt
#
# The fallback searches for a TXT file in the run directory.
# ============================================================

def discover_run_log(run_dir, algorithm, seed, config_name):

    if not run_dir.exists():
        return None

    expected_names = [
        f"{algorithm}_seed_{seed}_{config_name}.txt",
        f"{algorithm}_seed_{seed}.txt",
        f"{algorithm}.txt",
    ]

    for filename in expected_names:

        candidate = run_dir / filename

        if candidate.exists():
            return candidate

    txt_files = list(run_dir.glob("*.txt"))

    if len(txt_files) == 1:
        return txt_files[0]

    if not txt_files:
        return None

    # Prefer a file containing the seed and configuration.
    matching = [
        file for file in txt_files
        if str(seed) in file.name
        and config_name.lower() in file.name.lower()
    ]

    if matching:
        return matching[0]

    # Last fallback: newest TXT file.
    return max(txt_files, key=lambda file: file.stat().st_mtime)


# ============================================================
# REGEX HELPERS
# ============================================================

NUMBER = r"([0-9eE+\-.]+)"


def extract_number(pattern, text, default=np.nan, flags=re.IGNORECASE):

    match = re.search(pattern, text, flags)

    if not match:
        return default

    try:
        return float(match.group(1))
    except (ValueError, TypeError):
        return default


def extract_gateway_count(text):

    patterns = [
        r"Number of Gateways\s*[:=]\s*(\d+)",
        r"Gateway Count\s*[:=]\s*(\d+)",
        r"Best.*?Gateways\s*[:=]\s*(\d+)",
        r"Number of Servers\s*[:=]\s*(\d+)",
        r"Servers\s*[:=]\s*(\d+)",
        r"Best Solution.*?K\s*=\s*(\d+)",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE | re.DOTALL
        )

        if match:

            count = int(match.group(1))

            if MIN_GATEWAYS <= count <= MAX_GATEWAYS:
                return count

    # Infer gateway count from the best solution's positions.
    positions_match = re.search(
        r"(?:Best Solution|Best Overall Solution).*?"
        r"(?:Gateway Positions|Server Positions|Positions)\s*[:=]\s*(.*)",
        text,
        re.IGNORECASE | re.DOTALL
    )

    if positions_match:

        position_text = positions_match.group(1)

        position_text = position_text.split(
            "\n\n",
            1
        )[0]

        coordinates = re.findall(
            r"\(\s*[-+]?\d*\.?\d+\s*,\s*[-+]?\d*\.?\d+\s*\)",
            position_text
        )

        if MIN_GATEWAYS <= len(coordinates) <= MAX_GATEWAYS:
            return len(coordinates)

    return np.nan


# ============================================================
# PARSE BEST OVERALL RESULT
#
# Supports the new weighted fitness and older formats.
# ============================================================

def parse_best_result(text):

    result = {
        "SP": np.nan,
        "SR": np.nan,
        "Coverage": np.nan,
        "Fitness": np.nan,
        "Servers": np.nan,
    }

    # --------------------------------------------------------
    # Preferred format:
    #
    # Fitness: 0.95, SR: 0.90, SP: 0.96, Coverage: 0.99
    # --------------------------------------------------------

    combined_patterns = [
        r"Fitness\s*[:=]\s*" + NUMBER
        + r".*?SR\s*[:=]\s*" + NUMBER
        + r".*?SP\s*[:=]\s*" + NUMBER
        + r".*?(?:Coverage|C)\s*[:=]\s*" + NUMBER,

        r"Fit\s*[:=]\s*" + NUMBER
        + r".*?SR\s*[:=]\s*" + NUMBER
        + r".*?SP\s*[:=]\s*" + NUMBER
        + r".*?C\s*[:=]\s*" + NUMBER,
    ]

    for pattern in combined_patterns:

        matches = list(
            re.finditer(
                pattern,
                text,
                re.IGNORECASE | re.DOTALL
            )
        )

        if matches:

            match = matches[-1]

            result["Fitness"] = float(match.group(1))
            result["SR"] = float(match.group(2))
            result["SP"] = float(match.group(3))
            result["Coverage"] = float(match.group(4))

            break

    # --------------------------------------------------------
    # Individual fallback extraction
    # --------------------------------------------------------

    if not np.isfinite(result["SP"]):

        result["SP"] = extract_number(
            r"\bSP\s*[:=]\s*" + NUMBER,
            text
        )

    if not np.isfinite(result["SR"]):

        result["SR"] = extract_number(
            r"\bSR\s*[:=]\s*" + NUMBER,
            text
        )

    if not np.isfinite(result["Coverage"]):

        result["Coverage"] = extract_number(
            r"(?:Coverage|C)\s*[:=]\s*" + NUMBER,
            text
        )

    if not np.isfinite(result["Fitness"]):

        result["Fitness"] = extract_number(
            r"(?:Fitness|Fit)\s*[:=]\s*" + NUMBER,
            text
        )

    result["Servers"] = extract_gateway_count(text)

    return result


# ============================================================
# PARSE RUNTIME
# ============================================================

def parse_runtime(text):

    patterns = [
        r"Total Runtime\s*:\s*" + NUMBER + r"\s*s",
        r"Total Time\s*:\s*" + NUMBER + r"\s*s",
        r"Time Taken\s*:\s*" + NUMBER + r"\s*s",
        r"Total Time for .*?:\s*" + NUMBER + r"\s*s",
        r"Runtime\s*:\s*" + NUMBER + r"\s*s",
    ]

    for pattern in patterns:

        value = extract_number(pattern, text)

        if np.isfinite(value):
            return value

    return np.nan


# ============================================================
# PARSE FLOPS
# ============================================================

def parse_flops(text):

    patterns = [
        r"TOTAL\s+(?:GA|ACOR|PSO|SA).*?FLOPs\s*:\s*(\d+)",
        r"Total FLOPs\s*:\s*(\d+)",
        r"Analytical FLOPs\s*:\s*(\d+)",
        r"FLOPs\s*:\s*(\d+)",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:
            return float(match.group(1))

    return np.nan


# ============================================================
# PARSE CONVERGENCE
#
# Supports:
#   Generation
#   Iteration
#   Temperature Level
#
# Scenario blocks are used to calculate average coverage,
# average fitness, best fitness and best-solution coverage.
# ============================================================

def parse_convergence(
    text,
    algorithm,
    run_number,
    seed,
    config_name,
):

    rows = []

    marker_pattern = re.compile(
        r"=====\s*(?:Generation|Iteration|Temperature Level)"
        r"\s+(\d+)\s*=====",
        re.IGNORECASE
    )

    markers = list(marker_pattern.finditer(text))

    if not markers:
        return rows

    scenario_pattern = re.compile(
        r"Scenario\s+(\d+)\s*:",
        re.IGNORECASE
    )

    result_pattern = re.compile(
        r"SR\s*=\s*" + NUMBER
        + r"\s*,\s*SP\s*=\s*" + NUMBER
        + r"\s*,\s*C\s*=\s*" + NUMBER
        + r"\s*,\s*Fit\s*=\s*" + NUMBER,
        re.IGNORECASE
    )

    for index, marker in enumerate(markers):

        iteration = int(marker.group(1))

        start = marker.end()

        if index + 1 < len(markers):
            end = markers[index + 1].start()
        else:
            end = len(text)

        block = text[start:end]

        scenarios = list(
            scenario_pattern.finditer(block)
        )

        valid_results = []
        invalid_count = 0

        for scenario_index, scenario in enumerate(scenarios):

            scenario_start = scenario.end()

            if scenario_index + 1 < len(scenarios):
                scenario_end = scenarios[scenario_index + 1].start()
            else:
                scenario_end = len(block)

            scenario_text = block[scenario_start:scenario_end]

            if re.search(
                r"Invalid scenario|Invalid candidate|coverage\s*<\s*0\.85",
                scenario_text,
                re.IGNORECASE
            ):
                invalid_count += 1
                continue

            match = result_pattern.search(scenario_text)

            if not match:
                continue

            sr = float(match.group(1))
            sp = float(match.group(2))
            coverage = float(match.group(3))
            fitness = float(match.group(4))

            if not all(np.isfinite(x) for x in [
                sr, sp, coverage, fitness
            ]):
                continue

            valid_results.append({
                "SR": sr,
                "SP": sp,
                "Coverage": coverage,
                "Fitness": fitness,
            })

        if valid_results:

            average_fitness = float(np.mean([
                item["Fitness"] for item in valid_results
            ]))

            average_coverage = float(np.mean([
                item["Coverage"] for item in valid_results
            ]))

            best_result = max(
                valid_results,
                key=lambda item: item["Fitness"]
            )

            best_fitness = best_result["Fitness"]
            best_coverage = best_result["Coverage"]

        else:

            average_fitness = np.nan
            average_coverage = np.nan
            best_fitness = np.nan
            best_coverage = np.nan

        rows.append({

            "Algorithm": algorithm,
            "Objective_Config": config_name,
            "Run": run_number,
            "Seed": seed,

            "Iteration": iteration,

            "InvalidSolutions": invalid_count,

            "AverageFitness": average_fitness,
            "BestFitness": best_fitness,

            "AverageCoverage": average_coverage,
            "BestCoverage": best_coverage,
        })

    return rows


# ============================================================
# PARSE GATEWAY SF DISTRIBUTION
#
# The gateway count is extracted from each scenario's
# actual gateway entries.
# ============================================================

def parse_gateway_sf_distribution(
    text,
    algorithm,
    run_number,
    seed,
    config_name,
):

    rows = []

    marker_pattern = re.compile(
        r"=====\s*(?:Generation|Iteration|Temperature Level)"
        r"\s+(\d+)\s*=====",
        re.IGNORECASE
    )

    markers = list(marker_pattern.finditer(text))

    scenario_pattern = re.compile(
        r"Scenario\s+(\d+)\s*:",
        re.IGNORECASE
    )

    sf_pattern = re.compile(
        r"Server\[(\d+)\]:\s*"
        r"SF7=(\d+),\s*"
        r"SF8=(\d+),\s*"
        r"SF9=(\d+),\s*"
        r"SF10=(\d+),\s*"
        r"SF11=(\d+),\s*"
        r"SF12=(\d+)",
        re.IGNORECASE
    )

    gateway_pattern = re.compile(
        r"Server\[(\d+)\]:\s*(\d+)",
        re.IGNORECASE
    )

    for marker_index, marker in enumerate(markers):

        iteration = int(marker.group(1))

        start = marker.end()

        if marker_index + 1 < len(markers):
            end = markers[marker_index + 1].start()
        else:
            end = len(text)

        block = text[start:end]

        scenarios = list(
            scenario_pattern.finditer(block)
        )

        for scenario_index, scenario in enumerate(scenarios):

            scenario_start = scenario.end()

            if scenario_index + 1 < len(scenarios):
                scenario_end = scenarios[scenario_index + 1].start()
            else:
                scenario_end = len(block)

            scenario_text = block[scenario_start:scenario_end]

            if "SF distribution by gateway:" not in scenario_text:
                continue

            if "Gateway connected hosts:" not in scenario_text:
                continue

            sf_section = scenario_text.split(
                "SF distribution by gateway:",
                1
            )[1].split(
                "Gateway connected hosts:",
                1
            )[0]

            gateway_section = scenario_text.split(
                "Gateway connected hosts:",
                1
            )[1]

            if "Uncovered hosts:" in gateway_section:
                gateway_section = gateway_section.split(
                    "Uncovered hosts:",
                    1
                )[0]

            sf_data = {}

            for match in sf_pattern.findall(sf_section):

                gateway = int(match[0]) + 1

                sf_data[gateway] = {
                    "SF7": int(match[1]),
                    "SF8": int(match[2]),
                    "SF9": int(match[3]),
                    "SF10": int(match[4]),
                    "SF11": int(match[5]),
                    "SF12": int(match[6]),
                }

            gateway_data = {}

            for match in gateway_pattern.findall(gateway_section):

                gateway = int(match[0]) + 1
                gateway_data[gateway] = int(match[1])

            for gateway in sorted(sf_data):

                if gateway not in gateway_data:
                    continue

                rows.append({

                    "Algorithm": algorithm,
                    "Objective_Config": config_name,

                    "Run": run_number,
                    "Seed": seed,

                    "Iteration": iteration,
                    "Gateway": gateway,

                    "Number_of_Gateways": len(sf_data),

                    "No_of_Connected_Hosts": gateway_data[gateway],

                    "SF7": sf_data[gateway]["SF7"],
                    "SF8": sf_data[gateway]["SF8"],
                    "SF9": sf_data[gateway]["SF9"],
                    "SF10": sf_data[gateway]["SF10"],
                    "SF11": sf_data[gateway]["SF11"],
                    "SF12": sf_data[gateway]["SF12"],
                })

    return rows


# ============================================================
# COLLECT ALL RESULTS
# ============================================================

def collect_results():

    all_results = []
    convergence_results = []
    gateway_sf_results = []

    for script in SCRIPTS:

        algorithm = Path(script).stem

        algo_dir = BASE_OUTPUT_DIR / algorithm

        if not algo_dir.exists():

            print(f"\nWARNING: Missing directory: {algo_dir}")
            continue

        for run_number in range(1, RUNS_PER_SCRIPT + 1):

            seed = get_seed(run_number)

            for config_name in OBJECTIVE_CONFIGS:

                run_dir = (
                    algo_dir
                    / f"{algorithm}{run_number}"
                    / config_name
                )

                log_file = discover_run_log(
                    run_dir,
                    algorithm,
                    seed,
                    config_name
                )

                if log_file is None:

                    print(
                        f"\nWARNING: Missing log:"
                        f"\n{run_dir}"
                    )

                    continue

                print(
                    f"\nParsing: {algorithm} | Run {run_number}"
                    f" | {config_name}"
                )

                text = log_file.read_text(
                    encoding="utf-8",
                    errors="ignore"
                )

                best = parse_best_result(text)

                runtime = parse_runtime(text)
                flops = parse_flops(text)

                if not np.isfinite(best["Servers"]):

                    print(
                        "WARNING: Could not determine gateway count. "
                        "Check the optimizer's final output."
                    )

                all_results.append({

                    "Algorithm": algorithm,
                    "Objective_Config": config_name,

                    "Run": run_number,
                    "Seed": seed,

                    "Servers": best["Servers"],

                    "SP": best["SP"],
                    "SR": best["SR"],
                    "Coverage": best["Coverage"],
                    "Fitness": best["Fitness"],

                    "Runtime_s": runtime,
                    "FLOPs": flops,

                    "Log_File": str(log_file),
                })

                convergence_results.extend(
                    parse_convergence(
                        text,
                        algorithm,
                        run_number,
                        seed,
                        config_name,
                    )
                )

                gateway_sf_results.extend(
                    parse_gateway_sf_distribution(
                        text,
                        algorithm,
                        run_number,
                        seed,
                        config_name,
                    )
                )

    results_df = pd.DataFrame(all_results)
    convergence_df = pd.DataFrame(convergence_results)
    gateway_sf_df = pd.DataFrame(gateway_sf_results)

    if not results_df.empty:

        results_df = results_df.sort_values(
            [
                "Objective_Config",
                "Algorithm",
                "Run",
            ]
        ).reset_index(drop=True)

    if not convergence_df.empty:

        convergence_df = convergence_df.sort_values(
            [
                "Objective_Config",
                "Algorithm",
                "Run",
                "Iteration",
            ]
        ).reset_index(drop=True)

    if not gateway_sf_df.empty:

        gateway_sf_df = gateway_sf_df.sort_values(
            [
                "Objective_Config",
                "Algorithm",
                "Run",
                "Iteration",
                "Gateway",
            ]
        ).reset_index(drop=True)

    return results_df, convergence_df, gateway_sf_df


# ============================================================
# APPEND / UPDATE CSV
# ============================================================

def append_or_update_csv(
    new_df,
    csv_path,
    key_columns,
    sort_columns=None,
):

    if new_df.empty:

        print(f"No new data for: {csv_path}")
        return

    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not csv_path.exists():

        output_df = new_df.copy()

        if sort_columns:
            output_df = output_df.sort_values(
                sort_columns
            )

        output_df.to_csv(
            csv_path,
            index=False
        )

        print(f"Created: {csv_path}")
        return

    try:

        old_df = pd.read_csv(csv_path)

    except Exception as error:

        print(f"WARNING: Could not read {csv_path}")
        print(error)

        new_df.to_csv(
            csv_path,
            index=False
        )

        return

    # Ensure compatible columns.
    all_columns = list(dict.fromkeys(
        list(old_df.columns) + list(new_df.columns)
    ))

    old_df = old_df.reindex(columns=all_columns)
    new_df = new_df.reindex(columns=all_columns)

    # Remove old entries with matching keys.
    old_df["_key"] = old_df[key_columns].astype(str).agg("|".join, axis=1)
    new_df["_key"] = new_df[key_columns].astype(str).agg("|".join, axis=1)

    new_keys = set(new_df["_key"])

    old_df = old_df[
        ~old_df["_key"].isin(new_keys)
    ]

    combined = pd.concat(
        [old_df, new_df],
        ignore_index=True
    )

    combined = combined.drop_duplicates(
        subset=key_columns,
        keep="last"
    )

    combined = combined.drop(
        columns=["_key"],
        errors="ignore"
    )

    if sort_columns:
        combined = combined.sort_values(
            sort_columns
        ).reset_index(drop=True)

    combined.to_csv(
        csv_path,
        index=False
    )

    print(f"Updated: {csv_path}")


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

def calculate_descriptive_statistics(df):

    rows = []

    grouping = [
        "Objective_Config",
        "Algorithm",
        "Servers",
    ]

    for keys, group in df.groupby(grouping):

        config, algorithm, servers = keys

        for metric in [
            "SP",
            "SR",
            "Coverage",
            "Fitness",
            "Runtime_s",
            "FLOPs",
        ]:

            values = pd.to_numeric(
                group[metric],
                errors="coerce"
            ).dropna()

            if len(values) == 0:
                continue

            n = len(values)

            mean = values.mean()
            sd = values.std(ddof=1) if n > 1 else np.nan

            median = values.median()
            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1

            if n > 1:

                standard_error = sd / math.sqrt(n)

                critical = t.ppf(
                    0.975,
                    n - 1
                )

                margin = critical * standard_error

                ci_low = mean - margin
                ci_high = mean + margin

            else:

                ci_low = np.nan
                ci_high = np.nan

            rows.append({

                "Objective_Config": config,
                "Algorithm": algorithm,
                "Servers": servers,

                "Metric": metric,
                "N": n,

                "Mean": mean,
                "SD": sd,

                "Median": median,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,

                "95% CI Lower": ci_low,
                "95% CI Upper": ci_high,
            })

    return pd.DataFrame(rows)


# ============================================================
# HOLM CORRECTION
# ============================================================

def holm_correction(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    adjusted = np.full(
        len(p_values),
        np.nan
    )

    valid_indices = [
        i for i, p in enumerate(p_values)
        if np.isfinite(p)
    ]

    if not valid_indices:
        return adjusted

    sorted_indices = sorted(
        valid_indices,
        key=lambda i: p_values[i]
    )

    previous = 0.0
    m = len(sorted_indices)

    for rank, index in enumerate(sorted_indices):

        value = (m - rank) * p_values[index]

        value = max(value, previous)
        value = min(value, 1.0)

        adjusted[index] = value
        previous = value

    return adjusted


# ============================================================
# PAIRWISE STATISTICAL TESTS
#
# Algorithms are paired using:
#   Objective_Config
#   Run
#   Seed
#
# Gateway count is NOT used as a pairing condition because
# each algorithm independently selects K between 3 and 5.
#
# This is important: comparing only runs that happened to
# select the same K would discard valid paired observations
# and introduce selection bias.
# ============================================================

def pairwise_statistics(df):

    if df.empty:
        return pd.DataFrame()

    algorithms = sorted(
        df["Algorithm"].dropna().unique()
    )

    if len(algorithms) < 2:

        print("Only one algorithm is available for comparison.")
        return pd.DataFrame()

    rows = []

    metrics = [
        "SP",
        "SR",
        "Coverage",
        "Fitness",
        "Runtime_s",
        "FLOPs",
    ]

    for config_name in OBJECTIVE_CONFIGS:

        config_df = df[
            df["Objective_Config"] == config_name
        ]

        for i in range(len(algorithms)):

            for j in range(i + 1, len(algorithms)):

                algo_a = algorithms[i]
                algo_b = algorithms[j]

                a = config_df[
                    config_df["Algorithm"] == algo_a
                ]

                b = config_df[
                    config_df["Algorithm"] == algo_b
                ]

                merged = pd.merge(
                    a,
                    b,
                    on=["Run", "Seed"],
                    suffixes=("_A", "_B")
                )

                for metric in metrics:

                    x = pd.to_numeric(
                        merged[f"{metric}_A"],
                        errors="coerce"
                    ).to_numpy(dtype=float)

                    y = pd.to_numeric(
                        merged[f"{metric}_B"],
                        errors="coerce"
                    ).to_numpy(dtype=float)

                    valid = np.isfinite(x) & np.isfinite(y)

                    x = x[valid]
                    y = y[valid]

                    if len(x) < 2:
                        continue

                    try:

                        t_stat, t_p = ttest_rel(x, y)

                    except Exception:

                        t_stat = np.nan
                        t_p = np.nan

                    try:

                        w_stat, w_p = wilcoxon(x, y)

                    except Exception:

                        w_stat = np.nan
                        w_p = np.nan

                    rows.append({

                        "Objective_Config": config_name,

                        "Algorithm A": algo_a,
                        "Algorithm B": algo_b,

                        "Metric": metric,
                        "N": len(x),

                        "Paired t-statistic": t_stat,
                        "Paired t-test p-value": t_p,

                        "Wilcoxon statistic": w_stat,
                        "Wilcoxon p-value": w_p,
                    })

    result = pd.DataFrame(rows)

    if result.empty:
        return result

    result["t-test Holm Adjusted p-value"] = np.nan
    result["Wilcoxon Holm Adjusted p-value"] = np.nan

    for config_name in OBJECTIVE_CONFIGS:

        for metric in metrics:

            mask = (
                (result["Objective_Config"] == config_name)
                &
                (result["Metric"] == metric)
            )

            indices = result.index[mask]

            if len(indices) == 0:
                continue

            result.loc[
                indices,
                "t-test Holm Adjusted p-value"
            ] = holm_correction(
                result.loc[
                    indices,
                    "Paired t-test p-value"
                ].to_numpy(dtype=float)
            )

            result.loc[
                indices,
                "Wilcoxon Holm Adjusted p-value"
            ] = holm_correction(
                result.loc[
                    indices,
                    "Wilcoxon p-value"
                ].to_numpy(dtype=float)
            )

    result["t-test significance"] = np.where(
        result["t-test Holm Adjusted p-value"] < 0.05,
        "Significant",
        "Not Significant"
    )

    result["Wilcoxon significance"] = np.where(
        result["Wilcoxon Holm Adjusted p-value"] < 0.05,
        "Significant",
        "Not Significant"
    )

    return result.sort_values(
        [
            "Objective_Config",
            "Algorithm A",
            "Algorithm B",
            "Metric",
        ]
    ).reset_index(drop=True)


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_metric(values, higher_is_better=True):

    values = np.asarray(
        values,
        dtype=float
    )

    result = np.full_like(
        values,
        np.nan
    )

    valid = np.isfinite(values)

    if not np.any(valid):
        return result

    minimum = np.min(values[valid])
    maximum = np.max(values[valid])

    if maximum == minimum:

        result[valid] = 1.0
        return result

    if higher_is_better:

        result[valid] = (
            (values[valid] - minimum)
            /
            (maximum - minimum)
        )

    else:

        result[valid] = (
            (maximum - values[valid])
            /
            (maximum - minimum)
        )

    return result


# ============================================================
# UNIFIED PERFORMANCE SCORE
#
# UPS is calculated separately within each objective
# configuration.
#
# Normalization is performed across algorithms and runs
# within the same objective configuration.
#
# FLOPs are retained in the raw results and statistical
# analysis, but are NOT included in UPS.
# ============================================================

def calculate_unified_scores(df):

    result = df.copy()

    result["SP_Normalized"] = np.nan
    result["Runtime_Normalized"] = np.nan

    for config_name in OBJECTIVE_CONFIGS:

        config_indices = result.index[
            result["Objective_Config"] == config_name
        ]

        if len(config_indices) == 0:
            continue

        result.loc[
            config_indices,
            "SP_Normalized"
        ] = normalize_metric(
            result.loc[config_indices, "SP"],
            higher_is_better=True
        )

        result.loc[
            config_indices,
            "Runtime_Normalized"
        ] = normalize_metric(
            result.loc[config_indices, "Runtime_s"],
            higher_is_better=False
        )

    for config_name, weights in UPS_CONFIGS.items():

        result[f"UPS_{config_name}"] = (
            weights["SP"] * result["SP_Normalized"]
            +
            weights["Runtime"] * result["Runtime_Normalized"]
        )

    ranking_rows = []

    for objective_config in OBJECTIVE_CONFIGS:

        objective_df = result[
            result["Objective_Config"] == objective_config
        ]

        for ups_name in UPS_CONFIGS:

            ups_column = f"UPS_{ups_name}"

            ranking = (
                objective_df
                .groupby("Algorithm")[ups_column]
                .mean()
                .reset_index()
            )

            ranking = ranking.rename(
                columns={ups_column: "Mean UPS"}
            )

            ranking["Rank"] = (
                ranking["Mean UPS"]
                .rank(
                    method="min",
                    ascending=False
                )
            )

            ranking["Rank"] = ranking["Rank"].astype("Int64")

            for _, row in ranking.iterrows():

                ranking_rows.append({

                    "Objective_Config": objective_config,

                    "UPS Configuration": ups_name,

                    "Algorithm": row["Algorithm"],

                    "Mean UPS": row["Mean UPS"],

                    "Rank": row["Rank"],
                })

    ranking_df = pd.DataFrame(ranking_rows)

    if not ranking_df.empty:

        ranking_df["_ObjectiveOrder"] = (
            ranking_df["Objective_Config"]
            .map({
                name: index
                for index, name in enumerate(OBJECTIVE_ORDER)
            })
        )

        ranking_df["_UPSOrder"] = (
            ranking_df["UPS Configuration"]
            .map({
                name: index
                for index, name in enumerate(UPS_ORDER)
            })
        )

        ranking_df = ranking_df.sort_values(
            [
                "_ObjectiveOrder",
                "_UPSOrder",
                "Rank",
                "Algorithm",
            ]
        ).drop(
            columns=["_ObjectiveOrder", "_UPSOrder"]
        ).reset_index(drop=True)

    return result, ranking_df


# ============================================================
# CONVERGENCE PLOTS
#
# There is no longer a separate convergence plot for each
# gateway count. Gateway count is a decision variable.
# ============================================================

def generate_convergence_plots(convergence_df):

    if convergence_df.empty:

        print("No convergence data available.")
        return

    plots_dir = STATISTICAL_ANALYSIS_DIR / "Convergence"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_metrics = [
        ("BestFitness", "Best Fitness"),
        ("AverageFitness", "Average Fitness"),
        ("AverageCoverage", "Average Coverage"),
        ("BestCoverage", "Best-Solution Coverage"),
        ("InvalidSolutions", "Invalid Solutions"),
    ]

    for config_name in OBJECTIVE_CONFIGS:

        config_df = convergence_df[
            convergence_df["Objective_Config"] == config_name
        ]

        for algorithm, data in config_df.groupby("Algorithm"):

            grouped = (
                data
                .groupby("Iteration")
                .agg({
                    metric: ["mean", "std"]
                    for metric, _ in plot_metrics
                })
            )

            grouped.columns = [
                f"{metric}_{stat}"
                for metric, stat in grouped.columns
            ]

            grouped = grouped.reset_index()

            for metric, label in plot_metrics:

                mean_column = f"{metric}_mean"
                sd_column = f"{metric}_std"

                if mean_column not in grouped.columns:
                    continue

                x = grouped["Iteration"]
                mean = grouped[mean_column]
                sd = grouped[sd_column].fillna(0)

                plt.figure()

                plt.plot(
                    x,
                    mean,
                    linewidth=2
                )

                plt.fill_between(
                    x,
                    mean - sd,
                    mean + sd,
                    alpha=0.2
                )

                plt.xlabel("Iteration")
                plt.ylabel(label)

                plt.title(
                    f"{algorithm} - {config_name} - {label} ± SD"
                )

                plt.grid(True)
                plt.tight_layout()

                filename = (
                    f"{algorithm}_{config_name}_{metric}.png"
                )

                plt.savefig(
                    plots_dir / filename,
                    dpi=300
                )

                plt.close()

            # ------------------------------------------------
            # Individual run convergence
            # ------------------------------------------------

            plt.figure()

            for run_number, run_data in data.groupby("Run"):

                plt.plot(
                    run_data["Iteration"],
                    run_data["BestFitness"],
                    alpha=0.25
                )

            plt.xlabel("Iteration")
            plt.ylabel("Best Fitness")

            plt.title(
                f"{algorithm} - {config_name} - "
                f"{RUNS_PER_SCRIPT} Runs"
            )

            plt.grid(True)
            plt.tight_layout()

            plt.savefig(
                plots_dir
                / f"{algorithm}_{config_name}_Individual_Runs.png",
                dpi=300
            )

            plt.close()


# ============================================================
# PRINT DISCOVERED GATEWAY COUNTS
# ============================================================

def print_discovered_configurations(results_df):

    if results_df.empty:
        return

    print("\n" + "=" * 75)
    print("DISCOVERED GATEWAY COUNTS")
    print("=" * 75)

    for config_name in OBJECTIVE_CONFIGS:

        print(f"\nObjective configuration: {config_name}")

        config_df = results_df[
            results_df["Objective_Config"] == config_name
        ]

        for algorithm in sorted(config_df["Algorithm"].unique()):

            counts = sorted(
                config_df[
                    config_df["Algorithm"] == algorithm
                ]["Servers"]
                .dropna()
                .astype(int)
                .unique()
            )

            print(f"{algorithm}: {counts}")

    print("=" * 75)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 75)
    print("SIMULATION-DRIVEN OPTIMIZATION RUNNER")
    print("=" * 75)

    print(f"Runs per algorithm: {RUNS_PER_SCRIPT}")
    print(f"Gateway range: {MIN_GATEWAYS}–{MAX_GATEWAYS}")
    print(f"Objective configurations: {len(OBJECTIVE_CONFIGS)}")
    print(f"Total executions per algorithm: "
          f"{RUNS_PER_SCRIPT * len(OBJECTIVE_CONFIGS)}")

    # ========================================================
    # STEP 1: RUN ALGORITHMS
    # ========================================================

    for script in SCRIPTS:

        run_algorithm(script)

    # ========================================================
    # STEP 2: COLLECT RESULTS
    # ========================================================

    print("\nCollecting results...")

    results_df, convergence_df, gateway_sf_df = collect_results()

    if results_df.empty:

        print("\nERROR: No results were found.")
        return

    print_discovered_configurations(results_df)

    STATISTICAL_ANALYSIS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # STEP 3: SAVE RAW RESULTS
    # ========================================================

    append_or_update_csv(

        results_df,

        STATISTICAL_ANALYSIS_DIR / "All_Run_Results.csv",

        [
            "Algorithm",
            "Objective_Config",
            "Run",
        ],

        [
            "Objective_Config",
            "Algorithm",
            "Run",
        ]
    )

    # ========================================================
    # STEP 4: SAVE CONVERGENCE
    # ========================================================

    append_or_update_csv(

        convergence_df,

        STATISTICAL_ANALYSIS_DIR / "All_Convergence_Data.csv",

        [
            "Algorithm",
            "Objective_Config",
            "Run",
            "Iteration",
        ],

        [
            "Objective_Config",
            "Algorithm",
            "Run",
            "Iteration",
        ]
    )

    # ========================================================
    # STEP 5: SAVE GATEWAY / SF DISTRIBUTION
    # ========================================================

    append_or_update_csv(

        gateway_sf_df,

        STATISTICAL_ANALYSIS_DIR / "Gateway_SF_Distribution.csv",

        [
            "Algorithm",
            "Objective_Config",
            "Run",
            "Iteration",
            "Gateway",
        ],

        [
            "Objective_Config",
            "Algorithm",
            "Run",
            "Iteration",
            "Gateway",
        ]
    )

    print(
        f"\nGateway/SF rows processed: {len(gateway_sf_df)}"
    )

    # ========================================================
    # STEP 6: DESCRIPTIVE STATISTICS
    # ========================================================

    print("\nCalculating descriptive statistics...")

    descriptive_df = calculate_descriptive_statistics(
        results_df
    )

    append_or_update_csv(

        descriptive_df,

        STATISTICAL_ANALYSIS_DIR / "Descriptive_Statistics.csv",

        [
            "Objective_Config",
            "Algorithm",
            "Servers",
            "Metric",
        ],

        [
            "Objective_Config",
            "Servers",
            "Algorithm",
            "Metric",
        ]
    )

    # ========================================================
    # STEP 7: PAIRWISE STATISTICAL TESTS
    # ========================================================

    print("\nCalculating paired statistical tests...")

    stats_df = pairwise_statistics(results_df)

    append_or_update_csv(

        stats_df,

        STATISTICAL_ANALYSIS_DIR / "Pairwise_Statistical_Tests.csv",

        [
            "Objective_Config",
            "Algorithm A",
            "Algorithm B",
            "Metric",
        ],

        [
            "Objective_Config",
            "Algorithm A",
            "Algorithm B",
            "Metric",
        ]
    )

    # ========================================================
    # STEP 8: UPS
    # ========================================================

    print("\nCalculating Unified Performance Scores...")

    scored_df, ranking_df = calculate_unified_scores(
        results_df
    )

    append_or_update_csv(

        scored_df,

        STATISTICAL_ANALYSIS_DIR / "Run_Results_With_UPS.csv",

        [
            "Algorithm",
            "Objective_Config",
            "Run",
        ],

        [
            "Objective_Config",
            "Algorithm",
            "Run",
        ]
    )

    # ========================================================
    # STEP 9: ALGORITHM RANKING
    # ========================================================

    append_or_update_csv(

        ranking_df,

        STATISTICAL_ANALYSIS_DIR
        / "Algorithm_Ranking_and_Sensitivity.csv",

        [
            "Objective_Config",
            "UPS Configuration",
            "Algorithm",
        ],

        [
            "Objective_Config",
            "UPS Configuration",
            "Rank",
            "Algorithm",
        ]
    )

    # ========================================================
    # STEP 10: CONVERGENCE PLOTS
    # ========================================================

    print("\nGenerating convergence plots...")

    generate_convergence_plots(
        convergence_df
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETE")
    print("=" * 75)

    print(f"\nResults directory:\n{STATISTICAL_ANALYSIS_DIR}")

    print("\nGenerated CSV files:")

    print("  All_Run_Results.csv")
    print("  All_Convergence_Data.csv")
    print("  Gateway_SF_Distribution.csv")
    print("  Descriptive_Statistics.csv")
    print("  Pairwise_Statistical_Tests.csv")
    print("  Run_Results_With_UPS.csv")
    print("  Algorithm_Ranking_and_Sensitivity.csv")

    print("\nGenerated plots:")
    print("  Convergence/")

    print("\nEach run independently selects its gateway count")
    print(f"within the range {MIN_GATEWAYS}–{MAX_GATEWAYS}.")

    print("=" * 75)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()