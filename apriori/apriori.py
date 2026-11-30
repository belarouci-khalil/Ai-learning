
# ============================================================
# APRIORI ALGORITHM - STEAM VIDEO GAMES DATASET
# Implementation from scratch
# ============================================================

import kagglehub
import pandas as pd
import time
import math
from itertools import combinations
from kagglehub import KaggleDatasetAdapter


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("Loading Steam dataset...")

df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "tamber/steam-video-games",
    "steam-200k.csv",
    pandas_kwargs={"header": None}
)

df = df.iloc[:, :4].copy()

df.columns = [
    "user_id",
    "game_title",
    "behavior_name",
    "value"
]

print("Dataset loaded!")
print("Original records:", len(df))


# ============================================================
# 2. DATA PREPROCESSING
# ============================================================

# Keep purchase records only
purchases = df[
    df["behavior_name"] == "purchase"
].copy()

# Remove duplicate purchases by the same user
purchases = purchases.drop_duplicates(
    subset=["user_id", "game_title"]
)

# One user = one transaction
transactions = (
    purchases.groupby("user_id")["game_title"]
    .apply(lambda games: sorted(set(games)))
    .tolist()
)

print("\nTransactions created:", len(transactions))
print("First 5 transactions:")
for transaction in transactions[:5]:
    print(transaction)


# ============================================================
# 3. APRIORI ALGORITHM
# ============================================================

def get_support(itemset, transactions):
    """
    Calculate the support of an itemset.

    Support = Number of transactions containing itemset
              / Total number of transactions
    """

    count = 0

    for transaction in transactions:
        if itemset.issubset(set(transaction)):
            count += 1

    return count / len(transactions)


def generate_candidates(previous_itemsets, k):
    """
    Generate candidate itemsets of size k
    from frequent itemsets of size k-1.
    """

    candidates = set()

    previous_itemsets = list(previous_itemsets)

    for i in range(len(previous_itemsets)):
        for j in range(i + 1, len(previous_itemsets)):

            itemset1 = previous_itemsets[i]
            itemset2 = previous_itemsets[j]

            union = itemset1 | itemset2

            if len(union) == k:
                candidates.add(union)

    # Apriori pruning:
    # Every subset of a frequent itemset must be frequent.
    pruned_candidates = set()

    for candidate in candidates:

        subsets = combinations(candidate, k - 1)

        if all(
            frozenset(subset) in previous_itemsets
            for subset in subsets
        ):
            pruned_candidates.add(candidate)

    return pruned_candidates


def apriori(transactions, min_support):
    """
    Apriori frequent itemset mining algorithm.

    Parameters:
        transactions: list of transactions
        min_support: minimum support threshold

    Returns:
        Dictionary of frequent itemsets and support values.
    """

    start_time = time.perf_counter()

    total_transactions = len(transactions)

    # Convert transactions to sets
    transactions = [
        set(transaction)
        for transaction in transactions
    ]

    min_count = math.ceil(
        min_support * total_transactions
    )

    # --------------------------------------------------------
    # Generate frequent 1-itemsets
    # --------------------------------------------------------

    item_counts = {}

    for transaction in transactions:
        for item in transaction:
            item_counts[item] = item_counts.get(item, 0) + 1

    frequent_itemsets = {}

    current_itemsets = set()

    for item, count in item_counts.items():

        if count >= min_count:

            itemset = frozenset([item])

            current_itemsets.add(itemset)

            frequent_itemsets[itemset] = (
                count / total_transactions
            )

    print("\nFrequent 1-itemsets:", len(current_itemsets))

    # --------------------------------------------------------
    # Generate larger frequent itemsets
    # --------------------------------------------------------

    k = 2

    while current_itemsets:

        print(f"Generating candidates of size {k}...")

        candidates = generate_candidates(
            current_itemsets,
            k
        )

        if not candidates:
            break

        candidate_counts = {
            candidate: 0
            for candidate in candidates
        }

        # Count candidate occurrences
        for transaction in transactions:

            for candidate in candidates:

                if candidate.issubset(transaction):
                    candidate_counts[candidate] += 1

        # Keep candidates meeting minimum support
        next_itemsets = set()

        for candidate, count in candidate_counts.items():

            if count >= min_count:

                next_itemsets.add(candidate)

                frequent_itemsets[candidate] = (
                    count / total_transactions
                )

        print(
            f"Frequent itemsets of size {k}:",
            len(next_itemsets)
        )

        current_itemsets = next_itemsets
        k += 1

    execution_time = time.perf_counter() - start_time

    return frequent_itemsets, execution_time


# ============================================================
# 4. RUN APRIORI
# ============================================================

MIN_SUPPORT = 0.01

print("\n" + "=" * 60)
print("RUNNING APRIORI")
print("=" * 60)

frequent_itemsets, execution_time = apriori(
    transactions,
    MIN_SUPPORT
)

print("\nApriori completed!")

print("Minimum support:", MIN_SUPPORT)
print("Total transactions:", len(transactions))
print("Frequent itemsets found:", len(frequent_itemsets))
print("Execution time:", round(execution_time, 4), "seconds")


# ============================================================
# 5. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("FREQUENT ITEMSETS")
print("=" * 60)

results = []

for itemset, support in frequent_itemsets.items():

    results.append({
        "Itemset": ", ".join(sorted(itemset)),
        "Number of Games": len(itemset),
        "Support": round(support, 4),
        "Support (%)": round(support * 100, 2)
    })

results_df = pd.DataFrame(results)

if not results_df.empty:

    results_df = results_df.sort_values(
        by="Support",
        ascending=False
    )

    print(results_df.head(50).to_string(index=False))

    results_df.to_csv(
        "apriori_results.csv",
        index=False
    )

    print("\nResults saved to apriori_results.csv")

else:
    print("No frequent itemsets found.")


# ============================================================
# 6. EXECUTION TIME EXPERIMENT - 5 RUNS
# ============================================================

print("\n" + "=" * 60)
print("APRIORI PERFORMANCE TEST")
print("=" * 60)

execution_times = []

for run in range(1, 6):

    print(f"\nRun {run}/5")

    _, elapsed = apriori(
        transactions,
        MIN_SUPPORT
    )

    execution_times.append(elapsed)

    print("Execution time:", round(elapsed, 4), "seconds")


average_time = sum(execution_times) / len(execution_times)

print("\nExecution times:", execution_times)

print(
    "Average execution time:",
    round(average_time, 4),
    "seconds"
)

print("\nAPRIORI EXPERIMENT COMPLETED!")
