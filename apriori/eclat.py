
# ============================================================
# ECLAT ALGORITHM - STEAM VIDEO GAMES DATASET
# Implementation from scratch
# ============================================================

import kagglehub
import pandas as pd
import time
import math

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

print("Dataset loaded successfully!")
print("Original records:", len(df))


# ============================================================
# 2. DATA PREPROCESSING
# ============================================================

# Keep purchases only
purchases = df[
    df["behavior_name"] == "purchase"
].copy()

# Remove duplicate user-game pairs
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

print("\nFirst 5 transactions:")

for transaction in transactions[:5]:
    print(transaction)


# ============================================================
# 3. ECLAT ALGORITHM
# ============================================================

def eclat(transactions, min_support):
    """
    ECLAT frequent itemset mining algorithm.

    Uses vertical data representation:
        Item -> Set of transaction IDs

    Frequent itemsets are generated using
    intersections of transaction ID sets.
    """

    start_time = time.perf_counter()

    total_transactions = len(transactions)

    min_count = math.ceil(
        min_support * total_transactions
    )

    # --------------------------------------------------------
    # Step 1: Build vertical database
    # --------------------------------------------------------

    vertical_database = {}

    for tid, transaction in enumerate(transactions):

        for item in set(transaction):

            if item not in vertical_database:
                vertical_database[item] = set()

            vertical_database[item].add(tid)

    print("\nVertical database created!")

    # --------------------------------------------------------
    # Step 2: Find frequent 1-itemsets
    # --------------------------------------------------------

    frequent_items = []

    for item, tid_set in vertical_database.items():

        if len(tid_set) >= min_count:

            frequent_items.append(
                (item, tid_set)
            )

    print(
        "Frequent 1-itemsets:",
        len(frequent_items)
    )

    # Sort by item name for consistent output
    frequent_items.sort(key=lambda x: x[0])

    # Store all frequent itemsets
    frequent_itemsets = {}

    # --------------------------------------------------------
    # Step 3: Recursive ECLAT search
    # --------------------------------------------------------

    def recursive_eclat(prefix, items):

        for i in range(len(items)):

            item, tid_set = items[i]

            new_prefix = prefix + (item,)

            support = len(tid_set) / total_transactions

            frequent_itemsets[
                frozenset(new_prefix)
            ] = support

            extensions = []

            # Intersect TID sets with remaining items
            for j in range(i + 1, len(items)):

                next_item, next_tid_set = items[j]

                intersection = tid_set & next_tid_set

                # Keep only frequent intersections
                if len(intersection) >= min_count:

                    extensions.append(
                        (next_item, intersection)
                    )

            # Continue recursively
            if extensions:
                recursive_eclat(
                    new_prefix,
                    extensions
                )

    recursive_eclat((), frequent_items)

    execution_time = time.perf_counter() - start_time

    return frequent_itemsets, execution_time


# ============================================================
# 4. RUN ECLAT
# ============================================================

MIN_SUPPORT = 0.01

print("\n" + "=" * 60)
print("RUNNING ECLAT")
print("=" * 60)

frequent_itemsets, execution_time = eclat(
    transactions,
    MIN_SUPPORT
)

print("\nECLAT completed!")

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
        "eclat_results.csv",
        index=False
    )

    print("\nResults saved to eclat_results.csv")

else:
    print("No frequent itemsets found.")


# ============================================================
# 6. EXECUTION TIME EXPERIMENT - 5 RUNS
# ============================================================

print("\n" + "=" * 60)
print("ECLAT PERFORMANCE TEST")
print("=" * 60)

execution_times = []

for run in range(1, 6):

    print(f"\nRun {run}/5")

    _, elapsed = eclat(
        transactions,
        MIN_SUPPORT
    )

    execution_times.append(elapsed)

    print(
        "Execution time:",
        round(elapsed, 4),
        "seconds"
    )


average_time = sum(execution_times) / len(execution_times)

print("\nExecution times:", execution_times)

print(
    "Average execution time:",
    round(average_time, 4),
    "seconds"
)

print("\nECLAT EXPERIMENT COMPLETED!")
