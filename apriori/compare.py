
# ============================================================
# APRIORI VS ECLAT - PERFORMANCE COMPARISON
# Imports the algorithms from apriori.py and eclat.py
# ============================================================

import time
import pandas as pd
import matplotlib.pyplot as plt

from apriori import apriori, transactions
from eclat import eclat


# ============================================================
# 1. CONFIGURATION
# ============================================================

MIN_SUPPORT = 0.01
NUMBER_OF_RUNS = 5

print("=" * 65)
print("APRIORI VS ECLAT COMPARISON")
print("=" * 65)

print("\nNumber of transactions:", len(transactions))
print("Minimum support:", MIN_SUPPORT)
print("Number of runs:", NUMBER_OF_RUNS)


# ============================================================
# 2. RUN APRIORI FIVE TIMES
# ============================================================

print("\n[1] BENCHMARKING APRIORI")

apriori_times = []
apriori_results = None

for run in range(NUMBER_OF_RUNS):

    print(f"Apriori run {run + 1}/{NUMBER_OF_RUNS}")

    start = time.perf_counter()

    results, _ = apriori(
        transactions,
        MIN_SUPPORT
    )

    elapsed = time.perf_counter() - start

    apriori_times.append(elapsed)

    if apriori_results is None:
        apriori_results = results

    print(f"Execution time: {elapsed:.4f} seconds")


# ============================================================
# 3. RUN ECLAT FIVE TIMES
# ============================================================

print("\n[2] BENCHMARKING ECLAT")

eclat_times = []
eclat_results = None

for run in range(NUMBER_OF_RUNS):

    print(f"ECLAT run {run + 1}/{NUMBER_OF_RUNS}")

    start = time.perf_counter()

    results, _ = eclat(
        transactions,
        MIN_SUPPORT
    )

    elapsed = time.perf_counter() - start

    eclat_times.append(elapsed)

    if eclat_results is None:
        eclat_results = results

    print(f"Execution time: {elapsed:.4f} seconds")


# ============================================================
# 4. CALCULATE AVERAGE EXECUTION TIMES
# ============================================================

average_apriori = sum(apriori_times) / NUMBER_OF_RUNS
average_eclat = sum(eclat_times) / NUMBER_OF_RUNS

print("\n" + "=" * 65)
print("PERFORMANCE RESULTS")
print("=" * 65)

print("\nApriori execution times:", apriori_times)
print("ECLAT execution times:", eclat_times)

print("\nApriori average:", round(average_apriori, 4), "seconds")
print("ECLAT average:", round(average_eclat, 4), "seconds")


# ============================================================
# 5. VERIFY ALGORITHM RESULTS
# ============================================================

print("\n[3] VERIFYING FREQUENT ITEMSETS")

apriori_itemsets = set(apriori_results.keys())
eclat_itemsets = set(eclat_results.keys())

print("Apriori frequent itemsets:", len(apriori_itemsets))
print("ECLAT frequent itemsets:", len(eclat_itemsets))

if apriori_itemsets == eclat_itemsets:

    print("\nSUCCESS: Both algorithms found exactly the same itemsets!")

    supports_match = all(
        abs(apriori_results[item] - eclat_results[item]) < 1e-10
        for item in apriori_itemsets
    )

    print("Support values match:", supports_match)

else:

    print("\nWARNING: The algorithms produced different itemsets!")

    print("Missing from ECLAT:", len(apriori_itemsets - eclat_itemsets))
    print("Missing from Apriori:", len(eclat_itemsets - apriori_itemsets))


# ============================================================
# 6. DETERMINE THE FASTER ALGORITHM
# ============================================================

print("\n[4] ALGORITHM COMPARISON")

if average_apriori < average_eclat:

    difference = average_eclat - average_apriori

    percentage = (
        difference / average_eclat
    ) * 100

    print("Apriori is faster.")
    print(f"Apriori is {percentage:.2f}% faster than ECLAT.")

elif average_eclat < average_apriori:

    difference = average_apriori - average_eclat

    percentage = (
        difference / average_apriori
    ) * 100

    print("ECLAT is faster.")
    print(f"ECLAT is {percentage:.2f}% faster than Apriori.")

else:

    print("Both algorithms have the same average execution time.")


# ============================================================
# 7. SAVE COMPARISON RESULTS
# ============================================================

comparison_df = pd.DataFrame({

    "Algorithm": ["Apriori", "ECLAT"],

    "Run 1": [apriori_times[0], eclat_times[0]],
    "Run 2": [apriori_times[1], eclat_times[1]],
    "Run 3": [apriori_times[2], eclat_times[2]],
    "Run 4": [apriori_times[3], eclat_times[3]],
    "Run 5": [apriori_times[4], eclat_times[4]],

    "Average Time": [average_apriori, average_eclat],

    "Frequent Itemsets": [
        len(apriori_itemsets),
        len(eclat_itemsets)
    ]

})

comparison_df.to_csv(
    "algorithm_comparison.csv",
    index=False
)

print("\nComparison saved to algorithm_comparison.csv")


# ============================================================
# 8. CREATE PERFORMANCE GRAPH
# ============================================================

plt.figure(figsize=(9, 6))

algorithms = ["Apriori", "ECLAT"]

average_times = [
    average_apriori,
    average_eclat
]

plt.bar(
    algorithms,
    average_times
)

plt.title("Apriori vs ECLAT - Average Execution Time")
plt.xlabel("Algorithm")
plt.ylabel("Average Execution Time (seconds)")

plt.tight_layout()

plt.savefig(
    "apriori_vs_eclat.png",
    dpi=300
)

plt.show()


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("FINAL RESEARCH SUMMARY")
print("=" * 65)

print("Dataset: Steam Video Games")
print("Transactions:", len(transactions))
print("Minimum support:", MIN_SUPPORT)

print("\nApriori:")
print("Frequent itemsets:", len(apriori_itemsets))
print("Average execution:", round(average_apriori, 4), "seconds")

print("\nECLAT:")
print("Frequent itemsets:", len(eclat_itemsets))
print("Average execution:", round(average_eclat, 4), "seconds")

print("\nRESULTS SAVED SUCCESSFULLY!")
