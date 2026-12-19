"""SQL & relational thinking: joins that copy rows and joins that lose them.

A tiny relational engine in plain Python (join, group by, window) runs the queries of the page
and compares the revenue in the result with the revenue in the orders table.
"""
import matplotlib.pyplot as plt

# --- knobs (same as on the page) ---------------------------------------
QUESTION = "trap"      # revenue, trap, folded first, running total, latest
JOIN = "INNER"         # INNER, LEFT, RIGHT, FULL
ADA_COMPLAINTS = 2     # 0 to 4
MIN_AMOUNT = 0         # only orders of at least this amount
FILTER_IN = "WHERE"    # WHERE (after the join) or ON (part of the join)

customers = [{"id": i, "name": n} for i, n in enumerate(["Ada", "Bob", "Chen", "Dora", "Eli"], 1)]
orders = [dict(zip(["no", "customer", "day", "amount"], row)) for row in [
    (101, 1, 1, 40), (102, 1, 4, 25), (103, 2, 2, 60), (104, 3, 1, 15), (105, 3, 3, 35), (106, 3, 6, 20),
    (107, 9, 5, 50)]]      # customer 9 was deleted
complaints = [{"complaint": f"T{i}", "customer": c} for i, c in enumerate([1] * ADA_COMPLAINTS + [3, 5], 1)]


# --- the engine: a table is a list of dicts, a missing partner gives None ---
def join(left, right, match, kind):
    """Try every pair of rows and keep the pairs that match. LEFT, RIGHT and FULL also keep lonely rows."""
    left_columns = {c: None for row in left for c in row}
    right_columns = {c: None for row in right for c in row}
    result, used = [], set()
    for a in left:
        partners = [i for i, b in enumerate(right) if match(a, b)]
        used.update(partners)
        result += [{**a, **right[i]} for i in partners]
        if not partners and kind in ("LEFT", "FULL"):
            result.append({**a, **right_columns})
    if kind in ("RIGHT", "FULL"):
        result += [{**left_columns, **b} for i, b in enumerate(right) if i not in used]
    return result


def group_by(rows, key):
    """One list of rows per value of the key."""
    groups = {}
    for row in rows:
        groups.setdefault(row[key], []).append(row)
    return groups


def total(rows, column):
    """SUM skips NULLs. If there is nothing to add, the answer is NULL."""
    values = [r[column] for r in rows if r[column] is not None]
    return sum(values) if values else None


def big_enough(row):
    return row["amount"] is not None and row["amount"] >= MIN_AMOUNT   # NULL >= 30 is not true


# --- the queries ----------------------------------------------------------
in_on, in_where = [MIN_AMOUNT > 0 and FILTER_IN == place for place in ("ON", "WHERE")]
c_orders = [{"c": o["customer"], "no": o["no"], "day": o["day"], "amount": o["amount"]} for o in orders]
c_complaints = [{"k": t["customer"], "complaint": t["complaint"]} for t in complaints]

joined = join(customers, c_orders, lambda c, o: c["id"] == o["c"] and (not in_on or big_enough(o)), JOIN)
if QUESTION == "trap":                  # a second one-to-many join multiplies the rows
    joined = join(joined, c_complaints, lambda r, t: r["id"] == t["k"], JOIN)
if in_where:
    joined = [r for r in joined if big_enough(r)]

if QUESTION in ("revenue", "trap"):
    result = [{"name": rows[0]["name"], "rows": len(rows), "revenue": total(rows, "amount")}
              for rows in group_by(joined, "id").values()]
elif QUESTION == "folded first":        # every table gets one row per customer BEFORE the join
    revenue = [{"c": k, "revenue": total(rows, "amount")}
               for k, rows in group_by([o for o in c_orders if big_enough(o)], "c").items()]
    counts = [{"k": k, "complaints": len(rows)} for k, rows in group_by(c_complaints, "k").items()]
    joined = join(join(customers, revenue, lambda c, r: c["id"] == r["c"], JOIN),
                  counts, lambda r, t: r["id"] == t["k"], JOIN)
    result = [{"name": r["name"], "complaints": r["complaints"], "revenue": r["revenue"]} for r in joined]
else:                                   # window functions: every row stays
    result = []
    for rows in group_by(joined, "id").values():
        rows.sort(key=lambda r: r["day"] or 0, reverse=QUESTION == "latest")
        for i, r in enumerate(rows):
            extra = {"rn": i + 1} if QUESTION == "latest" else {"running": total(rows[:i + 1], "amount")}
            result.append({"name": r["name"], "day": r["day"], "amount": r["amount"], **extra})

# what the result says about each customer, next to the truth
money = "revenue" if QUESTION in ("revenue", "trap", "folded first") else "amount"
kept = [r for r in result if r.get("rn", 1) == 1]
names = [c["name"] for c in customers] + [None]
ids = [c["id"] for c in customers] + [9]
truth = [sum(o["amount"] for o in orders if o["customer"] == i and big_enough(o)) for i in ids]
said = [total([r for r in kept if r["name"] == n], money) or 0 for n in names]

# --- draw ---------------------------------------------------------------
fig, (lines, bars) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", width_ratios=[1.35, 1])
color = {1: "C0", 2: "C1", 3: "C2", 4: "C6", 5: "C3", 9: "0.5"}
box = dict(boxstyle="round,pad=0.3", lw=0)
for x, title, rows in [(0, "orders", [(o["customer"], f"{o['no']}:  {o['amount']}") for o in orders]),
                       (1, "customers", [(c["id"], f"{c['id']}  {c['name']}") for c in customers]),
                       (2, "complaints", [(t["customer"], t["complaint"]) for t in complaints])]:
    lines.text(x, 1, title, ha="center", weight="bold")
    for i, (who, label) in enumerate(rows):
        lines.text(x, -i, label, ha="center", va="center", bbox={**box, "fc": color[who], "alpha": 0.25})
        if x != 1 and who <= 5 and (x == 2 or big_enough(orders[i])):
            lines.plot([x + (0.2 if x == 0 else -0.12), 1 + (-0.18 if x == 0 else 0.18)], [-i, -(who - 1)], color=color[who])
lines.set(xlim=(-0.35, 2.3), ylim=(-6.6, 1.5))
lines.axis("off")

x = range(len(names))
bars.bar([i - 0.2 for i in x], truth, 0.38, color="0.5", label="in the orders table")
bars.bar([i + 0.2 for i in x], said, 0.38, color=["C2" if a == b else "C7" for a, b in zip(said, truth)],
         label="in the result (red: wrong)")
bars.set_xticks(list(x), [n or "no. 9" for n in names])
bars.set(title=f"{QUESTION}, {JOIN} JOIN", ylabel="revenue", ylim=(0, 1.3 * max(truth + said)))
bars.legend(loc="upper right")

print(f"question: {QUESTION}, {JOIN} JOIN, rows after the joins: {len(joined)}\n")
print("".join(f"{c:>12}" for c in result[0]))
for row in result:
    print("".join(f"{'NULL' if v is None else v:>12}" for v in row.values()))
print(f"\nrevenue in the orders table {sum(truth)}, in the result {sum(said)}")
plt.show()
