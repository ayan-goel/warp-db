"""Equivalent relational expressions used by the competitors."""

from pathlib import Path

QUERIES = Path(__file__).resolve().parents[2] / "queries"
FILES = {"q3": "q3_derived", "q6": "q6_derived", "tape": "turnover", "early": "turnover_preaggregate"}


def sql(kind):
    return (QUERIES / f"{FILES[kind]}.sql").read_text()


def projected(kind, tables):
    # Load only columns referenced by the chosen query on each invocation.
    if kind == "q6":
        return {"lineitems": {k: v for k, v in tables["lineitems"].items() if k != "order_id"}}
    if kind == "q3":
        return {**tables, "lineitems": {k: v for k, v in tables["lineitems"].items() if k != "quantity"}}
    return tables


def frames(columns):
    import cudf
    return {name: cudf.DataFrame(table) for name, table in columns.items()}


def evaluate(kind, tables):
    if kind == "q6":
        items = tables["lineitems"]
        selected = items[(items.ship_date >= 19940101) & (items.ship_date < 19950101) &
                         (items.discount_pct >= 5) & (items.discount_pct <= 7) & (items.quantity < 24)]
        return [(int((selected.price_cents.astype("int64") * selected.discount_pct).sum()),)]
    if kind == "q3":
        buyers, orders, lines = (tables[k] for k in ("customers", "orders", "lineitems"))
        eligible = orders[orders.order_date < 19950315].merge(
            buyers[buyers.segment == 1][["customer_id"]], on="customer_id")
        matches = lines[lines.ship_date > 19950315].merge(eligible, on="order_id")
        matches["revenue"] = matches.price_cents.astype("int64") * (100 - matches.discount_pct)
        keys = ["order_id", "order_date", "priority"]
        groups = matches.groupby(keys, sort=False).revenue.sum().reset_index()
        result = groups.sort_values(["revenue", "order_date", "order_id"], ascending=[False, True, True])
        columns = [*keys, "revenue"]
    else:
        trades = tables["trades"]
        selected = trades[(trades.ts >= 100) & (trades.ts < 110)]
        selected["turnover"] = selected.price_ticks * selected.qty
        if kind == "early":
            # Aggregate before the join on the same keys as WarpDB. Sum
            # partial counts so duplicate labels still multiply contributions.
            partial = selected.groupby("symbol_id", sort=False).turnover.agg(["sum", "count"])
            partial = partial.rename(columns={"sum": "turnover", "count": "matches"}).reset_index()
            matches = partial.merge(tables["labels"], on="symbol_id")
            groups = matches.groupby("portfolio_id", sort=False)[["turnover", "matches"]].sum()
        else:
            matches = selected[["symbol_id", "turnover"]].merge(tables["labels"], on="symbol_id")
            groups = matches.groupby("portfolio_id", sort=False).turnover.agg(["sum", "count"])
            groups = groups.rename(columns={"sum": "turnover", "count": "matches"})
        result = groups.reset_index().sort_values(["turnover", "portfolio_id"], ascending=[False, True])
        columns = ["portfolio_id", "turnover", "matches"]
    return [tuple(row) for row in result.head(10)[columns].to_numpy().tolist()]
