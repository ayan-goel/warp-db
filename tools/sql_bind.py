"""Bind the reference SQL shape to WarpDB's typed turnover plan."""

from dataclasses import dataclass
from functools import cache
import json

import duckdb


@dataclass(frozen=True)
class Turnover:
    begin: int
    end: int
    limit: int
    columns: tuple[str, str, str]


def parse(sql):
    # The supplied SQL is data for DuckDB's parser. Never execute it or open
    # referenced tables, even when the first statement looks like a valid query.
    document = json.loads(duckdb.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])
    if document["error"]:
        raise ValueError(f"SQL at byte {document.get('position', 0)}: {document['error_message']}")
    if len(document["statements"]) != 1:
        raise ValueError("statement at byte 0: expected exactly one SELECT")
    return document["statements"][0]


@cache
def reference():
    # Keep the validation template independent of the user-supplied SQL file.
    # Integer positions are placeholders. The matcher checks their AST types.
    return parse("""
        SELECT l.portfolio_id, SUM(t.price_ticks * t.qty) AS turnover, COUNT(*) AS matches
        FROM trades t JOIN labels l ON t.symbol_id = l.symbol_id
        WHERE t.ts >= 0 AND t.ts < 0 GROUP BY l.portfolio_id
        ORDER BY turnover DESC, l.portfolio_id ASC LIMIT 1
    """)


def reject(operator, offset, reason="unsupported expression"):
    raise ValueError(f"{operator} at byte {offset}: {reason}")


def integer(expr, name, minimum, maximum):
    value = int(expr["literal"]["text"])
    if not minimum <= value <= maximum:
        reject(name, expr["query_location"], f"expected integer in [{minimum}, {maximum}]")
    return value


def bind(sql):
    statement = parse(sql)
    node = statement["node"]
    join = node.get("from_table") or {}
    selected = node.get("select_list", [])
    if node["type"] != "SELECT_NODE" or len(selected) != 3:
        reject("SELECT", 0, "expected portfolio, SUM and COUNT(*)")
    if join.get("type") != "JOIN":
        reject("FROM", join.get("query_location", 0), "expected trades JOIN labels")

    left, right = join["left"], join["right"]
    names = {"t": (left.get("alias") or "trades").lower(),
             "l": (right.get("alias") or "labels").lower()}
    if names["t"] == names["l"]:
        reject("JOIN", right.get("query_location", 0), "duplicate table alias")
    portfolio = selected[0].get("alias") or "portfolio_id"
    turnover = selected[1].get("alias")
    matches = selected[2].get("alias") or "matches"
    columns = (portfolio, turnover, matches)
    if not turnover or len({name.lower() for name in columns}) != 3:
        reject("SELECT", selected[1].get("query_location", 0), "expected unique output aliases")
    if "portfolio_id" in (turnover.lower(), matches.lower()):
        reject("SELECT", selected[1].get("query_location", 0), "aggregate shadows grouping key")

    def column(actual, expected, path, location):
        pieces = [part.lower() for part in actual]
        if expected == ["turnover"]:
            if pieces != [turnover.lower()]:
                reject("ORDER BY", location, "expected SUM alias")
            return
        role, key = expected
        if pieces == [names[role], key]:
            return
        # Only symbol_id exists on both sides. Its qualifier is mandatory.
        if key != "symbol_id" and pieces == [key]:
            return
        if key == "portfolio_id" and pieces == [portfolio.lower()] and (
                "group_expressions" in path or "orders" in path):
            return
        reject(path, location, f"expected {names[role]}.{key}")

    def match(actual, expected, path="SELECT", location=0):
        # Compare the entire parsed tree. Matching only projected expressions
        # would let extra filters, DISTINCT or OFFSET silently change the answer.
        if isinstance(actual, dict):
            location = actual.get("query_location", location)
        if type(actual) is not type(expected):
            reject(path, location)
        if isinstance(expected, dict):
            if actual.keys() != expected.keys():
                reject(path, location, f"unsupported {actual.get('type', 'operator')}")
            for key, value in expected.items():
                if key in ("query_location", "query_location_length"):
                    continue
                if key == "alias" and any(actual is item for item in (left, right, *selected)):
                    continue
                if key == "text" and expected.get("kind") == "INTEGER":
                    continue
                if key == "column_names":
                    column(actual[key], value, path, location)
                elif key == "type" and value == "ASCENDING" and actual[key] == "ORDER_DEFAULT":
                    continue
                else:
                    match(actual[key], value, f"{path}.{key}", location)
        elif isinstance(expected, list):
            if len(actual) != len(expected):
                reject(path, location, "unexpected number of expressions")
            for item, template in zip(actual, expected):
                match(item, template, path, location)
        elif isinstance(expected, str):
            if actual.lower() != expected.lower():
                reject(path, location, f"expected {expected}")
        elif actual != expected:
            reject(path, location)

    match(statement, reference())
    lower, upper = node["where_clause"]["children"]
    begin = integer(lower["right"], "WHERE", -(1 << 63), (1 << 63) - 1)
    end = integer(upper["right"], "WHERE", -(1 << 63), (1 << 63) - 1)
    limit = integer(node["modifiers"][1]["limit"], "LIMIT", 1, (1 << 64) - 1)
    return Turnover(begin, end, limit, columns)
