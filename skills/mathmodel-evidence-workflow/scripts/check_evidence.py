#!/usr/bin/env python3
"""Check explicit CSV evidence claims against a local project."""

import argparse
import csv
import json
import sys
from decimal import Decimal, DecimalException
from functools import cache
from pathlib import Path


REQUIRED_FIELDS = {"id", "table", "where", "column", "expected"}
ALLOWED_FIELDS = REQUIRED_FIELDS | {"abs_tol"}


def reject_nonfinite(token):
    raise ValueError(f"Non-finite JSON number: {token}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}.")
        result[key] = value
    return result


def validate_checks(checks):
    if not isinstance(checks, list) or not checks:
        raise ValueError("Expected a non-empty JSON array of checks.")

    ids = set()
    for position, check in enumerate(checks, start=1):
        if not isinstance(check, dict):
            raise ValueError(f"Check {position} must be an object.")
        missing = REQUIRED_FIELDS - check.keys()
        unknown = check.keys() - ALLOWED_FIELDS
        if missing or unknown:
            raise ValueError(
                f"Check {position}: missing fields {sorted(missing)}, unknown fields {sorted(unknown)}."
            )
        for field in ("id", "table", "column"):
            if not isinstance(check[field], str) or not check[field].strip():
                raise ValueError(f"Check {position}: {field} must be a non-empty string.")

        name = check["id"]
        if name in ids:
            raise ValueError(f"Duplicate check id: {name!r}.")
        ids.add(name)
        selectors = check["where"]
        if not isinstance(selectors, dict) or not selectors or any(
            not column.strip() or not isinstance(value, str) for column, value in selectors.items()
        ):
            raise ValueError(f"{name}: where must map one or more column names to strings.")
        expected = check["expected"]
        if not isinstance(expected, (str, Decimal)):
            raise ValueError(f"{name}: expected must be a number or string.")
        if "abs_tol" in check:
            tolerance = check["abs_tol"]
            if not isinstance(expected, Decimal) or not isinstance(tolerance, Decimal) or tolerance < 0:
                raise ValueError(f"{name}: abs_tol requires a numeric expected value and a non-negative number.")
    return checks


@cache
def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        columns = reader.fieldnames
        if not columns or not all(column.strip() for column in columns) or len(set(columns)) != len(columns):
            raise ValueError("CSV header is missing or contains blank or duplicate columns.")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Invalid CSV row ending at line {reader.line_num}: wrong number of fields.")
            rows.append(row)
        return set(columns), rows


def check_value(root, check):
    relative = Path(check["table"])
    if relative.is_absolute():
        raise ValueError("Table path must be relative to the project root.")
    table = (root / relative).resolve()
    if not table.is_relative_to(root) or not table.is_file():
        raise ValueError(f"Table must be an existing file inside the project root: {relative}")

    columns, rows = read_table(table)
    selectors = check["where"]
    target = check["column"]
    missing = (selectors.keys() | {target}) - columns
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}.")
    matches = [row[target] for row in rows if all(row[key] == value for key, value in selectors.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one matching row, found {len(matches)} for {selectors!r}.")

    actual, = matches
    expected = check["expected"]
    if isinstance(expected, str):
        if actual != expected:
            raise ValueError(f"Expected {expected!r}, found {actual!r}.")
        return

    try:
        number = Decimal(actual)
    except DecimalException as error:
        raise ValueError(f"Expected a finite number, found {actual!r}.") from error
    if not number.is_finite():
        raise ValueError(f"Expected a finite number, found {actual!r}.")
    tolerance = check.get("abs_tol", Decimal(0))
    if number == expected or (tolerance and abs(number - expected) <= tolerance):
        return
    raise ValueError(f"Expected {expected} ± {tolerance}, found {actual!r}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", type=Path, help="JSON array of evidence checks")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root for CSV paths")
    args = parser.parse_args()

    try:
        root = args.root.resolve()
        if not root.is_dir():
            raise ValueError(f"Project root is not a directory: {root}")
        checks = validate_checks(json.loads(
            args.checks.read_text(encoding="utf-8-sig"),
            parse_float=Decimal,
            parse_int=Decimal,
            parse_constant=reject_nonfinite,
            object_pairs_hook=unique_object,
        ))
    except (OSError, ValueError, RuntimeError, DecimalException) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    failures = 0
    for check in checks:
        try:
            check_value(root, check)
        except (OSError, ValueError, RuntimeError, csv.Error, DecimalException) as error:
            failures += 1
            print(f"FAIL {check['id']}: {check['table']} · {error}")
        else:
            print(f"PASS {check['id']}")
    print(f"{len(checks) - failures}/{len(checks)} checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
