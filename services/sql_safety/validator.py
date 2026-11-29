"""AST-based SQL safety validator for SQLite analytical queries (Phase 6)."""

from dataclasses import dataclass

import sqlglot
from sqlglot import errors as sqlglot_errors
from sqlglot import exp

from config.settings import settings

ALLOWED_TABLES: frozenset[str] = frozenset(
    {"customers", "products", "locations", "orders", "order_items"}
)

# SQLGlot parses some benign SQLite scalar/aggregate functions as exp.Anonymous.
# Anything outside this explicit allowlist is rejected (fail closed).
ALLOWED_ANONYMOUS_FUNCTIONS: frozenset[str] = frozenset(
    {
        "abs",
        "coalesce",
        "date",
        "datetime",
        "group_concat",
        "ifnull",
        "iif",
        "instr",
        "julianday",
        "length",
        "lower",
        "ltrim",
        "nullif",
        "printf",
        "replace",
        "round",
        "rtrim",
        "strftime",
        "substr",
        "substring",
        "time",
        "total",
        "trim",
        "typeof",
        "upper",
    }
)

FORBIDDEN_EXPRESSION_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Alter,
    exp.Attach,
    exp.Command,
    exp.Commit,
    exp.Create,
    exp.Delete,
    exp.Detach,
    exp.Drop,
    exp.Insert,
    exp.Into,
    exp.Pragma,
    exp.Rollback,
    exp.Set,
    exp.Transaction,
    exp.Update,
)

# Add optional dialect/metadata expressions if present in this sqlglot version
for _optional_expr in (
    "Replace",
    "CurrentVersion",
    "CurrentUser",
    "CurrentSchema",
    "CurrentCatalog",
):
    if hasattr(exp, _optional_expr):
        FORBIDDEN_EXPRESSION_TYPES = FORBIDDEN_EXPRESSION_TYPES + (
            getattr(exp, _optional_expr),
        )


@dataclass(frozen=True)
class ValidationResult:
    """Structured result returned by SQLSafetyValidator."""

    is_valid: bool
    validated_sql: str | None
    reason: str | None
    referenced_tables: tuple[str, ...] = ()
    applied_limit: int | None = None


class SQLSafetyValidator:
    """Defense-in-depth SQLite AST validator permitting only read-only analytical queries."""

    def __init__(
        self,
        allowed_tables: frozenset[str] | set[str] | None = None,
        max_rows: int | None = None,
    ) -> None:
        """Initialize the validator with approved tables and maximum row limit."""
        tables = ALLOWED_TABLES if allowed_tables is None else frozenset(
            t.lower() for t in allowed_tables
        )
        if not tables:
            raise ValueError("allowed_tables must not be empty.")

        resolved_max_rows = settings.sql_max_rows if max_rows is None else max_rows
        if resolved_max_rows <= 0:
            raise ValueError("max_rows must be greater than 0.")

        self.allowed_tables = tables
        self.max_rows = resolved_max_rows

    def validate(self, sql: str) -> ValidationResult:
        """Validate SQL text and return a structured ValidationResult."""
        if not isinstance(sql, str) or not sql.strip():
            return ValidationResult(
                is_valid=False,
                validated_sql=None,
                reason="SQL query must be a non-empty string.",
            )

        try:
            expressions = sqlglot.parse(sql, read="sqlite")
        except sqlglot_errors.ParseError as exc:
            return ValidationResult(
                is_valid=False,
                validated_sql=None,
                reason=f"Malformed SQL syntax: {exc}",
            )
        except Exception as exc:  # pragma: no cover - fail closed on unexpected parser error
            return ValidationResult(
                is_valid=False,
                validated_sql=None,
                reason=f"SQL parser failure: {exc}",
            )

        if not expressions or any(node is None for node in expressions):
            return ValidationResult(
                is_valid=False,
                validated_sql=None,
                reason="SQL query contains no executable SELECT statement.",
            )

        if len(expressions) != 1:
            return ValidationResult(
                is_valid=False,
                validated_sql=None,
                reason=(
                    f"Multiple SQL statements are not allowed (found {len(expressions)})."
                ),
            )

        root = expressions[0]
        if not self._is_allowed_root_query(root):
            return ValidationResult(
                is_valid=False,
                validated_sql=None,
                reason=(
                    f"Only a single SELECT or WITH...SELECT query is allowed; "
                    f"got {type(root).__name__}."
                ),
            )

        rejection_reason, referenced_tables = self._inspect_ast(root)
        if rejection_reason is not None:
            return ValidationResult(
                is_valid=False,
                validated_sql=None,
                reason=rejection_reason,
            )

        limited_root, applied_limit, limit_error = self._enforce_row_limit(root)
        if limit_error is not None:
            return ValidationResult(
                is_valid=False,
                validated_sql=None,
                reason=limit_error,
            )

        validated_sql = limited_root.sql(dialect="sqlite")
        return ValidationResult(
            is_valid=True,
            validated_sql=validated_sql,
            reason=None,
            referenced_tables=tuple(sorted(referenced_tables)),
            applied_limit=applied_limit,
        )

    def _is_allowed_root_query(self, node: exp.Expression) -> bool:
        """Allow only SELECT or set operations (UNION/INTERSECT/EXCEPT) of SELECTs."""
        if isinstance(node, exp.Select):
            return True
        if isinstance(node, (exp.Union, exp.Intersect, exp.Except)):
            left = node.left
            right = node.right
            return (
                left is not None
                and right is not None
                and self._is_allowed_root_query(left)
                and self._is_allowed_root_query(right)
            )
        return False

    def _inspect_ast(self, root: exp.Expression) -> tuple[str | None, set[str]]:
        """Walk the full AST to enforce read-only nodes, tables, CTEs, and functions."""
        cte_names: set[str] = set()
        for with_node in root.find_all(exp.With):
            if with_node.args.get("recursive"):
                return "Recursive CTEs (WITH RECURSIVE) are not allowed.", set()
            for cte in with_node.expressions:
                alias = cte.alias_or_name.strip().lower()
                if alias:
                    cte_names.add(alias)

        referenced_tables: set[str] = set()

        for node in root.walk():
            if isinstance(node, FORBIDDEN_EXPRESSION_TYPES):
                return (
                    f"Prohibited SQL operation detected: {type(node).__name__}.",
                    set(),
                )

            if isinstance(node, exp.Anonymous):
                func_name = (node.name or "").strip().lower()
                if func_name not in ALLOWED_ANONYMOUS_FUNCTIONS:
                    return (
                        f"Disallowed or unrecognized SQL function: '{node.name}'.",
                        set(),
                    )

            if isinstance(node, exp.Table):
                if node.catalog or node.db:
                    qualifier = ".".join(p for p in (node.catalog, node.db) if p)
                    return (
                        f"Database/schema qualifiers ('{qualifier}') are not allowed.",
                        set(),
                    )

                if not isinstance(node.this, exp.Identifier):
                    return (
                        "Table-valued functions or dynamic table expressions are not allowed.",
                        set(),
                    )

                table_name = node.name.strip().lower()
                if not table_name:
                    return "Empty table reference is not allowed.", set()

                if table_name in cte_names:
                    continue

                if table_name not in self.allowed_tables:
                    return (
                        f"Access to table '{node.name}' is not allowed. "
                        f"Approved tables: {sorted(self.allowed_tables)}.",
                        set(),
                    )
                referenced_tables.add(table_name)

        return None, referenced_tables

    def _enforce_row_limit(
        self,
        root: exp.Expression,
    ) -> tuple[exp.Expression, int | None, str | None]:
        """Inject or clamp the top-level LIMIT clause to self.max_rows."""
        updated = root.copy()
        limit_node = updated.args.get("limit")

        if limit_node is None:
            updated = updated.limit(self.max_rows)
            return updated, self.max_rows, None

        limit_expr = limit_node.expression
        if not isinstance(limit_expr, exp.Literal) or limit_expr.is_string:
            return (
                updated,
                None,
                "LIMIT must be a positive integer literal.",
            )

        try:
            requested_limit = int(limit_expr.this)
        except (TypeError, ValueError):
            return updated, None, "LIMIT must be a positive integer literal."

        if requested_limit <= 0:
            return updated, None, "LIMIT must be greater than 0."

        if requested_limit > self.max_rows:
            updated = updated.limit(self.max_rows)
            return updated, self.max_rows, None

        return updated, requested_limit, None


def validate_sql(
    sql: str,
    max_rows: int | None = None,
    allowed_tables: frozenset[str] | set[str] | None = None,
) -> ValidationResult:
    """Validate a SQL query using SQLSafetyValidator."""
    validator = SQLSafetyValidator(allowed_tables=allowed_tables, max_rows=max_rows)
    return validator.validate(sql)
