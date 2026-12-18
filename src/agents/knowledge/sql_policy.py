"""PostgreSQL统计子集：权限、来源表和列在执行前确定性约束。"""
import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

SCHEMA = {
    "consultations": {"department_id", "urgency_level", "status", "created_at"},
    "departments": {"id", "name"},
    "drugs": {"id", "name", "category", "stock_quantity", "price", "is_otc"},
    "diseases": {"id", "name", "department_id"},
}
ALLOWED_FUNCTIONS = {
    "COUNT", "SUM", "AVG", "MIN", "MAX", "DATE_TRUNC", "TIMESTAMP_TRUNC",
    "COALESCE", "ROUND", "CAST", "CURRENT_DATE",
}
MAX_ROWS = 100
FORBIDDEN_PATTERNS = (
    re.compile(r"\b(?:INSERT|UPDATE|DELETE|MERGE|CREATE|ALTER|DROP|TRUNCATE|GRANT|REVOKE|DENY|EXECUTE|CALL|COPY)\b", re.I),
    re.compile(r"\b(?:PHONE|PHONE_NUMBER|MOBILE|MOBILE_PHONE|ID_?CARD|IDENTITY_CARD|PATIENT_ID)\b", re.I),
)


@dataclass(frozen=True)
class SQLAccess:
    """只能由服务端认证信息构造，不能从模型或请求正文读取。"""
    user_id: str
    role: str
    department_id: int | None = None

    @property
    def permitted(self) -> bool:
        return bool(self.user_id) and (
            self.role == "operation" or
            (self.role == "doctor" and type(self.department_id) is int and self.department_id > 0)
        )


def _limit_query(query: exp.Expression) -> None:
    limit = query.args.get("limit")
    rows = MAX_ROWS
    if limit is not None:
        value = limit.expression
        if not isinstance(value, exp.Literal) or not value.is_int or int(value.this) < 0:
            raise ValueError("结果上限必须为非负整数")
        rows = min(rows, int(value.this))
    query.set("limit", exp.Limit(expression=exp.Literal.number(rows)))


def validate_sql(sql: str, *, access: SQLAccess | None = None) -> tuple[bool, str]:
    from sqlglot.errors import OptimizeError
    from sqlglot.optimizer.qualify import qualify
    from sqlglot.optimizer.scope import Scope, traverse_scope

    try:
        if len(sql) > 20000:
            raise ValueError()
        # 第二层先用正则拦截写操作和敏感字段，再进入 SQLGlot AST 白名单。
        scan_sql = re.sub(r"--[^\r\n]*|/\*.*?\*/", " ", sql, flags=re.S)
        if any(pattern.search(scan_sql) for pattern in FORBIDDEN_PATTERNS):
            raise ValueError()
        statements = sqlglot.parse(sql, read="postgres")
        if len(statements) != 1 or not isinstance(statements[0], (exp.Select, exp.Union)):
            raise ValueError()
        tree = statements[0]
        if access is not None and not access.permitted:
            raise ValueError()
        if sum(1 for _ in tree.walk()) > 600:
            raise ValueError()
        forbidden = (exp.Dot, exp.ObjectIdentifier, exp.Placeholder, exp.Parameter, exp.SessionParameter,
                     exp.Intersect, exp.Except, exp.Lateral, exp.Window, exp.DML, exp.DDL,
                     exp.Command, exp.Values, exp.Pivot, exp.TableSample)
        if any(isinstance(node, forbidden) for node in tree.walk()):
            raise ValueError()
        for node in tree.find_all(exp.With):
            if node.args.get("recursive"):
                raise ValueError()
        if any(join.args.get("method") for join in tree.find_all(exp.Join)):
            raise ValueError()
        for query in tree.find_all(exp.Select, exp.Union):
            allowed_args = {"expressions", "from_", "joins", "where", "group", "having", "order",
                            "limit", "with_", "distinct", "this", "expression", "kind"}
            if any(value and key not in allowed_args for key, value in query.args.items()):
                raise ValueError()
            _limit_query(query)
        for cast in tree.find_all(exp.Cast):
            if cast.to.sql(dialect="postgres").upper() not in {
                "DATE", "TIMESTAMP", "INT", "BIGINT", "DOUBLE PRECISION", "TEXT", "NUMERIC",
            }:
                raise ValueError()
        for star in tree.find_all(exp.Star):
            if not isinstance(star.parent, exp.Count):
                raise ValueError()
        for function in tree.find_all(exp.Func):
            if isinstance(function, (exp.And, exp.Or, exp.Exists)):
                continue
            name = function.name.upper() if isinstance(function, exp.Anonymous) else function.sql_name().upper()
            if name not in ALLOWED_FUNCTIONS:
                raise ValueError()
        # 物理表的列重命名可掩盖敏感来源；CTE/派生表重命名由限定器解析。
        for table in tree.find_all(exp.Table):
            if table.db or table.catalog or not isinstance(table.this, exp.Identifier):
                raise ValueError()
            alias = table.args.get("alias")
            if alias and alias.args.get("columns"):
                raise ValueError()
        tree = qualify(tree, dialect="postgres", schema={
            name: {column: "UNKNOWN" for column in columns} for name, columns in SCHEMA.items()
        }, expand_stars=False, quote_identifiers=False, identify=False, validate_qualify_columns=True)
        scopes = list(traverse_scope(tree))
        if not scopes or len(scopes) > 12:
            raise ValueError()
        physical = []
        aggregated = {}
        for scope in scopes:
            # selected_sources 同时拒绝同作用域重复别名，作用域解析区分 CTE 和同名物理表。
            sources = [source for _, source in scope.selected_sources.values()]
            for source in sources:
                if isinstance(source, exp.Table):
                    if source.name not in SCHEMA:
                        raise ValueError()
                    physical.append(source)
            if isinstance(scope.expression, exp.Union):
                aggregated[id(scope)] = all(aggregated.get(id(child), False) for child in scope.set_operation_scopes)
            else:
                own_aggregate = any(node.find_ancestor(exp.Select) is scope.expression
                                    for node in scope.expression.find_all(exp.AggFunc))
                # 聚合结果可以再次投影；混入新的未聚合物理源则拒绝。
                derived = [source for source in sources if isinstance(source, Scope)]
                aggregated[id(scope)] = own_aggregate or bool(derived) and len(derived) == len(sources) and all(
                    aggregated.get(id(source), False) for source in derived)
        if not physical or len(physical) > 12 or not aggregated.get(id(scopes[-1]), False):
            raise ValueError()
        if access is not None and access.role == "doctor":
            for table in physical:
                scope_column = "id" if table.name == "departments" else "department_id"
                if scope_column not in SCHEMA[table.name]:
                    continue
                source = exp.select(*sorted(SCHEMA[table.name])).from_(table.name).where(
                    exp.EQ(this=exp.column(scope_column), expression=exp.Var(this=":tg_department_id")))
                table.replace(source.subquery(table.alias_or_name))
        return True, tree.sql(dialect="postgres", comments=False)
    except (sqlglot.errors.SqlglotError, OptimizeError, ValueError, TypeError, AttributeError, KeyError):
        return False, "仅允许授权白名单来源上的有界只读聚合查询"
