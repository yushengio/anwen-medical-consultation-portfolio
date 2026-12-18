"""运营统计的会话编排与可验证图表。"""
import asyncio
import json
import math
from decimal import Decimal
from uuid import uuid4

from loguru import logger
from redis.exceptions import WatchError

from src.agents.context import UserContext
from src.agents.knowledge import nl2sql
from src.agents.knowledge.sql_policy import SQLAccess

HISTORY_TTL = 1800


def display_value(value):
    if isinstance(value, Decimal):
        try:
            number = float(value)
        except (OverflowError, ValueError):
            return str(value)
        return number if math.isfinite(number) and Decimal(str(number)) == value else str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def format_table(rows: list[dict]) -> dict:
    columns = list(dict.fromkeys(column for row in rows for column in row))
    return {"columns": columns, "rows": [[display_value(row.get(column)) for column in columns] for row in rows]}


def chart_option(table: dict) -> dict | None:
    columns, rows = table["columns"], table["rows"]
    if len(columns) < 2 or not rows:
        return None
    series = []
    for index, name in enumerate(columns[1:], 1):
        values = [row[index] for row in rows]
        if any(type(value) in {int, float} for value in values) and all(
            value is None or type(value) in {int, float} for value in values
        ):
            series.append({"name": name, "type": "bar", "data": values})
    if not series:
        return None
    return {
        "tooltip": {"trigger": "axis", "renderMode": "richText"},
        "xAxis": {"type": "category", "data": [row[0] for row in rows]},
        "yAxis": {"type": "value"},
        "series": series,
    }


async def release_lock(redis, key, token):
    async with redis.pipeline(transaction=True) as pipe:
        while True:
            try:
                await pipe.watch(key)
                if await pipe.get(key) not in {token, token.encode()}:
                    return
                pipe.multi()
                pipe.delete(key)
                await pipe.execute()
                return
            except WatchError:
                continue


async def run_query(question: str, context: UserContext, llm, db, redis, *, trace_enabled: bool = False) -> dict:
    access = SQLAccess(context.user_id, context.role, context.department_id)
    if not access.permitted:
        return {"status": "forbidden", "message": "当前账号无权查询运营数据。"}
    key = f"chatbi:v1:{context.user_id}:{context.role}:{context.department_id}:{context.session_id}"
    lock_key = key + ":lock"
    token = uuid4().hex
    try:
        async with asyncio.timeout(45):
            while not await redis.set(lock_key, token, nx=True, ex=60):
                await asyncio.sleep(0.025)
            raw = await redis.get(key)
            if raw:
                try:
                    previous = json.loads(raw)
                except (TypeError, ValueError):
                    previous = None
            else:
                previous = None
            rows, sql = await nl2sql.search_sql_raw(question, llm, db, access=access, previous=previous)
            if isinstance(rows, str):
                response = {"status": "timeout" if "超时" in rows else "failed", "message": rows}
                if trace_enabled:
                    response["trace"] = {
                        "entry": "chatbi", "nodes": ["load_history", "generate_sql", "validate_sql"],
                        "sql_status": "blocked_or_failed", "table": {"columns": [], "rows": []},
                        "chart": None,
                        "blocked_sql_example": {
                            "sql": "DELETE FROM consultations", "blocked": True,
                            "reason": "只读 SELECT 白名单策略",
                        },
                    }
                return response
            table = format_table(rows)
            summary = {"columns": table["columns"], "row_count": len(rows), "preview": table["rows"][:3]}
            await redis.set(key, json.dumps(
                {"question": question, "sql": sql, "summary": summary}, ensure_ascii=False, allow_nan=False,
            ), ex=HISTORY_TTL)
    except TimeoutError:
        return {"status": "timeout", "message": "运营查询超时，请稍后重试。"}
    except Exception as error:
        logger.warning("运营查询会话失败 | type={}", type(error).__name__)
        return {"status": "failed", "message": "运营查询暂时不可用，请稍后重试。"}
    finally:
        try:
            await release_lock(redis, lock_key, token)
        except Exception as error:
            logger.warning("运营会话锁释放失败 | type={}", type(error).__name__)
    if not rows:
        response = {"status": "empty", "table": table, "chart": None}
        chart = None
    else:
        chart = chart_option(table)
        response = {"status": "success", "table": table, "chart": chart}
    if trace_enabled:
        response["trace"] = {
            "entry": "chatbi",
            "nodes": ["load_history", "generate_sql", "validate_sql", "execute_read", "format_table", "build_chart"],
            "sql_status": "success" if rows else "empty",
            "sql": sql,
            "table": table,
            "chart": chart,
        }
    return response
