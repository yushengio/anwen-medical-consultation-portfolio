import psycopg2
import pytest

from scripts.init_postgres import import_data
from src.core.config import get_settings


@pytest.mark.integration
def test_postgres_import_is_idempotent():
    settings = get_settings()
    tables = (
        "departments",
        "symptoms",
        "drugs",
        "diseases",
        "disease_symptoms",
        "disease_drugs",
    )

    def counts() -> tuple[int, ...]:
        with psycopg2.connect(
            host=settings.DB_HOST,
            port=settings.DB_PORT,
            user=settings.DB_USER,
            password=settings.DB_PASSWORD,
            dbname=settings.DB_NAME,
        ) as connection:
            with connection.cursor() as cursor:
                result = []
                for table in tables:
                    cursor.execute(f"SELECT count(*) FROM {table}")
                    result.append(cursor.fetchone()[0])
                return tuple(result)

    import_data()
    first_counts = counts()
    import_data()
    second_counts = counts()

    assert first_counts == second_counts
