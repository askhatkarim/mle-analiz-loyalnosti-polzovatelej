
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


class DataProcessor:
    """Загрузка, обработка и анализ данных Яндекс Афиши."""

    def __init__(self):
        """Инициализация параметров и путей проекта."""

        self.project_dir = Path(__file__).resolve().parent.parent
        self.data_dir = self.project_dir / "data"

        self.orders_path = self.data_dir / "orders.csv"
        self.rates_path = (
            self.data_dir / "final_tickets_tenge_df.csv"
        )

        self.data_dir.mkdir(parents=True, exist_ok=True)

        load_dotenv(self.project_dir / ".env")

        self.df = None
        self.rates = None
        self.df_clean = None
        self.user_profiles = None

    def load_data(self):
        """Выгружает заказы из PostgreSQL и сохраняет в CSV."""

        connection_url = URL.create(
            drivername="postgresql+psycopg2",
            username=os.getenv("DB_USER"),
            password=os.getenv("DB_PWD"),
            host=os.getenv("DB_HOST"),
            port=int(os.getenv("DB_PORT", "6432")),
            database=os.getenv("DB_NAME"),
        )

        engine = create_engine(
            connection_url,
            connect_args={
                "sslmode": "require",
                "connect_timeout": 30,
            },
        )

        query = """
        SELECT
            p.user_id,
            p.device_type_canonical,
            p.order_id,
            p.created_dt_msk::date AS order_dt,
            p.created_ts_msk AS order_ts,
            p.currency_code,
            p.revenue,
            p.tickets_count,
            p.created_dt_msk::date
                - LAG(p.created_dt_msk::date) OVER (
                    PARTITION BY p.user_id
                    ORDER BY p.created_ts_msk, p.order_id
                ) AS days_since_prev,
            p.event_id,
            e.event_name_code AS event_name,
            p.service_name,
            e.event_type_main,
            r.region_name,
            c.city_name
        FROM afisha.purchases AS p
        INNER JOIN afisha.events AS e
            ON p.event_id = e.event_id
        INNER JOIN afisha.city AS c
            ON e.city_id = c.city_id
        INNER JOIN afisha.regions AS r
            ON c.region_id = r.region_id
        WHERE p.device_type_canonical IN ('mobile', 'desktop')
            AND e.event_type_main != 'фильм'
        ORDER BY
            p.user_id,
            p.created_ts_msk,
            p.order_id;
        """

        try:
            with engine.connect() as connection:
                orders = pd.read_sql_query(
                    text(query), connection
                )
        finally:
            engine.dispose()

        orders.to_csv(self.orders_path, index=False)

        self.df = pd.read_csv(
            self.orders_path,
            dtype={"user_id": str},
            parse_dates=["order_dt", "order_ts"],
        )

        print("Данные успешно загружены.")
        print(f"Количество заказов: {len(self.df):,}")
        print(f"Количество столбцов: {self.df.shape[1]}")
        print(
            "Уникальных пользователей:",
            self.df["user_id"].nunique(),
        )
        print(
            "Уникальных заказов:",
            self.df["order_id"].nunique(),
        )
        print(f"Данные сохранены в: {self.orders_path}")

        return self.df
        
    def load_exchange_rates(self):
        """Загружает и подготавливает курсы валют."""

        self.rates = pd.read_csv(
            self.rates_path,
            parse_dates=["data"],
        )

        self.rates = self.rates.loc[
            self.rates["cdx"] == "kzt"
        ].copy()

        self.rates["rub_per_tenge"] = (
            self.rates["curs"] / self.rates["nominal"]
        )

        if not self.rates["data"].is_unique:
            raise ValueError("В таблице курсов повторяются даты.")

        print("\nКурсы валют успешно загружены.")
        print(f"Количество записей: {len(self.rates)}")

        return self.rates

    def convert_currency(self):
        """Приводит выручку по заказам к российским рублям."""

        if self.df is None or self.rates is None:
            raise ValueError("Сначала загрузите заказы и курсы валют.")

        self.df["order_dt"] = pd.to_datetime(
            self.df["order_dt"]
        ).dt.normalize()

        if not self.df["currency_code"].isin(["rub", "kzt"]).all():
            raise ValueError("Обнаружена неизвестная валюта.")

        rate_by_date = self.rates.set_index("data")["rub_per_tenge"]

        order_rates = self.df["order_dt"].map(rate_by_date)
        is_kzt = self.df["currency_code"].eq("kzt")

        if not order_rates.loc[is_kzt].notna().all():
            raise ValueError("Для части заказов отсутствует курс валют.")

        self.df["revenue_rub"] = self.df["revenue"].astype(float)

        self.df.loc[is_kzt, "revenue_rub"] = (
            self.df.loc[is_kzt, "revenue"]
            * order_rates.loc[is_kzt]
        )

        print("\nКонвертация валют завершена.")
        print(f"Заказов в тенге: {is_kzt.sum():,}")
        print(
            "Пропусков в revenue_rub:",
            self.df["revenue_rub"].isna().sum(),
        )

        return self.df

    def preprocess_data(self):
        """Очищает данные, корректирует типы и удаляет выбросы."""

        if self.df is None or "revenue_rub" not in self.df.columns:
            raise ValueError("Сначала выполните конвертацию валют.")

        df_clean = self.df.copy()
        rows_before = len(df_clean)

        # Приведение типов данных.
        df_clean["order_dt"] = pd.to_datetime(df_clean["order_dt"])
        df_clean["order_ts"] = pd.to_datetime(df_clean["order_ts"])

        df_clean["days_since_prev"] = (
            df_clean["days_since_prev"].astype("Int16")
        )

        for column in ["order_id", "event_id", "tickets_count"]:
            df_clean[column] = pd.to_numeric(
                df_clean[column],
                downcast="integer",
            )

        # Нормализация строковых значений.
        categorical_columns = [
            "device_type_canonical",
            "currency_code",
            "service_name",
            "event_type_main",
            "region_name",
            "city_name",
        ]

        for column in categorical_columns:
            df_clean[column] = df_clean[column].str.strip()

        # Удаление неявных дубликатов.
        duplicate_key = [
            "user_id",
            "order_ts",
            "device_type_canonical",
            "service_name",
            "event_id",
            "revenue",
        ]

        sorted_orders = df_clean.sort_values("order_id")

        extra_rows = sorted_orders.duplicated(
            subset=duplicate_key,
            keep="first",
        )

        n_duplicates = int(extra_rows.sum())

        orders_dedup = sorted_orders.loc[~extra_rows].copy()

        # Расчёт порога выручки по 99-му перцентилю.
        revenue = orders_dedup["revenue_rub"]
        revenue_p99 = revenue.loc[revenue >= 0].quantile(0.99)

        negative = revenue < 0
        above_limit = revenue > revenue_p99

        # Исключение отрицательной выручки и выбросов.
        df_clean = orders_dedup.loc[
            revenue.between(0, revenue_p99)
        ].copy()

        df_clean = df_clean.sort_values(
            ["user_id", "order_ts", "order_id"]
        )

        # Пересчёт интервалов после очистки данных.
        df_clean["days_since_prev"] = (
            df_clean.groupby("user_id")["order_dt"]
            .diff()
            .dt.days
            .astype("Int16")
        )

        # Контроль корректности обработки.
        expected_rows = (
            len(orders_dedup)
            - negative.sum()
            - above_limit.sum()
        )

        if len(df_clean) != expected_rows:
            raise ValueError("Ошибка при фильтрации заказов.")

        if (
            df_clean["days_since_prev"].isna().sum()
            != df_clean["user_id"].nunique()
        ):
            raise ValueError("Ошибка расчёта интервалов между заказами.")

        self.df_clean = df_clean.reset_index(drop=True)

        removed = rows_before - len(self.df_clean)

        print("\nПредобработка данных завершена.")
        print(f"Исходное количество заказов: {rows_before:,}")
        print(f"Удалено дубликатов: {n_duplicates:,}")
        print(f"Порог P99: {revenue_p99:,.2f} руб.")
        print(f"Отрицательная выручка: {negative.sum():,}")
        print(f"Заказов выше P99: {above_limit.sum():,}")
        print(f"Всего исключено заказов: {removed:,}")
        print(f"Доля исключённых заказов: {removed / rows_before:.2%}")
        print(f"Заказов после очистки: {len(self.df_clean):,}")
        print(
            "Пользователей после очистки:",
            self.df_clean["user_id"].nunique(),
        )

        return self.df_clean

