
import matplotlib.pyplot as plt
import seaborn as sns
from phik.phik import phik_matrix
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

import numpy as np
from scipy.stats import chi2_contingency
from statsmodels.stats.proportion import proportions_ztest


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

    
    def correlation_analysis(self):
        """Анализирует связь признаков с количеством заказов."""

        if self.user_profiles is None:
            raise ValueError("Сначала создайте профили пользователей.")

        profile = self.user_profiles.copy()

        profile["order_segment"] = pd.cut(
            profile["total_orders"],
            bins=[0, 1, 2, 4, float("inf")],
            labels=[
                "1 заказ",
                "2 заказа",
                "3–4 заказа",
                "5+ заказов",
            ],
        )

        segment_stats = (
            profile["order_segment"]
            .value_counts(sort=False)
            .rename("users")
            .to_frame()
        )

        segment_stats["share_pct"] = (
            100 * segment_stats["users"] / len(profile)
        )

        self.order_segments = segment_stats

        print("\nСегментация по количеству заказов:")
        print(segment_stats.round(2).to_string())

        feature_names = {
            "first_device": "Устройство первой покупки",
            "first_region": "Регион первого мероприятия",
            "first_event_type": "Тип первого мероприятия",
            "first_weekday": "День недели первой покупки",
            "avg_revenue_rub": "Средняя выручка с заказа",
            "avg_days_between_orders": (
                "Средний интервал между заказами"
            ),
        }

        numeric_features = {
            "total_orders",
            "avg_revenue_rub",
            "avg_days_between_orders",
        }

        results = []

        for feature, label in feature_names.items():

            # Одинаковая выборка для обоих расчётов.
            data = profile[
                [feature, "total_orders", "order_segment"]
            ].dropna()

            row = {
                "Признак": label,
                "Пользователей": len(data),
            }

            for target in ["total_orders", "order_segment"]:

                columns = [feature, target]

                matrix = phik_matrix(
                    data[columns],
                    interval_cols=[
                        col for col in columns
                        if col in numeric_features
                    ],
                    bins=10,
                    quantile=True,
                    verbose=False,
                    njobs=1,
                )

                row[target] = matrix.loc[feature, target]

            results.append(row)

        self.phik_results = (
            pd.DataFrame(results)
            .set_index("Признак")
            .sort_values("total_orders", ascending=False)
        )

        print("\nКорреляционный анализ PhiK:")
        print(self.phik_results.round(3).to_string())

        # Формирование тепловой карты.
        heatmap_data = self.phik_results[
            ["total_orders", "order_segment"]
        ].rename(columns={
            "total_orders": "Число заказов",
            "order_segment": "Сегмент по числу заказов",
        })

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.heatmap(
            heatmap_data,
            annot=True,
            fmt=".3f",
            cmap="Blues",
            vmin=0,
            vmax=1,
            linewidths=0.5,
            cbar_kws={"label": "Коэффициент PhiK"},
            ax=ax,
        )

        ax.set_title(
            "Связь признаков пользователя с количеством заказов"
        )

        ax.set(xlabel="", ylabel="")
        ax.tick_params(axis="y", labelrotation=0)

        fig.tight_layout()

        chart_path = self.data_dir / "phik_heatmap.png"

        fig.savefig(
            chart_path,
            dpi=150,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"\nТепловая карта сохранена: {chart_path}")

        return self.phik_results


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
    
    def create_user_profiles(self):
        """Создаёт профиль каждого пользователя."""

        if self.df_clean is None:
            raise ValueError("Сначала выполните предобработку.")

        orders = self.df_clean.sort_values(
            ["user_id", "order_ts", "order_id"]
        )

        self.user_profiles = (
            orders.groupby("user_id", as_index=False)
            .agg(
                first_order_dt=("order_dt", "first"),
                last_order_dt=("order_dt", "last"),
                first_device=("device_type_canonical", "first"),
                first_region=("region_name", "first"),
                first_event_type=("event_type_main", "first"),
                total_orders=("order_id", "nunique"),
                avg_revenue_rub=("revenue_rub", "mean"),
                avg_days_between_orders=("days_since_prev", "mean"),
            )
        )

        profile = self.user_profiles

        profile["is_two"] = (
            profile["total_orders"] >= 2
        ).astype("int8")

        profile["first_weekday"] = (
            pd.to_datetime(profile["first_order_dt"])
            .dt.dayofweek
        )

        # Контроль корректности профилей.
        if not profile["user_id"].is_unique:
            raise ValueError("Обнаружены повторные профили.")

        if len(profile) != self.df_clean["user_id"].nunique():
            raise ValueError("Количество пользователей не совпадает.")

        if profile["total_orders"].sum() != len(self.df_clean):
            raise ValueError("Количество заказов не совпадает.")

        users = len(profile)
        total_orders = profile["total_orders"].sum()
        repeat_users = profile["is_two"].sum()

        total_revenue = (
            profile["avg_revenue_rub"] * profile["total_orders"]
        ).sum()

        avg_revenue = total_revenue / total_orders

        print("\nПрофили пользователей успешно созданы.")
        print(f"Количество пользователей: {users:,}")
        print(f"Количество заказов: {total_orders:,}")
        print(f"Средняя выручка с заказа: {avg_revenue:.2f} руб.")
        print(f"Вернувшихся пользователей: {repeat_users:,}")
        print(f"Доля вернувшихся: {repeat_users / users:.2%}")

        return self.user_profiles
    
    def calculate_retention(self):
        """Рассчитывает долю вернувшихся по сегментам."""

        if self.user_profiles is None:
            raise ValueError("Сначала создайте профили пользователей.")

        profile = self.user_profiles

        overall_pct = profile["is_two"].mean() * 100

        segments = {
            "first_event_type": "Тип первого мероприятия",
            "first_device": "Устройство первой покупки",
            "first_region": "Регион первого мероприятия",
            "first_weekday": "День недели первой покупки",
        }

        self.retention_results = {}

        day_names = [
            "Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"
        ]

        print("\nАнализ Retention.")
        print(f"Общая доля вернувшихся: {overall_pct:.2f}%")

        for column, title in segments.items():

            result = profile.groupby(column)["is_two"].agg(
                users="size",
                repeat_users="sum",
                return_pct="mean",
            )

            result["return_pct"] *= 100

            result["diff_pp"] = (
                result["return_pct"] - overall_pct
            )

            if column == "first_weekday":
                result = result.reindex(range(7))
                result.index = pd.Index(
                    day_names,
                    name="День недели",
                )
            else:
                result = result.sort_values(
                    "users",
                    ascending=False,
                )

            self.retention_results[column] = result

            print(f"\n{title}:")

            if column == "first_region":
                print(result.head(10).round(2).to_string())
            else:
                print(result.round(2).to_string())

        return self.retention_results
    
    
    def test_hypotheses(self, alpha=0.05):
        """Проверяет гипотезы оригинального исследования."""

        if self.user_profiles is None:
            raise ValueError("Сначала создайте профили пользователей.")

        profile = self.user_profiles
        self.hypothesis_results = {}

        def compare_returns(data, column, groups, key):
            """Сравнивает доли односторонним Z-тестом."""

            result = (
                data.groupby(column)["is_two"]
                .agg(users="size", repeat_users="sum")
                .loc[groups]
            )

            result["repeat_users"] = (
                result["repeat_users"].astype(int)
            )

            result["return_pct"] = (
                100 * result["repeat_users"] / result["users"]
            )

            z_stat, p_value = proportions_ztest(
                count=result["repeat_users"].to_numpy(),
                nobs=result["users"].to_numpy(),
                alternative="larger",
            )

            difference = (
                result["return_pct"].iloc[0]
                - result["return_pct"].iloc[1]
            )

            self.hypothesis_results[key] = {
                "statistic": z_stat,
                "p_value": p_value,
                "difference_pp": difference,
                "reject_h0": bool(p_value < alpha),
                "table": result,
            }

            print(result.round(2).to_string())
            print(f"Разница: {difference:+.2f} п. п.")
            print(f"Z-статистика: {z_stat:.4f}")
            print(f"Одностороннее p-value: {p_value:.6g}")

            if p_value < alpha:
                print("Нулевая гипотеза отвергается.")
            else:
                print(
                    "Нет оснований отвергнуть нулевую гипотезу."
                )

        print("\nПроверка статистических гипотез.")
        print(f"Уровень значимости: {alpha}")

        # Гипотеза 1: спорт против концертов.
        print("\nГипотеза 1. Спорт и концерты.")

        compare_returns(
            profile,
            "first_event_type",
            ["спорт", "концерты"],
            "sport_vs_concerts",
        )

        # Гипотеза 2: крупнейшие регионы.
        print("\nГипотеза 2. Топ-10 регионов и остальные.")

        largest_regions = (
            profile["first_region"]
            .value_counts()
            .head(10)
            .index
        )

        region_profile = profile.assign(
            region_group=profile["first_region"]
            .isin(largest_regions)
            .map({
                True: "Топ-10 регионов",
                False: "Остальные регионы",
            })
        )

        compare_returns(
            region_profile,
            "region_group",
            ["Топ-10 регионов", "Остальные регионы"],
            "top_regions_vs_others",
        )

        # Дополнительный анализ дня недели.
        print("\nХи-квадрат: день недели первой покупки.")

        counts = pd.crosstab(
            profile["first_weekday"],
            profile["is_two"],
        )

        chi2, p_value, dof, expected = chi2_contingency(
            counts
        )

        self.hypothesis_results["weekday"] = {
            "statistic": chi2,
            "p_value": p_value,
            "degrees_of_freedom": dof,
            "reject_h0": bool(p_value < alpha),
            "min_expected": expected.min(),
        }

        print(f"Статистика: {chi2:.4f}")
        print(f"p-value: {p_value:.6g}")
        print(f"Степени свободы: {dof}")

        if p_value < alpha:
            print("Обнаружена статистическая связь.")
        else:
            print("Статистическая связь не подтверждена.")

        return self.hypothesis_results
    
    def generate_report(self):
        """Формирует итоговый отчёт и бизнес-рекомендации."""

        profile = self.user_profiles

        if profile is None:
            raise ValueError("Сначала создайте профили пользователей.")

        users = len(profile)
        repeat_users = int(profile["is_two"].sum())
        single_users = users - repeat_users
        total_orders = len(self.df_clean)
        retention = profile["is_two"].mean() * 100
        avg_revenue = self.df_clean["revenue_rub"].mean()

        sport = self.hypothesis_results["sport_vs_concerts"]
        regions = self.hypothesis_results["top_regions_vs_others"]
        weekday = self.hypothesis_results["weekday"]

        devices = self.retention_results["first_device"]
        events = self.retention_results["first_event_type"]
        weekdays = self.retention_results["first_weekday"]

        desktop = devices.loc["desktop", "return_pct"]
        mobile = devices.loc["mobile", "return_pct"]

        best_day = weekdays["return_pct"].idxmax()
        worst_day = weekdays["return_pct"].idxmin()

        best_day_pct = weekdays.loc[best_day, "return_pct"]
        worst_day_pct = weekdays.loc[worst_day, "return_pct"]

        sport_pct = events.loc["спорт", "return_pct"]
        concert_pct = events.loc["концерты", "return_pct"]

        print("\n" + "=" * 65)
        print("ИТОГОВЫЙ ОТЧЁТ: ЛОЯЛЬНОСТЬ ПОЛЬЗОВАТЕЛЕЙ")
        print("ЯНДЕКС АФИША")
        print("=" * 65)

        print("\n1. Общие показатели")
        print(f"Количество пользователей: {users:,}")
        print(f"Количество заказов: {total_orders:,}")
        print(f"Повторные покупатели: {repeat_users:,}")
        print(f"Разовые покупатели: {single_users:,}")
        print(f"Retention: {retention:.2f}%")
        print(f"Средняя выручка с заказа: {avg_revenue:.2f} руб.")

        print("\n2. Особенности повторных покупок")
        print(f"Retention desktop: {desktop:.2f}%")
        print(f"Retention mobile: {mobile:.2f}%")
        print(f"Разница: {desktop - mobile:+.2f} п. п.")
        print(f"Лучший день первой покупки: {best_day}")
        print(f"Доля возврата: {best_day_pct:.2f}%")
        print(f"Худший день первой покупки: {worst_day}")
        print(f"Доля возврата: {worst_day_pct:.2f}%")

        print("\n3. Результаты проверки гипотез")

        print("\nГипотеза 1: спорт против концертов.")
        print(f"Retention спорта: {sport_pct:.2f}%")
        print(f"Retention концертов: {concert_pct:.2f}%")
        print(f"p-value: {sport['p_value']:.6g}")

        if sport["reject_h0"]:
            print("Гипотеза получила статистическую поддержку.")
        else:
            print("Гипотеза не получила статистической поддержки.")

        print("\nГипотеза 2: топ-10 регионов против остальных.")
        print(f"Разница: {regions['difference_pp']:+.2f} п. п.")
        print(f"p-value: {regions['p_value']:.6g}")

        if regions["reject_h0"]:
            print("Гипотеза получила статистическую поддержку.")
        else:
            print("Гипотеза не получила статистической поддержки.")

        print("\nДень недели первой покупки.")
        print(f"p-value: {weekday['p_value']:.6g}")

        if weekday["reject_h0"]:
            print("Обнаружена статистическая связь.")
        else:
            print("Статистическая связь не подтверждена.")

        print("\n4. Корреляционный анализ")

        print(
            self.phik_results.round(3).to_string()
        )

        print(
            "\nСредний интервал между заказами анализируется "
            "только среди повторных покупателей."
        )

        print(
            "Средняя выручка и интервалы характеризуют "
            "историю покупок, а не только первый заказ."
        )

        print("\n5. Бизнес-рекомендации")

        print(
            "1. Развивать персонализированные предложения "
            "для пользователей после первой покупки."
        )

        print(
            "2. Исследовать причины различий в возврате "
            "пользователей мобильных и настольных устройств."
        )

        print(
            "3. Тестировать дополнительные предложения "
            "для покупателей спортивных мероприятий."
        )

        print(
            "4. Адаптировать маркетинговые кампании "
            "к особенностям отдельных регионов."
        )

        print(
            "5. Проверять эффективность рассылок "
            "и предложений в разные дни недели."
        )

        print(
            "6. Использовать A/B-тесты для проверки "
            "эффективности предложенных мероприятий."
        )

        print("\n6. Ограничения исследования")

        print(
            "Retention отражает долю пользователей "
            "с двумя и более заказами за период наблюдения."
        )

        print(
            "Статистические связи не доказывают "
            "причинно-следственные зависимости."
        )

        print(
            "При прогнозировании повторной покупки "
            "необходимо исключить утечку целевого признака."
        )

        print("\n" + "=" * 65)
        print("АНАЛИЗ УСПЕШНО ЗАВЕРШЁН")
        print("=" * 65)



