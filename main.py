
from src.processing import DataProcessor


def main():
    """Запускает полный цикл анализа данных Яндекс Афиши."""

    processor = DataProcessor()

    processor.load_data()
    processor.load_exchange_rates()
    processor.convert_currency()
    processor.preprocess_data()

    processor.create_user_profiles()
    processor.calculate_retention()
    processor.test_hypotheses()
    processor.correlation_analysis()

    processor.generate_report()


if __name__ == "__main__":
    main()
