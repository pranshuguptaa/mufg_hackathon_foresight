import argparse
import os
from src.primary_model.model import PrimaryModel


def main():
    parser = argparse.ArgumentParser(description="Train Primary Model and generate 2-hour forecast")
    parser.add_argument('--data', required=True, help='Path to yearly_synthetic_dataset_with_scaling.csv')
    parser.add_argument('--out', default='models', help='Directory to save models and forecast CSV')
    args = parser.parse_args()

    model = PrimaryModel()
    forecast = model.run(args.data, args.out)
    print("\n📊 Final 2-hour forecast:")
    print(forecast)


if __name__ == "__main__":
    main()
