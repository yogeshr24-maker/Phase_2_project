"""run_example.py

Tiny runner to exercise radar_dataset.generate_dataset_csv for smoke testing.
"""
from radar_dataset import generate_dataset_csv


def main():
    print("Generating tiny test dataset (n_per_class=2)...")
    df = generate_dataset_csv("radar_dataset_test.csv", n_per_class=2, fs=1e5, pulse_duration=1e-3)
    print("Generated:", df.shape)


if __name__ == "__main__":
    main()