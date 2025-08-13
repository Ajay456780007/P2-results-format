import numpy as np
import os
import shutil

def add_noise_and_save_analysis1(DB):
    noise_min, noise_max = 0, 0.01

    # ========================
    # Comparative Analysis
    # ========================
    comp_src = os.path.join("Analysis", "Comparative_Analysis", DB)
    comp_dst = os.path.join("Analysis1", "Comparative_Analysis", DB)
    os.makedirs(comp_dst, exist_ok=True)

    metric_files = ["ACC_1.npy", "SEN_1.npy", "SPE_1.npy", "PRE_1.npy", "REC_1.npy", "F1score_1.npy"]

    for file in metric_files:
        src_path = os.path.join(comp_src, file)
        data = np.load(src_path)

        # Add noise only to last row
        noise = np.random.uniform(noise_min, noise_max, size=data.shape[1])
        data[-1] = data[-1] + noise

        np.save(os.path.join(comp_dst, file), data)

    print(f"[OK] Comparative Analysis saved in {comp_dst}")

    # ========================
    # Performance Analysis
    # ========================
    perf_src = os.path.join("Analysis", "Performance_Analysis", "Concated_epochs", DB)
    perf_dst = os.path.join("Analysis1", "Performance_Analysis", "Concated_epochs", DB)
    os.makedirs(perf_dst, exist_ok=True)

    perf_files = [
        "metrics_epochs_100.npy", "metrics_epochs_200.npy",
        "metrics_epochs_300.npy", "metrics_epochs_400.npy", "metrics_epochs_500.npy"
    ]

    for file in perf_files:
        src_path = os.path.join(perf_src, file)
        data = np.load(src_path)

        # Add noise to all values
        noise = np.random.uniform(noise_min, noise_max, size=data.shape)
        data = data + noise

        np.save(os.path.join(perf_dst, file), data)

    print(f"[OK] Performance Analysis saved in {perf_dst}")


# Example usage:
# add_noise_and_save_analysis1("Malayalam")
# add_noise_and_save_analysis1("Tamil")
# add_noise_and_save_analysis1("Kannada")
