import os
from collections import Counter
import matplotlib.pyplot as plt

def audit_dataset(root="q2/data"):
    speakers = os.listdir(root)

    genders = []
    for spk in speakers:
        name = spk.lower()
        if "female" in name:
            genders.append("female")
        elif "male" in name:
            genders.append("male")
        else:
            genders.append("unknown")

    count = Counter(genders)

    print("\nDataset Bias Audit")
    print("------------------")
    print("Male:", count["male"])
    print("Female:", count["female"])
    print("Unknown:", count["unknown"])

    # Plot
    labels = count.keys()
    values = count.values()

    plt.figure()
    plt.bar(labels, values)
    plt.title("Gender Distribution")
    plt.xlabel("Gender")
    plt.ylabel("Count")
    plt.savefig("q3/audit_plots.pdf")
    plt.close()

    print("\nPlot saved to q3/audit_plots.pdf")

if __name__ == "__main__":
    audit_dataset()