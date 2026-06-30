import os
import pandas as pd
import matplotlib.pyplot as plt
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *

history = pd.read_csv(

    os.path.join(REPORT_DIR,"training_log.csv")

)

plt.figure(figsize=(10,5))

plt.plot(history["accuracy"],label="Train")

plt.plot(history["val_accuracy"],label="Validation")

plt.title("Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.savefig(

    os.path.join(REPORT_DIR,"accuracy_curve.png"),

    dpi=300

)

plt.close()

plt.figure(figsize=(10,5))

plt.plot(history["loss"],label="Train")

plt.plot(history["val_loss"],label="Validation")

plt.title("Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.savefig(

    os.path.join(REPORT_DIR,"loss_curve.png"),

    dpi=300

)

plt.close()

print("Graphs Saved Successfully.")