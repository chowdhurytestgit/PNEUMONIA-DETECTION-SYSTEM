import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

from config import *
from training.dataset import load_dataset

os.makedirs(REPORT_DIR, exist_ok=True)

# -----------------------------------------
# Load Model
# -----------------------------------------

model = tf.keras.models.load_model(MODEL_PATH)

# -----------------------------------------
# Load Test Dataset
# -----------------------------------------

test_ds = load_dataset(TEST_DIR, shuffle=False)

# -----------------------------------------
# Predictions
# -----------------------------------------

y_true = []
y_pred = []
y_prob = []

for images, labels in test_ds:

    predictions = model.predict(images, verbose=0)

    y_true.extend(np.argmax(labels.numpy(), axis=1))

    y_pred.extend(np.argmax(predictions, axis=1))

    y_prob.extend(predictions[:, 1])

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)

# -----------------------------------------
# Metrics
# -----------------------------------------

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(y_true, y_pred)

recall = recall_score(y_true, y_pred)

f1 = f1_score(y_true, y_pred)

print("="*50)

print(f"Accuracy : {accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall   : {recall:.4f}")

print(f"F1 Score : {f1:.4f}")

print("="*50)

# -----------------------------------------
# Classification Report
# -----------------------------------------

report = classification_report(

    y_true,

    y_pred,

    target_names=["NORMAL","PNEUMONIA"]

)

print(report)

with open(

    os.path.join(REPORT_DIR,"classification_report.txt"),

    "w"

) as f:

    f.write(report)

# -----------------------------------------
# Confusion Matrix
# -----------------------------------------

cm = confusion_matrix(y_true,y_pred)

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=["NORMAL","PNEUMONIA"]

)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.savefig(

    os.path.join(REPORT_DIR,"confusion_matrix.png"),

    dpi=300,

    bbox_inches="tight"

)

plt.close()

# -----------------------------------------
# ROC Curve
# -----------------------------------------

fpr,tpr,_ = roc_curve(

    y_true,

    y_prob

)

roc_auc = auc(

    fpr,

    tpr

)

plt.figure(figsize=(6,6))

plt.plot(

    fpr,

    tpr,

    label=f"AUC = {roc_auc:.4f}"

)

plt.plot([0,1],[0,1],"--")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.savefig(

    os.path.join(REPORT_DIR,"roc_curve.png"),

    dpi=300,

    bbox_inches="tight"

)

plt.close()

print("\nROC AUC:",roc_auc)

print("\nEvaluation Completed Successfully.")