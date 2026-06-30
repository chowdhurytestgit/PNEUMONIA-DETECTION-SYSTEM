import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def get_class_weights(dataset):

    labels = []

    for _, y in dataset:
        labels.extend(np.argmax(y.numpy(), axis=1))

    labels = np.array(labels)

    classes = np.unique(labels)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels
    )

    class_weights = {
        int(c): float(w)
        for c, w in zip(classes, weights)
    }

    return class_weights