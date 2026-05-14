import numpy as np
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Load dataset
data = load_iris()
X, y = data.data, data.target

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Fit LDA
lda = LinearDiscriminantAnalysis(n_components=2)
X_train_lda = lda.fit_transform(X_train, y_train)
X_test_lda  = lda.transform(X_test)

# Evaluate
y_pred = lda.predict(X_test)
print(classification_report(y_test, y_pred, target_names=data.target_names))

# Plot confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', xticklabels=data.target_names, yticklabels=data.target_names)
plt.title("LDA Confusion Matrix")
plt.savefig("lda_confusion_matrix.png")
plt.show()

# Plot 2D projection
plt.figure()
for label, name in enumerate(data.target_names):
    plt.scatter(X_train_lda[y_train == label, 0],
                X_train_lda[y_train == label, 1], label=name)
plt.title("LDA 2D Projection")
plt.legend()
plt.savefig("lda_projection.png")
plt.show()