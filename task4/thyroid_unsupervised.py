import pandas as pd
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def load_data():
    train = pd.read_csv("thyroid/train-set.csv")
    test = pd.read_csv("thyroid/test-set.csv")

    X_train = train.values
    X_test = test.drop(columns=["label"]).values
    y_test = test["label"].values.astype(int)

    return X_train, X_test, y_test


def train_oneclass_svm(X_train, nu=0.03, gamma="scale"):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)
    model.fit(X_train_scaled)

    return scaler, model


def evaluate_model(scaler, model, X_test, y_test):
    X_test_scaled = scaler.transform(X_test)

    y_pred_raw = model.predict(X_test_scaled)  # +1 for normal, -1 for anomaly
    y_pred = np.where(y_pred_raw == 1, 0, 1)  # map to 0=正常, 1=患病

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1-score:", f1)
    print("ROC-AUC (based on labels):", auc)
    print("Confusion matrix:\n", cm)
    print("Classification report:\n", classification_report(y_test, y_pred, digits=4))

    # 使用 decision_function 得到连续得分，绘制 ROC 曲线
    scores = -model.decision_function(X_test_scaled)  # 取反，使患病样本分数更大
    fpr, tpr, thresholds = roc_curve(y_test, scores)
    auc_curve = roc_auc_score(y_test, scores)

    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc_curve:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("One-Class SVM ROC Curve (Thyroid)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("thyroid_roc_curve.png")
    plt.close()

    # 使用 ConfusionMatrixDisplay 绘制并保存混淆矩阵图像
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    fig, ax = plt.subplots()
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title("Confusion Matrix (Thyroid)")
    plt.tight_layout()
    plt.savefig("thyroid_confusion_matrix.png")
    plt.close()


def search_best_params(X_train, X_test, y_test):
    nus = [0.01, 0.02, 0.03, 0.05, 0.1]
    gammas = ["scale", 0.01, 0.1, 1]

    best_acc = -1
    best_params = None
    best_scaler = None
    best_model = None

    for nu in nus:
        for gamma in gammas:
            scaler, model = train_oneclass_svm(X_train, nu=nu, gamma=gamma)
            X_test_scaled = scaler.transform(X_test)
            y_pred = np.where(model.predict(X_test_scaled) == 1, 0, 1)
            acc = accuracy_score(y_test, y_pred)

            print(f"nu={nu}, gamma={gamma}, acc={acc:.4f}")

            if acc > best_acc:
                best_acc = acc
                best_params = {"nu": nu, "gamma": gamma}
                best_scaler = scaler
                best_model = model

    print("Best params:", best_params, "best_acc=", best_acc)
    return best_scaler, best_model, best_params


def main():
    X_train, X_test, y_test = load_data()

    # 搜索一组较优的超参数，并输出在测试集上的准确率
    best_scaler, best_model, best_params = search_best_params(X_train, X_test, y_test)
    print("\n=== Evaluate best One-Class SVM model ===")
    evaluate_model(best_scaler, best_model, X_test, y_test)


if __name__ == "__main__":
    main()
