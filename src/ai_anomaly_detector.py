# Прототип компонента ШІ: виявлення аномальної поведінки облікових записів
# Встановлення: pip install numpy pandas scikit-learn
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

rng = np.random.default_rng(42)
n = 400
train = pd.DataFrame({
    "failed_logins_5m": rng.poisson(0.35, n),
    "logins_hour": np.clip(rng.poisson(2.2, n), 0, 8),
    "new_ip": rng.binomial(1, 0.08, n),
    "off_hours": rng.binomial(1, 0.12, n),
    "countries_24h": np.ones(n, dtype=int),
    "bytes_sent_mb": np.clip(rng.lognormal(1.5, 0.55, n), 0, 40)
})
FEATURES = ["failed_logins_5m", "logins_hour", "new_ip", "off_hours",
            "countries_24h", "bytes_sent_mb"]

model = IsolationForest(n_estimators=200, contamination=0.08, random_state=42)
model.fit(train[FEATURES])

test = pd.DataFrame([
    ["Звичайний вхід", 0, 2, 0, 0, 1, 5.2, 0],
    ["Кілька невдалих спроб", 3, 3, 0, 0, 1, 7.0, 0],
    ["Багато невдалих входів", 9, 2, 1, 1, 1, 4.0, 1],
    ["Новий IP уночі", 1, 2, 1, 1, 1, 6.5, 1],
    ["Незвичний обсяг передавання", 0, 3, 0, 0, 1, 220.0, 1],
    ["Звичайна активність вдень", 0, 4, 0, 0, 1, 9.0, 0],
], columns=["case", "failed_logins_5m", "logins_hour", "new_ip", "off_hours",
            "countries_24h", "bytes_sent_mb", "expected_anomaly"])

test["model_flag"] = (model.predict(test[FEATURES]) == -1).astype(int)
test["rule_flag"] = (test["failed_logins_5m"] >= 8).astype(int)
test["predicted_anomaly"] = ((test["model_flag"] == 1) | (test["rule_flag"] == 1)).astype(int)
test["correct"] = test["predicted_anomaly"] == test["expected_anomaly"]

y_true, y_pred = test["expected_anomaly"], test["predicted_anomaly"]
print(test[["case", "expected_anomaly", "predicted_anomaly", "correct"]].to_string(index=False))
print("Accuracy:", round(accuracy_score(y_true, y_pred), 3))
print("Precision:", round(precision_score(y_true, y_pred, zero_division=0), 3))
print("Recall:", round(recall_score(y_true, y_pred, zero_division=0), 3))
print("F1-score:", round(f1_score(y_true, y_pred, zero_division=0), 3))
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

# Інтеграційний формат для оркестрації (приклад демонстраційного результату)
example_output = {
    "user_id": "user_demo_03",
    "anomaly": True,
    "risk_level": "високий",
    "reason": "8 або більше невдалих входів за 5 хвилин",
    "decision_point": "DP-03 / DP-04",
    "human_review_required": True
}
print("Output for orchestration:", example_output)
