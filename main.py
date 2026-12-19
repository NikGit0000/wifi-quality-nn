import math
import random
import pandas as pd

# ==========================================
# КЛАС БАГАТОШАРОВОГО ПЕРЦЕПТРОНА (MLP)
# ==========================================
class NeuralNetwork:
    def __init__(
        self,
        input_size=3,
        hidden_size=4,
        output_size=1,
        learning_rate=0.1
    ):
        random.seed(42)
        self.learning_rate = learning_rate

        self.W1 = pd.DataFrame(
            [
                [random.gauss(0, 0.1) for _ in range(hidden_size)]
                for _ in range(input_size)
            ],
            index=["Download", "Upload", "PacketLoss"],
            columns=[f"H{i + 1}" for i in range(hidden_size)]
        )

        self.b1 = pd.Series([0.0] * hidden_size, index=self.W1.columns)

        self.W2 = pd.DataFrame(
            [
                [random.gauss(0, 0.1) for _ in range(output_size)]
                for _ in range(hidden_size)
            ],
            index=[f"H{i + 1}" for i in range(hidden_size)],
            columns=[f"O{i + 1}" for i in range(output_size)]
        )

        self.b2 = pd.Series([0.0] * output_size, index=self.W2.columns)

    def sigmoid(self, z):
        return z.map(lambda value: 1 / (1 + math.exp(-value)))

    def sigmoid_derivative(self, value):
        return value * (1 - value)

    def forward(self, X):
        self.z1 = X.dot(self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)

        self.z2 = self.a1.dot(self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)

        return self.a2

    def train(self, X, y, epochs=10000):
        for epoch in range(epochs):
            output = self.forward(X)
            error = y - output

            dz2 = error * self.sigmoid_derivative(output)
            dW2 = self.a1.T.dot(dz2)
            db2 = dz2.sum(axis=0)

            dz1 = pd.DataFrame(
                dz2.to_numpy() @ self.W2.to_numpy().T,
                index=dz2.index,
                columns=self.W2.index
            ) * self.sigmoid_derivative(self.a1)

            dW1 = X.T.dot(dz1)
            db1 = dz1.sum(axis=0)

            self.W2 += self.learning_rate * dW2
            self.b2 += self.learning_rate * db2
            self.W1 += self.learning_rate * dW1
            self.b1 += self.learning_rate * db1

            if (epoch + 1) % 500 == 0:
                loss = (error ** 2).mean().mean()
                print(f"Епоха {epoch + 1:5d}: помилка = {loss:.6f}")

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X):
        probability = self.predict_proba(X)
        return probability.map(lambda value: 1 if value >= 0.5 else 0)


# ==========================================
# ДОПОМІЖНІ ФУНКЦІЇ
# ==========================================
def min_max_normalize(df, min_vals, max_vals):
    return (df - min_vals) / (max_vals - min_vals)

def calculate_expected_wifi_quality(row):
    if row["Download"] >= 50 and row["Upload"] >= 20 and row["PacketLoss"] <= 1.0:
        return 1
    return 0


# ==========================================
# ОСНОВНИЙ БЛОК ВИКОНАННЯ
# ==========================================
if __name__ == "__main__":
    # 2) Підготовка даних для тренування
    df_train = pd.read_csv("wifi_training.csv")
    X = df_train[["Download", "Upload", "PacketLoss"]]
    y = df_train[["Expected"]].rename(columns={"Expected": "O1"})

    X_min = X.min()
    X_max = X.max()
    X_norm = min_max_normalize(X, X_min, X_max)

    print("--- Перші 5 рядків нормалізованих даних (X_norm) ---")
    print(X_norm.head(), "\n")

    print("--- Початок навчання нейронної мережі ---")
    nn = NeuralNetwork(input_size=3, hidden_size=4, output_size=1, learning_rate=0.1)
    nn.train(X_norm, y, epochs=10000)
    print()


    train_proba = nn.predict_proba(X_norm)["O1"]
    train_pred = nn.predict(X_norm)["O1"]

    results_train = X.copy()
    results_train["Expected"] = df_train["Expected"]
    results_train["Probability"] = train_proba.round(4)
    results_train["Prediction"] = train_pred
    results_train["Correct"] = results_train["Expected"] == results_train["Prediction"]

    print("--- Результати на тренувальних даних (wifi_training.csv) ---")
    print(results_train.to_string(index=False), "\n")

    df_analysis = pd.read_csv("wifi_analysis.csv")
    X_new = df_analysis[["Download", "Upload", "PacketLoss"]]


    X_new_norm = min_max_normalize(X_new, X_min, X_max)

    new_proba = nn.predict_proba(X_new_norm)["O1"]
    new_pred = nn.predict(X_new_norm)["O1"]

    results_analysis = X_new.copy()
    results_analysis["Expected"] = results_analysis.apply(calculate_expected_wifi_quality, axis=1)
    results_analysis["Probability"] = new_proba.round(4)
    results_analysis["Prediction"] = new_pred
    results_analysis["Correct"] = results_analysis["Expected"] == results_analysis["Prediction"]

    print("--- Результати на нових даних (wifi_analysis.csv) ---")
    print(results_analysis.to_string(index=False))
