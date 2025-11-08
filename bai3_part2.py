import sqlite3
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# -----------------------------
# 1️⃣ Đọc dữ liệu từ SQLite
# -----------------------------
DB_NAME = "My_db.db"
TABLE_NAME = "player_stats"

conn = sqlite3.connect(DB_NAME)
df = pd.read_sql(f"SELECT * FROM {TABLE_NAME}", conn)
conn.close()

print(f"✅ Dữ liệu gốc: {df.shape[0]} cầu thủ, {df.shape[1]} cột")

# -----------------------------
# 2️⃣ Tiền xử lý dữ liệu
# -----------------------------
# Giữ lại các cột số
# --- Chuyển tất cả các cột có thể sang dạng số ---
numeric_df = df.apply(pd.to_numeric, errors='coerce')

# Bỏ các cột toàn NaN hoặc ít dữ liệu hữu ích
valid_cols = numeric_df.columns[numeric_df.notna().sum() > len(df) * 0.3]
numeric_df = numeric_df[valid_cols]

# Nếu vẫn còn ít hơn 2 cột -> PCA sẽ tự động bỏ qua
if numeric_df.shape[1] < 2:
    print("⚠️ Chỉ có", numeric_df.shape[1], "cột số hợp lệ -> bỏ qua phần PCA.")
else:
    print(f"✅ Số cột số hợp lệ: {numeric_df.shape[1]}")

# Bỏ cột toàn NaN
numeric_df = numeric_df.dropna(axis=1, how='all')

# Điền giá trị trung bình cho NaN
numeric_df = numeric_df.fillna(numeric_df.mean())

# Chuẩn hóa dữ liệu
scaler = StandardScaler()
X_scaled = scaler.fit_transform(numeric_df)

print(f"✅ Dữ liệu sau chuẩn hóa: {X_scaled.shape}")

# -----------------------------
# 3️⃣ Xác định số cụm tối ưu
# -----------------------------
inertias = []
silhouettes = []

K = range(2, 10)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    silhouettes.append(silhouette_score(X_scaled, kmeans.labels_))

# Vẽ biểu đồ Elbow
plt.figure(figsize=(7, 4))
plt.plot(K, inertias, marker='o')
plt.title("Biểu đồ Elbow - chọn số cụm K")
plt.xlabel("Số cụm (k)")
plt.ylabel("Inertia")
plt.grid(True)
plt.show()

# Vẽ biểu đồ Silhouette
plt.figure(figsize=(7, 4))
plt.plot(K, silhouettes, marker='s', color='orange')
plt.title("Chỉ số Silhouette theo số cụm")
plt.xlabel("Số cụm (k)")
plt.ylabel("Silhouette Score")
plt.grid(True)
plt.show()

best_k = K[np.argmax(silhouettes)]
print(f"✅ Số cụm tối ưu (theo Silhouette): {best_k}")

# -----------------------------
# 4️⃣ Huấn luyện KMeans với best_k
# -----------------------------
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)

df["Cluster"] = labels
print(df[["Player", "Squad", "Cluster"]].head(10))

# -----------------------------
# 5️⃣ PCA giảm chiều 2D và 3D
# -----------------------------
if X_scaled.shape[1] >= 2:
    pca2 = PCA(n_components=2)
    reduced_2d = pca2.fit_transform(X_scaled)
    # Vẽ scatter 2D
    plt.figure(figsize=(7, 6))
    plt.scatter(reduced_2d[:, 0], reduced_2d[:, 1], c=labels, cmap="tab10")
    plt.title("Phân cụm cầu thủ (PCA 2D)")
    plt.xlabel("PCA1")
    plt.ylabel("PCA2")
    plt.show()
else:
    print("⚠️ Không thể vẽ PCA 2D vì dữ liệu chỉ có 1 đặc trưng.")

if X_scaled.shape[1] >= 3:
    # PCA 3D
    pca3 = PCA(n_components=3)
    reduced_3d = pca3.fit_transform(X_scaled)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(reduced_3d[:, 0], reduced_3d[:, 1], reduced_3d[:, 2],
               c=labels, cmap='tab10', s=50)
    ax.set_title("Phân cụm cầu thủ (PCA 3D)")
    ax.set_xlabel("PCA1")
    ax.set_ylabel("PCA2")
    ax.set_zlabel("PCA3")
    plt.show()
else:
    print("⚠️ Không thể vẽ PCA 3D vì chỉ có 1 hoặc 2 đặc trưng số.")

# -----------------------------
# 6️⃣ Xuất kết quả
# -----------------------------
output_csv = "player_clusters.csv"
df.to_csv(output_csv, index=False, encoding='utf-8')
print(f"💾 Đã lưu kết quả phân cụm vào {output_csv}")