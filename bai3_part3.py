import sqlite3
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# ====================================
# 1️⃣ Đọc dữ liệu
# ====================================
DB_NAME = "My_db.db"
conn = sqlite3.connect(DB_NAME)
df_stats = pd.read_sql("SELECT * FROM player_stats", conn)
df_transfers = pd.read_sql("SELECT * FROM player_transfer", conn)
conn.close()

print(f"✅ player_stats: {df_stats.shape}, player_transfer: {df_transfers.shape}")

# ====================================
# 2️⃣ Chuẩn hóa tên cầu thủ và merge
# ====================================
def normalize_name(name):
    return str(name).strip().lower().replace('.', '').replace('-', ' ')

df_stats["Player_clean"] = df_stats["Player"].apply(normalize_name)
df_transfers["Player_clean"] = df_transfers["Player"].apply(normalize_name)

merged = pd.merge(df_stats, df_transfers, on="Player_clean", how="inner")
print(f"✅ Sau merge: {merged.shape[0]} cầu thủ có dữ liệu giá chuyển nhượng.")

# ====================================
# 3️⃣ Xử lý cột giá
# ====================================
def parse_price(value):
    if pd.isna(value) or value in ["N/A", "Free", "None", "nan"]:
        return np.nan
    v = str(value).replace("€", "").replace(",", "").strip().lower()
    try:
        if "m" in v:
            return float(v.replace("m", "")) * 1_000_000
        elif "k" in v:
            return float(v.replace("k", "")) * 1_000
        else:
            return float(v)
    except:
        return np.nan

merged["PriceValue"] = merged["Price"].apply(parse_price)
merged = merged.dropna(subset=["PriceValue"])
print(f"✅ Còn lại {len(merged)} cầu thủ có giá hợp lệ.")

# ====================================
# 4️⃣ Chọn đặc trưng đầu vào
# ====================================
# Chỉ lấy các cột số, loại bỏ những cột không cần
X = merged.select_dtypes(include=[np.number]).copy()
X = X.drop(columns=["PriceValue"], errors="ignore")
X = X.fillna(X.mean())

# Loại bỏ các cột hằng (không có biến thiên)
X = X.loc[:, X.std() > 0]

y = merged["PriceValue"]

# ====================================
# 5️⃣ Tách dữ liệu và huấn luyện
# ====================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"📈 Hiệu suất mô hình:")
print(f" - R² = {r2:.3f}")
print(f" - RMSE = {rmse:,.0f} €")

# ====================================
# 6️⃣ Xuất kết quả định giá
# ====================================
# Tìm cột tên cầu thủ thực tế (có thể là Player_x hoặc Player_y)
player_col = next((c for c in merged.columns if c.startswith("Player")), None)
squad_col = next((c for c in merged.columns if c.startswith("Squad")), None)

result = pd.DataFrame({
    "Player": merged.loc[y_test.index, player_col] if player_col else y_test.index,
    "Club": merged.loc[y_test.index, squad_col] if squad_col else "Unknown",
    "ActualPrice": y_test.values,
    "PredictedPrice": y_pred,
    "Error (€)": y_test.values - y_pred
})

result.to_csv("player_valuation_result.csv", index=False, encoding="utf-8")
print("💾 Đã lưu kết quả định giá vào player_valuation_result.csv")