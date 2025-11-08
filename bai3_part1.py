import sqlite3
import pandas as pd
import numpy as np

# ================================
# 1️⃣ Đọc dữ liệu từ SQLite
# ================================
DB_NAME = "My_db.db"
TABLE_NAME = "player_stats"

conn = sqlite3.connect(DB_NAME)
df = pd.read_sql(f"SELECT * FROM {TABLE_NAME}", conn)
conn.close()

print(f"✅ Dữ liệu gốc: {df.shape[0]} cầu thủ, {df.shape[1]} cột")

# ================================
# 2️⃣ Tiền xử lý dữ liệu
# ================================
if "Squad" not in df.columns:
    raise ValueError("⚠️ Thiếu cột 'Squad' trong dữ liệu!")

# Ép kiểu dữ liệu số
numeric_df = df.copy()
for col in numeric_df.columns:
    if col not in ["Player", "Squad"]:
        numeric_df[col] = pd.to_numeric(numeric_df[col], errors="coerce")

# ================================
# 3️⃣ Tính Mean / Median / Std theo đội
# ================================
stats_mean = numeric_df.groupby("Squad").mean(numeric_only=True)
stats_median = numeric_df.groupby("Squad").median(numeric_only=True)
stats_std = numeric_df.groupby("Squad").std(numeric_only=True)

# ================================
# 4️⃣ Gộp tất cả vào một DataFrame phẳng
# ================================
combined_flat = pd.concat(
    [stats_mean.add_suffix("_Mean"),
     stats_median.add_suffix("_Median"),
     stats_std.add_suffix("_Std")],
    axis=1
)

# Xuất ra file CSV duy nhất
output_csv = "team_stats_full.csv"
combined_flat.to_csv(output_csv, encoding="utf-8")
print(f"💾 Đã lưu toàn bộ thống kê (Mean, Median, Std) vào {output_csv}")

# ================================
# 5️⃣ Tìm đội có chỉ số trung bình cao nhất
# ================================
team_best = {}
for col in stats_mean.columns:
    if stats_mean[col].notna().any():
        best_team = stats_mean[col].idxmax()
        best_value = stats_mean[col].max()
        team_best[col] = {"BestTeam": best_team, "Value": best_value}

best_df = pd.DataFrame(team_best).T.sort_index()
best_df.to_csv("team_best_per_metric.csv", encoding="utf-8")
print(f"🏆 Đã lưu đội có chỉ số trung bình cao nhất vào team_best_per_metric.csv")

# ================================
# 6️⃣ Hiển thị ví dụ
# ================================
print("\n📊 Mẫu dữ liệu gộp Mean/Median/Std (3 đội đầu):")
print(combined_flat.head(3))
