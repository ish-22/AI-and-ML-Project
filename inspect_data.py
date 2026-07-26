
import pandas as pd, json

df_en = pd.read_csv('EN_Card_Data.csv')
df_jp = pd.read_csv('JP_Card_Data.csv')

print("=== EN_Card_Data ===")
print("Columns:", df_en.columns.tolist())
print("Shape:", df_en.shape)
print(df_en.head(5).to_string())

print("\n=== JP_Card_Data ===")
print("Columns:", df_jp.columns.tolist())
print("Shape:", df_jp.shape)
print(df_jp.head(3).to_string())
