
import pickle
import pandas as pd

# Load model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

print("Model type:", type(model))
print("Model attributes:", [a for a in dir(model) if not a.startswith('__')])

# Check if it's a pipeline
try:
    print("Feature names:", model.feature_names_in_)
except:
    pass

try:
    print("Named steps:", model.named_steps)
except:
    pass

# Check CSV columns
df = pd.read_csv('EN_Card_Data.csv')
print("\nEN_Card_Data columns:", df.columns.tolist())
print(df.head(3))
