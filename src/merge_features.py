import os
import pandas as pd

# 1. Set the folder where your CSV files are stored
folder_path = r"C:\Users\shahx\OneDrive\Documents\ML PROJECT\ML\mergeftrext"  # 🔁 Update this path

# 2. List all CSV files in that folder
csv_files = [file for file in os.listdir(folder_path) if file.endswith('.csv')]

# 3. Read and concatenate all CSV files
merged_df = pd.concat([pd.read_csv(os.path.join(folder_path, file)) for file in csv_files], ignore_index=True)

# 4. (Optional) Save the merged DataFrame to a new CSV (won't affect originals)
merged_df.to_csv("merged_output.csv", index=False)

print(f"✅ Merged {len(csv_files)} CSV files into 'merged_output.csv'")