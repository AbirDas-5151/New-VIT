import pandas as pd
import matplotlib.pyplot as plt

# Load both CSVs
df1 = pd.read_csv('results/cdsp_pretrain_history_ep1-50.csv')  # epochs 1–50
df2 = pd.read_csv('results/cdsp_pretrain_history_ep51-100.csv')  # epochs 51–100

# Combine
df_combined = pd.concat([df1, df2], ignore_index=True)

# Optional: sort by epoch if needed
df_combined = df_combined.sort_values('epoch').reset_index(drop=True)


################
# Plotting
################

# Plot
plt.figure(figsize=(10, 5))
plt.plot(df_combined['epoch'], df_combined['train_loss'], label='Train Loss', color='blue', linewidth=2)

# Smooth (optional)
df_combined['smoothed_loss'] = df_combined['train_loss'].rolling(window=5, min_periods=1).mean()
plt.plot(df_combined['epoch'], df_combined['smoothed_loss'], label='Smoothed Loss', color='red', linestyle='--')

# Labels and styling
plt.xlabel('Epoch')
plt.ylabel('NT-Xent Loss')
plt.title('CDSP Pretraining Loss Curve (Epochs 1–100)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
# Save the plot
plt.savefig('results/cdsp_pretrain_loss_curve.png', dpi=300)
print("Plot saved as 'cdsp_pretrain_loss_curve.png'")