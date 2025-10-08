# 📊 AI Sales Forecasting with Prophet
# 👩‍💻 Created by Mythri R

import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

df = pd.read_csv('mock_kaggle.csv')
print(df.head())
print(df.columns)


df = df.rename(columns={'data': 'ds', 'venda': 'y'})
df = df[['ds', 'y']]  

# 3️⃣ Plot real sales (past data)
plt.figure(figsize=(10,5))
plt.plot(df['ds'], df['y'], color='blue', label='Real Sales')
plt.title('Real Sales Over Time', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

model = Prophet()
model.fit(df)

future = model.make_future_dataframe(periods=90)
forecast = model.predict(future)

# 6️⃣ Plot the forecast (future prediction)
fig1 = model.plot(forecast)
plt.title('Forecasted Sales', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.tight_layout()
plt.show()


