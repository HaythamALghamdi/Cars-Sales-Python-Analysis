import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
import matplotlib.ticker as mtick

DS = pd.read_csv('Car Sales.xlsx - car_data.csv')

#First graph
plt.subplot(3,3,1)
plt.pie(DS['Gender'].value_counts(), labels=DS['Gender'].unique(), autopct='%1.1f%%', startangle=140, colors=['blue','pink'])



#Second graph
GenderSales = DS.groupby('Gender').sum().sort_values(by='Price ($)', ascending=False)
Genderss = GenderSales.index
GSales = (GenderSales['Price ($)']/1000000) 
plt.subplot(3,3,3)
bars = plt.bar(Genderss, GSales, color=['blue', 'pink'])
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2, 
        height + max(GSales)*0.01,          
        f'{height:,.0f}',                  
        ha='center', va='bottom', fontsize=8
    )
plt.xlabel("Genders")
plt.ylabel("Sales in Millions")



fav_company = DS.groupby(['Gender', 'Company']).size().reset_index(name='Count')
fav_company = fav_company.sort_values(['Gender', 'Count'], ascending=[True, False])
top_company = fav_company.groupby('Gender').first().reset_index()


fav_model = DS.groupby(['Gender', 'Model']).size().reset_index(name='Count')
fav_model = fav_model.sort_values(['Gender', 'Count'], ascending=[True, False])
top_model = fav_model.groupby('Gender').first().reset_index()


#Third graph
plt.subplot(3, 3, 7)
plt.bar(top_company['Gender'], top_company['Count'], color='skyblue')

plt.ylabel('Number of Purchases')
plt.xlabel("Favorite Company")
for i, v in enumerate(top_company['Count']):
    plt.text(i, v + 1, f"{top_company['Company'][i]}\n({v})", ha='center', fontsize=10)



#Fourth graph
plt.subplot(3, 3, 9)
plt.bar(top_model['Gender'], top_model['Count'], color='salmon')
plt.ylabel('Number of Purchases')
plt.xlabel("Favorite Model")
for i, v in enumerate(top_model['Count']):
    plt.text(i, v + 1, f"{top_model['Model'][i]}\n({v})", ha='center', fontsize=10)

plt.show()


#Page 2


#First graph
TopDealers = DS.groupby('Dealer_Region').sum().sort_values(by='Price ($)', ascending=False).head(5)
Dnames = TopDealers.index
DPrices = (TopDealers['Price ($)']/1000000)
plt.subplot(9,1,1)
bars = plt.bar(Dnames, DPrices, color='purple')
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2, 
        height + max(DPrices)*0.01,          
        f'{height:,.0f}',                  
        ha='center', va='bottom', fontsize=8
    )
plt.title('Top Dealer Regions by Sales (Price in Millions)', fontsize=8)

plt.xticks(fontsize=6)



#Second graph
TopModel = DS.groupby('Model').sum().sort_values( by ='Price ($)',ascending=False).head(3)
ModelNames = TopModel.index
ModelPrices = (TopModel['Price ($)']/1000000)


plt.subplot(9,1,3)
bars = plt.bar(ModelNames, ModelPrices, color='black')
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,  
        height + (max(ModelPrices) * 0.01),  
        f'{height:,.0f}',                   
        ha='center', va='bottom', fontsize=8
    )
plt.xticks(fontsize=6)

plt.title('Top Models by Sales (Price in Millions)', fontsize=8)


#Third graph

TopCompanines = DS.groupby('Company').sum().sort_values( by ='Price ($)',ascending=False).head(3)
CompNames = TopCompanines.index
CompPrices = (TopCompanines['Price ($)']/1000000)


plt.subplot(9,1,5)
bars = plt.bar(CompNames, CompPrices, color='green')
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,  
        height + (max(CompPrices) * 0.01),  
        f'{height:,.0f}',                  
        ha='center', va='bottom', fontsize=8
    )
plt.xticks(fontsize=6)
plt.title('Top Companies by Sales (Price in Millions)', fontsize=8)



#Fourth graph
TopTransmission = DS.groupby('Transmission').sum().sort_values( by ='Price ($)',ascending=False).head(3)
TNames = TopTransmission.index
TPrices = (TopTransmission['Price ($)']/1000000)
plt.subplot(9,1,7)
bars = plt.bar(TNames, TPrices, color='orange')
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2, 
        height + (max(TPrices) * 0.01),  
        f'{height:,.0f}',                 
        ha='center', va='bottom', fontsize=8
    )
plt.title('Top Transmissions by Sales (Price in Millions)', fontsize=8)

plt.xticks(fontsize=6)


#Fifth graph
TopBS = DS.groupby('Body Style').sum().sort_values( by ='Price ($)',ascending=False).head(3)
BSNames = TopBS.index
BSPrices = (TopBS['Price ($)']/1000000)
plt.subplot(9,1,9)
bars = plt.bar(BSNames, BSPrices,color='red')
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,  
        height + (max(BSPrices) * 0.01),  
        f'{height:,.0f}',                   
        ha='center', va='bottom', fontsize=8
    )
plt.title('Top Body Styles by Sales (Price in Millions)', fontsize=8)



plt.xticks(fontsize=6)
plt.show()




#Prediction of sales for next 5 years graph

DS['Date'] = pd.to_datetime(DS['Date'])

# Extract year
DS['Year'] = DS['Date'].dt.year

# Group by year and sum sales
sales_by_year = DS.groupby('Year')['Price ($)'].sum().reset_index()

# Train linear regression model
X = sales_by_year['Year'].values.reshape(-1, 1)
y = sales_by_year['Price ($)'].values
model = LinearRegression()
model.fit(X, y)

# Predict next 5 years
future_years = np.arange(X[-1][0] + 1, X[-1][0] + 6).reshape(-1, 1)
future_sales = model.predict(future_years)

# Combine historical + future for full display
all_years = np.concatenate([X, future_years])
all_sales = np.concatenate([y, future_sales])

# Plot
plt.figure(figsize=(12, 6))
plt.plot(X.flatten(), y, marker='o', label='Actual Sales', color='blue')
plt.plot(future_years.flatten(), future_sales, marker='o', linestyle='--', label='Predicted Sales', color='orange')

# Format y-axis to millions
plt.gca().yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'${x/1e6:.1f}M'))

plt.title('Car Sales Prediction (Next 5 Years)', fontsize=14)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Total Sales (Millions)', fontsize=12)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()