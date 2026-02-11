#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt

df=pd.read_csv('future_homes.csv')


# In[2]:


print("_DataSet Info_")
print(df.info())


# In[3]:


print(f"Duplicated before  removal :{df.duplicated().sum()}")
df.drop_duplicates(inplace=True)

print(f"Duplicates after removal:{df.duplicated().sum()}")


# In[4]:


print(f"Unique Locations(Messy):{df['Location'].unique()}")
df['Location']=df['Location'].str.title()

print(f"Unique Locations (clean):{df['Location'].unique()}")


# In[5]:


print("\n---Missing values Count---")
print(df.isnull().sum())



# In[2]:


from sklearn.impute import SimpleImputer,KNNImputer
median_imputer=SimpleImputer(strategy='median')
df[['Lot_Frontage']]=median_imputer.fit_transform(df[['Lot_Frontage']])


# In[3]:


median_imputer=SimpleImputer(strategy='most_frequent')
df[['Bedrooms']]=median_imputer.fit_transform(df[['Bedrooms']])
df.head()


# In[4]:


knn_imputer=KNNImputer(n_neighbors=5)
df['Area_Sqft']=knn_imputer.fit_transform(
    df[['Area_SqFt','Bedrooms','Lot_Frontage']]
)[:,0]
print("Missing values after imputations:")
print(df.isnull().sum())


# In[5]:


from scipy import stats
plt.figure(figsize=(8,4))
sns.boxplot(x=df['Area_SqFt'])
plt.title("Boxplot : Spot the outlier on the right")
plt.show()


# In[6]:


z_scores=stats.zscore(df['Area_SqFt'])
outliers_z=df[abs(z_scores)>3]
print(f"Number of outliers detected by Z-Score:{len(outliers_z)}")


# In[7]:


Q1=df['Area_SqFt'].quantile(0.25)
Q3=df['Area_Sqft'].quantile(0.75)
IQR=Q3-Q1

lower_limit=Q1-1.5*IQR
upper_limit=Q3+1.5*IQR

df_clean=df[(df['Area_SqFt']>=lower_limit)&(df['Area_SqFt']<=upper_limit)]


# In[8]:


print(f"Rows before IQR cleaning :{len(df)}")
print(f"Rows after IQR cleaning :{len(df_clean)}")


# In[9]:


df=df_clean.copy()


# In[10]:


from sklearn.preprocessing import LabelEncoder,OneHotEncoder
le=LabelEncoder()
df['Condition_Encoded']=le.fit_transform(df['Condition'])
print("Label Encoded Condition (First 5):",df['Condition_Encoded'].head().values)


# In[11]:


df['Condition'].head()


# In[12]:


df['Condition_Encoded'].head()


# In[13]:


df=pd.get_dummies(df,columns=['Location'],drop_first=True)
print("Columns after One-Hot :",df.columns)


# In[14]:


neighborhood_means=df.groupby('Neighborhood')['Price'].mean()
df['Neighborhood_Encoded']=df['Neighborhood'].map(neighborhood_means)
print(df[['Neighborhood','Neighborhood_Encoded']].head())


# In[15]:


df.head()


# In[16]:


from sklearn.preprocessing import StandardScaler,MinMaxScaler
import numpy as np
print(f"Skewness before Log:{df['Price'].skew()}")
df['Price_Log']=np.log1p(df['Price'])
print(f"Skewness after Log:{df['Price_Log'].skew()}")


# In[17]:


scaler_std = StandardScaler()
df['Area_Standardized'] = scaler_std.fit_transform(df[['Area_SqFt']])

scaler_mm = MinMaxScaler()
df['Area_Normalized'] = scaler_mm.fit_transform(df[['Area_SqFt']])


# In[18]:


print(df[['Area_SqFt','Area_Standardized','Area_Normalized']].head())


# In[19]:


prices=np.array([100_000,200_000,500_000,2_000_000])
print(np.log1p(prices))


# In[20]:


from sklearn.preprocessing import PolynomialFeatures

df['Date_Sold']=pd.to_datetime(df['Date_Sold'],format='%d-%m-%Y')
df['House_Age']=2026-df['Year_Built']
df['Age_Group']=pd.cut(df['House_Age'],bins=[0,20,50,100],
                      labels=['New','Middle_Aged','Historic'])


# In[21]:


df['House_Age'].head()
df['Age_Group'].head()


# In[22]:


poly=PolynomialFeatures(degree=2,include_bias=False)
poly_features=poly.fit_transform(df[['Area_SqFt','Lot_Frontage']])
print("Polynomial Feature Shape:",poly_features.shape)


# In[23]:


df.shape


# In[24]:


from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression

X=df.select_dtypes(include=[np.number])
X=X.drop(['Price','Price_Log'],axis=1)
y=df['Price_Log']


# In[25]:


model=LinearRegression()
rfe=RFE(model,n_features_to_select=5)
rfe=rfe.fit(X,y)


# In[26]:


selected_features=X.columns[rfe.support_]
print("Top 5 Features selected by RFE:")
print(selected_features)


# In[27]:


not_selected_features=X.columns[~rfe.support_]
print("Not selected by RFE:")
print(not_selected_features)


# In[36]:


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
df=pd.read_csv('future_homeS_v2.csv')
X=df.drop('Price',axis=1)
y=df['Price']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

X_train_scaled=pd.DataFrame(X_train_scaled,columns=X.columns)
X_test_scaled=pd.DataFrame(X_train_scaled,columns=X.columns)
print("Data Scaled Successfully")
print('Mean of Scaled Area',X_train_scaled['Area_SqFt'].mean())


# In[39]:


from sklearn.linear_model import LinearRegression

X_train_simple=X_train_scaled[['Area_SqFt']]
X_test_simple=X_test_scaled[['Area_SqFt']]

simple_model=LinearRegression()
simple_model.fit(X_train_simple,y_train)

print("Intercept(Base Price):",simple_model.intercept_)
print("Slope (Coefficient):",simple_model.coef_[0])

plt.figure(figsize=(8,5))
plt.scatter(X_train_simple,y_train,color='blue',alpha=0.5,label='Actual Data')
plt.plot(X_train_simple,simple_model.predict(X_train_simple),color='red',label='Best Fit Line')

plt.xlabel('Scaled Area')
plt.ylabel('Price')
plt.title('Simple Linear Regression')
plt.legend()
plt.show()


# In[ ]:





# In[ ]:




