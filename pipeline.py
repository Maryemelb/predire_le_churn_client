#before correlation I need to normalize data
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
def prepare_data(data):
   data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
   data['TotalCharges']=data['TotalCharges'].fillna(data['TotalCharges'].mean())
   new_data = data.drop(columns=['gender','customerID','Partner'])
   return new_data

def encode_data(data):
   prepared_data= prepare_data(data)
   Le = LabelEncoder()
   columns_list= ['Dependents', 'PhoneService', 'MultipleLines','Churn',
       'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
       'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
       'PaperlessBilling', 'PaymentMethod']
   for i in columns_list:
       prepared_data[i] = Le.fit_transform(data[i])
   return prepared_data       
# Normalize
def normalize_data(data):
    new_data= pd.concat(data['TotalCharges', 'SeniorCitizen', 'tenure', 'MonthlyCharges'], encode_data(data))
    scaler= StandardScaler()
    normalized_data= scaler.fit_transform(new_data)
    return normalized_data

# def split_data(data):
#     X= data.
