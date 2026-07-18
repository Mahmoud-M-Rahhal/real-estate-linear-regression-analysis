import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import numpy as np

# Load dataset
lin_reg_df = pd.read_csv('realestate.csv')

lin_reg_df.head()

lin_reg_df.isnull().sum()

# Rename columns
lin_reg_df = lin_reg_df.rename(columns = {
    'No': 'SL No',
    'X1 transaction date': 'Txn_Dt',
    'X2 house age': 'H_Age',
    'X3 distance to the nearest MRT station': 'Distance',
    'X4 number of convenience stores': 'Conv_stores',
    'X5 latitude': 'Lat',
    'X6 longitude': 'Long',
    'Y house price of unit area': 'Price_Area'
    })

# Split features and target
y = lin_reg_df[['Price_Area']]

X = lin_reg_df[['H_Age', 'Distance', 'Conv_stores']]

# Train and evaluate across random states
random_state_list = [0, 50, 101]

min_MAE, min_MSE, min_RMSE, best_rdm_st = float('inf'), float('inf'), float('inf'), 0

for rdm_st in random_state_list:

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25, random_state = rdm_st)

    model_LR = LinearRegression()

    model_fit = model_LR.fit(X_train, y_train)

    model_predict = model_LR.predict(X_test)

    MAE = metrics.mean_absolute_error(y_test, model_predict)
    MSE = metrics.mean_squared_error(y_test, model_predict)
    RMSE = metrics.mean_squared_error(y_test, model_predict, squared = False)
    
    if MAE < min_MAE:
        
        min_MAE = MAE
        min_MSE = MSE
        min_RMSE = RMSE
        best_rdm_st = rdm_st
        

    print("For random state = {}, the values are: ".format(rdm_st))
    print("Mean Absolute Error: ", MAE)
    print("Mean Squared Error: ", MSE)
    print("Root Mean Squared Error: ", RMSE)
    print("========================================================")
    print("\n")

# Save best random state and metrics

best_st = best_rdm_st
print(best_st)

best_MAE = min_MAE
print(best_MAE)

best_MSE = min_MSE
print(best_MSE)

best_RMSE = min_RMSE
print(best_RMSE)

# Identify most significant feature by coefficient magnitude

most_sig_wt, idx = 0, 0

for index, wt in enumerate(model_LR.coef_.flatten()):
    
    if most_sig_wt < abs(wt):
        
        most_sig_wt = wt
        idx = index

    most_sig_col = ['H_Age', 'Distance', 'Conv_stores'][idx]

    print(most_sig_col)

    # Extract intercept value
    intercept_val = round(model_LR.intercept_[0], 2)

    print(intercept_val)