import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score,mean_squared_error

data = {
    "size": [100,200,300,400,500,600,700,800,900,100],
    "bedrooms": [2,3,4,5,6,7,8,9,10,11],
    "bathrooms": [1,2,3,4,5,6,7,8,9,10],
    "age": [2,2,2,2,2,2,2,2,2,2],
    "price": [500,550,600,650,700,750,800,850,900,950]
}
df=pd.DataFrame(data)

X=df[["size","bedrooms","bathrooms","age"]]
y=df["price"]

x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

scaler=StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
x_test_scaled=scaler.transform(x_test)

training=LinearRegression()
training.fit(x_train_scaled,y_train)

pre=training.predict(x_test_scaled)

print(pre)

print(r2_score(y_test,pre))

print(mean_squared_error(y_test,pre))

new_data=pd.DataFrame({
     "size":[1100],
     "bedrooms":[12],
     "bathrooms":[11],
     "age":[2],
})

new_data_scaler=scaler.transform(new_data)
s=training.predict(new_data_scaler)
print("the price of the new house",s)


print("r^2",r2_score(y_test,pre))
print("MSC",mean_squared_error(y_test,pre))