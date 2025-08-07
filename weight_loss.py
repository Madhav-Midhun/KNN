import pandas as pd
import matplotlib.pyplot as pt
import sklearn.neighbors as knn

mydata = pd.read_csv("gym.csv")
x = mydata[["weekly_gym_hours"]]
y=mydata[["weight_loss_kg"]]
model=knn.KNeighborsRegressor(n_neighbors=3)
model.fit(x,y)
print(model.predict([[160]]))