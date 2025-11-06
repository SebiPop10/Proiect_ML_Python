import numpy as np                          #importare biblioteci-manipulare date(pandas, numpy), viz grafica(matplotlib), prelucrare(scaler), modele(linear regr), metrici etc
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
from sklearn import linear_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

df=pd.read_csv("Housing.csv")

print("\nInformații despre dataset:")
print(df.info())

#transf coloane categorice in numerice
df['mainroad'] = df['mainroad'].map({'yes':1, 'no':0})
df['guestroom'] = df['guestroom'].map({'yes':1, 'no':0})
df['basement'] = df['basement'].map({'yes':1, 'no':0})
df['hotwaterheating'] = df['hotwaterheating'].map({'yes':1, 'no':0})
df['airconditioning'] = df['airconditioning'].map({'yes':1, 'no':0})
df['prefarea'] = df['prefarea'].map({'yes':1, 'no':0})
df = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True)  #drop first-elimina o col 

X=df.drop("price", axis=1)  #variabilele dependente(toate col) in afara de price
y=df["price"]   #var independenta

#scalarea carac
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

#impartirea datelor-80% train, 20%-test
X_train, X_test, y_train, y_test=train_test_split(X_scaled,y,test_size=0.2, random_state=50)

#antrenarea modelului de regresie liniara. Predictii pe setul de test
regr=linear_model.LinearRegression()
regr.fit(X_train,y_train)
predictedPrice=regr.predict(X_test)

#calc metricii R^2(cat din variatia y e explicata)
r2_lf=r2_score(y_test, predictedPrice)
#mae_lf=mean_absolute_error(y_test, predictedPrice)
#mse_lf=mean_squared_error(y_test, predictedPrice)

#grafic. Ideal punctele sunt pe linia diagonala - y=x
plt.scatter(y_test, predictedPrice)
plt.xlabel("Pret real")
plt.ylabel("Pret prezis")
plt.suptitle(f"Compararea valorilor reale vs prezise cu Linear Regression.")
plt.title(f"Acuratatea modelului: {r2_lf:3f}")
plt.show()

# factori care influenteaza cel mai mult pretul
coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coeficient": regr.coef_
}).sort_values(by="Coeficient", ascending=False)

print("\nCoeficienții modelului (importanța fiecărei variabile):")
print(coef_df)

