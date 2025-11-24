import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense, Dropout

df = pd.read_csv('../dados/5/Churn_treino.csv', sep=';')
#dados com clientes que sairam ou não de uma impresa, o modelo deve prever se o cliente vai sair (1) ou não (0)

x = df.drop('Exited', axis=1)
y = df['Exited']

standard_scaler = StandardScaler()
numerical = x.select_dtypes(include=['int64', 'float64']).columns
x[numerical] = standard_scaler.fit_transform(x[numerical])  # Padronização dos dados numéricos do df 

label_encoder = LabelEncoder()
categorical = x.select_dtypes(include=['object']).columns # Identificação das colunas categóricas
for col in categorical:
    x[col] = label_encoder.fit_transform(x[col]) # Codificação das colunas categóricas

x_treinamento, x_teste, y_treinamento, y_teste = train_test_split(
        x, 
        y, 
        test_size=0.3, 
        random_state=0)


modelo = Sequential()
 # Camada oculta - x.shape[1] = número de colunas do x (atributos)

modelo.add(Dense(units=64, activation='relu', input_dim=x.shape[1])) #input_dim = número de atributos para a camada de  entrada
modelo.add(Dropout(0.4)) # Dropout para evitar overfitting
modelo.add(Dense(units=32, activation='relu'))
modelo.add(Dropout(0.4))
modelo.add(Dense(units=64, activation='relu')) # Camada de saída 
modelo.add(Dropout(0.4))
modelo.add(Dense(units=1, activation='sigmoid')) # Camada de saí da - 1 unidade de neuronio (pq a previsão é binária 0  ou 1)

modelo.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
modelo.fit(x_treinamento, y_treinamento, epochs=50, batch_size=32, verbose=1)

previsoes = modelo.predict(x_teste)

y_previsto = (previsoes > 0.5).astype('int32')
print("Acurácia:", accuracy_score(y_teste, y_previsto))
print("F1: ", f1_score(y_teste, y_previsto))
print("Recall: ", recall_score(y_teste, y_previsto))
print("Matriz de confusão:", confusion_matrix(y_teste, y_previsto))






