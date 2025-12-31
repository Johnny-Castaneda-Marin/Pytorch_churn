import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split,TensorDataset
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

datos = pd.read_csv("Churn_Modelling.csv")
datos.head()

#extrae la variable objetivo
datos_y = datos[datos.columns [-1]]
datos_y.head()


#Elimina las columnas innecesarias
datos_x = datos.drop (columns=["RowNumber","CustomerId","Surname","Exited"])
datos_x.head()

#onehot variables categoricas

datos_x = pd.get_dummies(datos_x)
datos_x.columns

#escalar variables

escalador = StandardScaler()
datos_x = escalador.fit_transform(datos_x)
print(datos_x)

#entrenamiento y test 

datos_x.shape[0]

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(datos_x,datos_y,test_size=0.2,random_state=2)

n_entradas =X_train.shape[1]

#Traer el metodo CPU/GPU
device = (
    "cuda" if torch.cuda.is_available()
    
            else "cpu"
    )
print(device)

#Convertir a tensores
t_X_train = torch.from_numpy(X_train).float().to(device)
t_X_test = torch.from_numpy(X_test).float().to(device)
t_y_train = torch.from_numpy(y_train.values).float().to(device)
t_y_test = torch.from_numpy(y_test.values).float().to(device)
t_y_train = t_y_train[:,None]
t_y_test = t_y_test[:,None]


#Red neuronal

class RedNeuronal(nn.Module):
    def __init__(self,n_entradas):
        super(RedNeuronal, self).__init__()
        self.linear1 = nn.Linear(n_entradas,15)
        self.linear2 = nn.Linear(15,8)
        self.linear3 = nn.Linear(8,1)
        
    def forward(self, inputs):
        pred_1 = torch.sigmoid(input=self.linear1(inputs))
        pred_2 = torch.sigmoid(input=self.linear2(pred_1))
        pred_f = torch.sigmoid(input=self.linear3(pred_2))
        return pred_f


lr = 0.001 #tasa de aprendizaje
epoch = 2000
estatus_print = 100

model = RedNeuronal(n_entradas = n_entradas).to(device)
print(model.parameters())
loss_fn = nn.BCELoss() #BinaryCrossEntropy
optimizer = torch.optim.Adam(params=model.parameters(),lr = lr)
print ("arquitectura del modelo: {}".format(model))
historico = pd.DataFrame()

print("Entrenando el modelo")
for epoch in range(1,epoch+1):
    y_pred = model(t_X_train)
    
    loss = loss_fn(input = y_pred, target = t_y_train)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    if epoch % estatus_print == 0:
        print(f"\nEpoch {epoch}\t Loss: {round(loss.item(),4)}")
        
    with torch.no_grad():
        y_pred = model(t_X_test)
        y_pred_class = y_pred.round()
        correct = (y_pred_class == t_y_test).sum()
        accuracy = 100*correct / float(len(t_y_test))
        if epoch % estatus_print == 0:
            print("Acuracy: {}".format(accuracy.item()))
    
    df_tmp = pd.DataFrame(data = {
        'Epoch' : epoch,
        'Loss' : round(loss.item(),4),
        'Accuracy' : round(accuracy.item(),4)
        },index=[0])
    historico = pd.concat(objs=[historico, df_tmp],ignore_index=True, sort= False)         
        
print("Accuracy final: {}".format(round(accuracy.item(),4)))
    



#Graficas de aprendizaje

#Perdida

plt.figure(figsize=(10, 10))
plt.plot(historico['Epoch'], historico['Loss'], label='Loss')
plt.title("Loss", fontsize=25)
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Loss", fontsize=12)
plt.grid()
plt.show()   

#Accuracy
plt.figure(figsize=(10, 10))
plt.plot(historico['Epoch'], historico['Accuracy'], label='Accuracy')
plt.title("Accuracy", fontsize=25)
plt.xlabel("Epoch", fontsize=12)
plt.ylabel("Accuracy", fontsize=12)
plt.grid()
plt.show()

#Validacion


t_X_test[5]


prediccion = model(t_X_test[5])
print(prediccion)



t_y_test[5]









