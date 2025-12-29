
'''
### valida si ve la gpu

import torch

print("torch version:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda version (torch):", torch.version.cuda)

if torch.cuda.is_available():
    print("gpu count:", torch.cuda.device_count())
    print("gpu name:", torch.cuda.get_device_name(0))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)
'''


import torch
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt


device = (
    "cuda" if torch.cuda.is_available()
    
            else "cpu"
    )
print(device)





data_mnist = datasets.MNIST(
    root = "datos",
    train = True,
    download = True,
    transform =ToTensor()
    )

print(data_mnist)

torch.manual_seed (123)

train, val, test = torch.utils.data.random_split(
    data_mnist, [0.8,0.1,0.1]
)

print({len(train)})
print({len(val)})
print({len(test)})  

from torch import nn

class RedNeuronal(nn.Module):
    #1. Metodo init
    def __init__(self):
        super().__init__()
        self.aplanar = nn.Flatten()#aplanar la imagen
        self.red = nn.Sequential(
        nn.Linear(28*28,15),#Capa de entrada + capa oculta
        nn.ReLU(),#funcion de activacion capa oculta
        nn.Linear(15,10),#capa de salida sin activacion
        )
     #2. Metodo forward (x= entrada de dato)
    def forward(self, x):
         #definir las operaciones a aplicar
        x = self.aplanar(x) #aplanar el dato
        logits = self.red(x) #generar prediccion
         
        return logits
         
    
modelo = RedNeuronal().to(device)
print(modelo)
     
#parametros a entrenar en el modelo
total_params = sum (p.numel()for p in modelo.parameters())
print(total_params)   


#forward propagation (propagacion hacia adelante)

img,lbl =train [200]
print(type(img))
print(type(lbl))
     
     #como la img es un tensor y la categoria un entero,
     #debemos converir esa categoria a un tensor para pasarla al modelo
  
lbl = torch.tensor(lbl).reshape(1)
print(type(lbl))     
     
    #ahora se lleva el daco con su categoria a la gpu

img,lbl = img.to(device), lbl.to(device)
     
    #ahora se propaga hacia adelante
logits = modelo(img)
print (logits)
     
     
#el arreglo de salida de logits no esta normalizado  (entre 0 y 1)
#igual el numero maximo es el predictor de las 10 salidas    
     
y_pred =logits.argmax(1)

print(f'categoria predicha: {y_pred[0]}')
print(f'categoria real: {lbl[0]}')    
     

#back propagation 
#aqui se calcula la perdida


fn_perdida = nn.CrossEntropyLoss()
optimizador = torch.optim.SGD(modelo.parameters(), lr=0.2)

loss = fn_perdida (logits,lbl) #perdida para un solo dato

print(loss)


loss.backward()#calculo de gradientes
     
#Cuando se calcula la perdida , se le pasa al optimizador


    #aqui se actualizan los parametros del gradiente
optimizador.step() #actualiza parametros del modelo
optimizador.zero_grad() #Borra gradientes calculados antes
     
     
     
     
     
#Aqui voy a entrenar el modelo y lanzarlo con todas las img

from torch.utils.data import DataLoader

#definir tamaño del lote de img ya que puede cargar la ram
TAM_LOTE = 1000

train_loader = DataLoader(
    dataset=train,
    batch_size=TAM_LOTE,
    shuffle=True # Mezclar los datos aleatoriamente al crear cada lote
)
     
val_loader = DataLoader(
    dataset=val,
    batch_size=TAM_LOTE,
    shuffle= False    
    )     
     
    #comienza a entrenar
TASA_APRENDIZAJE = 0.1 #LEARNING RATE
EPOCHS = 10 #Numero de iteraciones de entrenamiento, #cuantas veces hace forward, backward
    
#funcion de perdida y optimizador

fn_perdida = nn.CrossEntropyLoss()
optimizador = torch.optim.SGD(modelo.parameters(),lr=TASA_APRENDIZAJE)
     
# Funcion de entrenamiento
def train_loop(dataloader, model,loss_fn,optimizer):
    
    #Cantidad de datos de entrenamiento y lotes 
    
    train_size =len(dataloader.dataset)
    nlotes = len(dataloader)
    
    #indicar que se entrena el modelo
    model.train()
    
    #iniciar acumuladores de perdida y exactitud
    
    perdida_train, exactitud = 0,0
    
     #presentar los datos al modelo por lotes (de tamaño loe TAM_LOTE)
    for nlote, (X,y) in enumerate(dataloader):
        #Mover X y y a la GPU
        X,y = X.to(device), y.to(device)
        
        #forward propagation
        logits = model(X)
        
        #Backpropagation
        
        loss= loss_fn (logits, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
#Monitoreo de cada paso de entrenamiento
        perdida_train += loss.item()
        exactitud += (logits.argmax(1)==y).type(torch.float).sum().item()
        
#imprimir la evoluciond del entrenamiento ccada 10 lotes
        if nlote % 10==0:
            #obtener datos de perdida (loss) y numero de datos procesados
            ndatos = nlote*TAM_LOTE
            
            #imprimier
            print(f"\tPérdida: {loss.item():>7f}  [{ndatos:>5d}/{train_size:>5d}]")
    
   #al terminar de procesar, promediar perdiad y exactitud
   
    perdida_train /= nlotes
    exactitud /= train_size
    
    #imprimir info
    
    print (f'\tExactitud/perdida promedio: ')
    print (f'\t\tEntrenamiento: {(100*exactitud):>0.1f}% / {perdida_train:>8f}')
   
        
#Funcion para pasar datos de validacion    
    
def val_loop(dataloader, model, loss_fn):
    # Cantidad de datos de validación y cantidad de lotes
    val_size = len(dataloader.dataset)
    nlotes = len(dataloader)

    # Indicarle a Pytorch que validaremos el modelo
    model.eval()

    # Inicializar acumuladores pérdida y exactitud
    perdida_val, exactitud = 0, 0

    # Evaluar (generar predicciones) usando "no_grad"
    with torch.no_grad():
        for X, y in dataloader:
            # Mover "X" y "y" a la GPU
            X, y = X.to(device), y.to(device)

            # Propagación hacia adelante (predicciones)
            logits = model(X)

            # Acumular valores de pérdida y exactitud
            perdida_val += loss_fn(logits, y).item()
            exactitud += (logits.argmax(1) == y).type(torch.float).sum().item()

    # Tras generar las predicciones calcular promedios de pérdida y exactitud
    perdida_val /= nlotes
    exactitud /= val_size

    # E imprimir en pantalla
    print(f"\t\tValidación: {(100*exactitud):>0.1f}% / {perdida_val:>8f} \n")        
        
    
#inicia el entrenamiento con las funciones antes hechas 

    
for t in range(EPOCHS):
    print(f"Iteración {t+1}/{EPOCHS}\n-------------------------------")
    # Entrenar
    train_loop(train_loader, modelo, fn_perdida, optimizador)
    # Validar
    val_loop(val_loader, modelo, fn_perdida)
print("Listo, el modelo ha sido entrenado!")       
        
        
#Generacion de predicciones con el modelo entrenado        
        

def predecir(model, img):
    model.eval()
    with torch.no_grad():
        img_in = img.unsqueeze(0).to(device)
        logits = model(img_in)
        y_pred = logits.argmax(1).item()

    plt.imshow(img.cpu().squeeze(), cmap="gray")
    plt.title(f'Categoría predicha: {y_pred}')
        
# Tomar una imagen del set de prueba
img, lbl = test[800]

# Y generar la predicción
predecir(modelo, img)     
     
     
    
     
     