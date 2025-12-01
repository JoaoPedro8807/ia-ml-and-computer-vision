from keras.datasets import cifar10
from keras.utils import to_categorical
from keras.models import Sequential 
from keras.layers import Dense, Dropout, Flatten,Conv2D, MaxPooling2D
from matplotlib import pyplot as plt
import numpy as np  
from sklearn.metrics import confusion_matrix, accuracy_score
import tensorflow as tf

(x_treinamento, y_treinamento), (x_teste, y_teste) = cifar10.load_data()

image = x_treinamento[1]
plt.imshow(image, interpolation="bicubic")
#plt.show()
#print(x_treinamento.shape)

x_treinamento = x_treinamento.astype('float32') / 255.0 # Normalização dos dados de imagem para o range de 0 a 1
x_teste = x_teste.astype('float32') / 255.0
#print(x_treinamento)

y_treinamento = to_categorical(y_treinamento, num_classes=10) # One-hot encoding das labels
y_teste = to_categorical(y_teste, num_classes=10) # faz com que os rótulos fiquem no formato adequado para classificação com múltiplas classes
print(y_treinamento)
print("GPUs disponíveis:", tf.config.list_physical_devices('GPU'))

modelo = Sequential()

modelo.add(Conv2D(32, (3,3), padding='same', activation='relu'))
modelo.add(Conv2D(32, (3,3), activation='relu'))
modelo.add(MaxPooling2D(pool_size=(2,2)))
modelo.add(Dropout(0.25))

modelo.add(Conv2D(64, (3,3), padding='same', activation='relu'))
modelo.add(Conv2D(64, (3,3), activation='relu'))
modelo.add(MaxPooling2D(pool_size=(2,2)))
modelo.add(Dropout(0.25))

modelo.add(Flatten())
modelo.add(Dense(512, activation='relu'))
modelo.add(Dropout(0.25))


modelo.add(Dense(10, activation='softmax')) # 10 classes de saída (0 a 9)
modelo.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
modelo.fit(x_treinamento, y_treinamento, batch_size=32, epochs=10, verbose=1)





