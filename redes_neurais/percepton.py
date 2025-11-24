from sklearn import datasets
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt


iris = datasets.load_iris()
x_treinamento, x_teste, y_treinamento, y_teste = train_test_split(
    iris.data, 
    iris.target, 
    test_size=0.3, 
    random_state=0)

modelo = MLPClassifier(
    verbose=True,
    hidden_layer_sizes=(5,5),
    activation='relu',
    batch_size=20,
    learning_rate='adaptive',
    momentum=0.9,
    early_stopping=False, # o modelo já para apos 10 epochs sem melhora, para evitar overfitting
    max_iter=1000,
    random_state=10
                    )

modelo.fit(x_treinamento, y_treinamento)

plt.plot(modelo.loss_curve_)
plt.title('Curva de Aprendizado')
plt.xlabel('Epochs')
plt.ylabel('Loss')
#plt.show()

previsoes = modelo.predict(x_teste)
print(accuracy_score(y_teste, previsoes))
      
