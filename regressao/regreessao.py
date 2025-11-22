from numpy import *

class Regressao:
    def __init__(self, eixo_x, eixo_y):
        self.eixo_x = eixo_x
        self.eixo_y = eixo_y


    def __correlacao(self):
        covariacao = cov(self.eixo_x, self.eixo_y, bias=True)[0][1]
        variancia_x = var(self.eixo_x)
        variancia_y = var(self.eixo_y)
        return covariacao / sqrt(variancia_x * variancia_y)
    
    def __coeficiente_angular(self):
        std_x = std(self.eixo_x)
        std_y = std(self.eixo_y)
        return self.__correlacao() * (std_y / std_x)
    
    def __interceptacao(self):
        media_x = mean(self.eixo_x)
        media_y = mean(self.eixo_y)
        return media_y - media_x * self.__coeficiente_angular()  
    
    def prever(self, valor_x):
        return self.__interceptacao() + self.__coeficiente_angular() * valor_x


if __name__ == "__main__":
    eixo_x = array([1, 2, 3, 4,  5])
    eixo_y = array([2, 4, 6, 8, 10])

    modelo = Regressao(eixo_x, eixo_y)
    valor_a_prever = 6
    previsao = modelo.prever(valor_a_prever)
    print(f"Previsão para x={valor_a_prever}: y={previsao}")

    

