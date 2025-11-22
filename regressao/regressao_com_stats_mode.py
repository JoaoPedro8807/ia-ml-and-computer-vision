import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as sm
import scipy.stats as stats
import seaborn as sns


base = pd.read_csv('dados/mt_cars.csv')
base.shape
base.head()
base.drop(['Unnamed: 0'], axis=1, inplace=True)
corr = base.corr()
sns.heatmap(corr, cmap='coolwarm', annot=True, fmt='.2f')

columns_pars = [('mpg', 'cyl'), ('mpg', 'disp'), ('mpg', 'hp'), ('mpg', 'drat'), ('mpg', 'vs'), ('mpg', 'wt')]
n_plots = len(columns_pars)
fig, axes = plt.subplots(nrows=n_plots, ncols=1, figsize=(6, 4 * n_plots))
for i, pair in enumerate(columns_pars):
    x_col, y_col = pair
    sns.scatterplot(x=x_col, y=y_col, data=base, ax=axes[i])
    axes[i].set_title(f'{x_col} vs {y_col}')   
#plt.tight_layout()
#plt.show()

#aic = 156.6, bic = 162.5
modelo = sm.ols(formula='mpg ~ wt + disp +hp', data=base)
modelo = modelo.fit()
##print(modelo.summary())


residuos = modelo.resid
plt.figure()
plt.hist(residuos, bins=20)
plt.xlabel('Resíduos')
plt.ylabel('Frequência')
plt.title('Histograma dos Resíduos')
##plt.show()

plt.figure()
stats.probplot(residuos, dist='norm', plot=plt)
plt.title('Q-Q Plot dos Resíduos')
plt.show()





