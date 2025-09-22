import pandas as pd 
import numpy as np  
from numpy import random  
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression   
    
tamanho_imovel = np.random.randint(50,300, size= 200)

precos_imoveis = (tamanho_imovel * np.random.uniform(1500, 2500, size= 200)) +(np.random.normal(0, 100000, size=200))

plt.figure(figsize=(10, 6))
plt.scatter(tamanho_imovel,precos_imoveis, label= 'relação de tamanhos e preços',alpha=0.6,
    color='blue'
)

tamanho_imovelnew = tamanho_imovel.reshape(-1, 1)
modelo = LinearRegression()
modelo.fit(tamanho_imovelnew,precos_imoveis)



novo_tamanho = np.array([[220]])
previsao = modelo.predict(novo_tamanho)

print(f'previsao para um imovel de 220 m² R$ {previsao[0]:.2f}')
print(f"Coeficiente (inclinação):R$ {modelo.coef_[0]:.2f}")
print(f"Intercepto (preço base):R$ {modelo.intercept_:.2f}")
plt.plot(tamanho_imovelnew, modelo.predict(tamanho_imovelnew), color='red', linewidth=3, label='Linha de Regressão')
plt.title('Dados de Imóveis: Tamanho vs. Preço')
plt.xlabel('Tamanho do Imóvel (m²)')
plt.ylabel('Preço do Imóvel (R$)')
plt.grid(True)
plt.legend()
plt.show()
