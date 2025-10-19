from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
 
# Datos simulados: [pasajeros diarios, distancia recorrida (km)]
X = np.array([
    [120, 5],
    [150, 6],
    [200, 8],
    [300, 12],
    [320, 15],
    [400, 18],
    [420, 20],
    [500, 25],
    [600, 30],
    [620, 35],
    [700, 40],
    [800, 45],
])
 
# Aplicar K-Means con 3 grupos
kmeans = KMeans(n_clusters=3, random_state=0)
kmeans.fit(X)
 
labels = kmeans.labels_
centers = kmeans.cluster_centers_
 
# Nombres de los grupos
nombres_grupos = ["Rutas cortas urbanas", "Rutas intermedias", "Rutas largas interprovinciales"]
 
print(" Centros de los grupos (Pasajeros, Distancia):")
for i, c in enumerate(centers):
    print(f"{nombres_grupos[i]} -> Centro: {c}")
 
print("\n Distribución de rutas por grupo:")
for i in range(3):
    grupo = X[labels == i]
    print(f"\n{nombres_grupos[i]}:")
    print(grupo)
    print(f"Total de rutas en este grupo: {len(grupo)}")
 
# Grafico de los grupos
 
plt.figure(figsize=(8,5))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='plasma', s=100)
plt.scatter(centers[:, 0], centers[:, 1], c='black', marker='X', s=200, label='Centros')
plt.xlabel("Número de pasajeros diarios")
plt.ylabel("Distancia recorrida (km)")
plt.title("Agrupamiento de rutas de transporte")
plt.legend()
plt.show()