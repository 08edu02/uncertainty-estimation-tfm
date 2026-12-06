# Sensibilidad del ECE al número de bins

El ECE se recalcula con 10, 15, 20 y 30 bins sobre las mismas predicciones de prueba; cada celda es la media de las cinco semillas. «Rango» es la diferencia entre el mayor y el menor de los cuatro valores: mide cuánto depende la cifra del número de bins.

| Modelo | Método | ECE, 10 bins | ECE, 15 bins | ECE, 20 bins | ECE, 30 bins | Rango |
| --- | --- | --- | --- | --- | --- | --- |
| MLP | Softmax | 0,0156 | 0,0178 | 0,0169 | 0,0198 | 0,0043 |
| MLP | Temperature scaling | 0,0149 | 0,0182 | 0,0169 | 0,0205 | 0,0055 |
| MLP | MC Dropout | 0,0148 | 0,0175 | 0,0168 | 0,0193 | 0,0044 |
| MLP | Deep Ensemble | 0,0125 | 0,0173 | 0,0156 | 0,0195 | 0,0070 |
| Regresión logística | Softmax | 0,0380 | 0,0452 | 0,0473 | 0,0452 | 0,0093 |
| Regresión logística | Temperature scaling | 0,0379 | 0,0451 | 0,0478 | 0,0451 | 0,0099 |
| Regresión logística | Deep Ensemble | 0,0379 | 0,0448 | 0,0476 | 0,0448 | 0,0098 |
