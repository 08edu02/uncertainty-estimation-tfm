# Sensibilidad del ECE al número de bins

El ECE se recalcula con 10, 15, 20 y 30 bins sobre las mismas predicciones de prueba; cada celda es la media de las cinco semillas. «Rango» es la diferencia entre el mayor y el menor de los cuatro valores: mide cuánto depende la cifra del número de bins.

| Modelo | Método | ECE, 10 bins | ECE, 15 bins | ECE, 20 bins | ECE, 30 bins | Rango |
| --- | --- | --- | --- | --- | --- | --- |
| CNN | Softmax | 0,0871 | 0,0903 | 0,0905 | 0,0930 | 0,0058 |
| CNN | Temperature scaling | 0,0902 | 0,0917 | 0,0937 | 0,0950 | 0,0048 |
| CNN | MC Dropout | 0,0809 | 0,0832 | 0,0837 | 0,0902 | 0,0093 |
| CNN | Deep Ensemble | 0,0828 | 0,0862 | 0,0876 | 0,0880 | 0,0052 |
