# Cobertura conforme frente al tamaño del conjunto de calibración

Alfa = 0,1. Cada celda promedia 50 submuestreos por semilla y las cinco semillas; la desviación del CSV combina las dos fuentes. La última columna usa el conjunto de calibración completo: si la cobertura sigue por debajo del nivel nominal con todos los casos, el motivo no es el tamaño.

| Modelo | Variante | n = 100 | n = 250 | n = 500 | n = 524 (todo) |
| --- | --- | --- | --- | --- | --- |
| CNN | Conforme (marginal) | 0,7681 | 0,7603 | 0,7567 | 0,7583 |
| CNN | Conforme (Mondrian) | 0,8157 | 0,8073 | 0,8055 | 0,8064 |
