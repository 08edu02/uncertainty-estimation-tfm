# Cobertura conforme frente al tamaño del conjunto de calibración

Alfa = 0,1. Cada celda promedia 50 submuestreos por semilla y las cinco semillas; la desviación del CSV combina las dos fuentes. La última columna usa el conjunto de calibración completo: si la cobertura sigue por debajo del nivel nominal con todos los casos, el motivo no es el tamaño.

| Modelo | Variante | n = 100 | n = 250 | n = 500 | n = 1000 | n = 2000 | n = 2994 (todo) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | Conforme (marginal) | 0,8906 | 0,8956 | 0,8931 | 0,8915 | 0,8929 | 0,8925 |
| MLP | Conforme (Mondrian) | 0,9064 | 0,9030 | 0,9048 | 0,9025 | 0,9018 | 0,9022 |
| Regresión logística | Conforme (marginal) | 0,8863 | 0,8923 | 0,8876 | 0,8857 | 0,8867 | 0,8860 |
| Regresión logística | Conforme (Mondrian) | 0,9005 | 0,8956 | 0,8963 | 0,8956 | 0,8945 | 0,8945 |
