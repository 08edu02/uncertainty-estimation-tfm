# Predicción conforme: cobertura y tamaño del conjunto

Alfa = 0,1. La garantía es marginal (en promedio), no por clase; por eso se reporta también la cobertura de cada clase. La variante Mondrian calibra una puntuación por clase.

| Modelo | Variante | Cobertura | Tamaño medio | Cobertura clase 0 | Cobertura clase 1 | Conjuntos vacíos |
| --- | --- | --- | --- | --- | --- | --- |
| MLP | Conforme (marginal) | 0,8925 | 1,2020 | 0,9915 | 0,5437 | 0,0000 |
| MLP | Conforme (Mondrian) | 0,9022 | 1,5192 | 0,9045 | 0,8940 | 0,0000 |
| Regresión logística | Conforme (marginal) | 0,8860 | 1,2121 | 0,9964 | 0,4974 | 0,0000 |
| Regresión logística | Conforme (Mondrian) | 0,8945 | 1,5782 | 0,9019 | 0,8684 | 0,0000 |
