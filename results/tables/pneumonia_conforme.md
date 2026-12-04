# Predicción conforme: cobertura y tamaño del conjunto

Alfa = 0,1. La garantía es marginal (en promedio), no por clase; por eso se reporta también la cobertura de cada clase. La variante Mondrian calibra una puntuación por clase.

| Modelo | Variante | Cobertura | Tamaño medio | Cobertura clase 0 | Cobertura clase 1 | Conjuntos vacíos |
| --- | --- | --- | --- | --- | --- | --- |
| CNN | Conforme (marginal) | 0,7583 | 0,8417 | 0,4214 | 0,9605 | 0,1583 |
| CNN | Conforme (Mondrian) | 0,8064 | 0,8670 | 0,6103 | 0,9241 | 0,1330 |
