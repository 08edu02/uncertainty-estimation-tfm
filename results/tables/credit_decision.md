# Beneficio neto de derivar según el riesgo de error

El evento es que el modelo base se equivoque y la acción es derivar el caso. El riesgo es 1 - max(p), la incertidumbre del método. Beneficio neto = errores derivados por caso menos derivaciones innecesarias ponderadas por pt / (1 - pt), donde pt es el riesgo de error a partir del cual se deriva. Media entre semillas, calculada semilla a semilla. «Derivar a todos» y «derivar a nadie» son las dos referencias: en un umbral dado, un método solo aporta si supera a las dos.

| Modelo | Método | 0,05 | 0,10 | 0,15 | 0,20 | 0,25 | 0,30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | Softmax | 0,1340 | 0,0936 | 0,0617 | 0,0422 | 0,0270 | 0,0155 |
| MLP | Temperature scaling | 0,1344 | 0,0941 | 0,0617 | 0,0417 | 0,0270 | 0,0154 |
| MLP | MC Dropout | 0,1343 | 0,0939 | 0,0613 | 0,0423 | 0,0267 | 0,0156 |
| MLP | Deep Ensemble | 0,1347 | 0,0946 | 0,0629 | 0,0426 | 0,0287 | 0,0163 |
| MLP | Derivar a todos | 0,1347 | 0,0867 | 0,0329 | -0,0275 | -0,0960 | -0,1743 |
| MLP | Derivar a nadie | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| Regresión logística | Softmax | 0,1402 | 0,0922 | 0,0497 | 0,0292 | 0,0248 | 0,0150 |
| Regresión logística | Temperature scaling | 0,1404 | 0,0926 | 0,0496 | 0,0288 | 0,0245 | 0,0150 |
| Regresión logística | Deep Ensemble | 0,1403 | 0,0924 | 0,0495 | 0,0289 | 0,0246 | 0,0151 |
| Regresión logística | Derivar a todos | 0,1433 | 0,0957 | 0,0425 | -0,0173 | -0,0851 | -0,1627 |
| Regresión logística | Derivar a nadie | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
