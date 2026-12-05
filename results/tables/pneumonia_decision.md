# Beneficio neto de derivar según el riesgo de error

El evento es que el modelo base se equivoque y la acción es derivar el caso. El riesgo es 1 - max(p), la incertidumbre del método. Beneficio neto = errores derivados por caso menos derivaciones innecesarias ponderadas por pt / (1 - pt), donde pt es el riesgo de error a partir del cual se deriva. Media entre semillas, calculada semilla a semilla. «Derivar a todos» y «derivar a nadie» son las dos referencias: en un umbral dado, un método solo aporta si supera a las dos.

| Modelo | Método | 0,05 | 0,10 | 0,15 | 0,20 | 0,25 | 0,30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN | Softmax | 0,0711 | 0,0547 | 0,0430 | 0,0365 | 0,0261 | 0,0199 |
| CNN | Temperature scaling | 0,0699 | 0,0524 | 0,0421 | 0,0344 | 0,0244 | 0,0191 |
| CNN | MC Dropout | 0,0731 | 0,0545 | 0,0425 | 0,0355 | 0,0255 | 0,0204 |
| CNN | Deep Ensemble | 0,0702 | 0,0548 | 0,0469 | 0,0401 | 0,0318 | 0,0245 |
| CNN | Derivar a todos | 0,0992 | 0,0491 | -0,0068 | -0,0697 | -0,1410 | -0,2225 |
| CNN | Derivar a nadie | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
