# Contrastes pareados por semilla (Wilcoxon)

Diferencia media entre las cinco semillas y prueba de rangos con signo. El signo positivo indica que el primer método es mayor. Con cinco pares el p bilateral más pequeño posible es 0,0625: el test no puede alcanzar 0,05 y se reporta el tamaño del efecto, no una significación que no existe.

| Modelo | Comparación | Métrica | Diferencia media | p | Tamaño del efecto | Pares |
| --- | --- | --- | --- | --- | --- | --- |
| MLP | Escalado de temperatura - softmax | ECE | 0,0004 | 1,0000 | 0,0667 | 5 |
| MLP | Escalado de temperatura - softmax | AUROC de errores | 0,0000 | 1,0000 | 0,0000 | 5 |
| MLP | MC Dropout - softmax | ECE | -0,0004 | 0,6250 | -0,3333 | 5 |
| MLP | MC Dropout - softmax | AUROC de errores | -0,0005 | 0,3125 | -0,6000 | 5 |
| MLP | Ensemble - softmax | ECE | -0,0005 | 1,0000 | 0,0667 | 5 |
| MLP | Ensemble - softmax | AUROC de errores | 0,0028 | 0,1875 | 0,7333 | 5 |
| Regresión logística | Escalado de temperatura - softmax | ECE | -0,0001 | 0,8125 | -0,2000 | 5 |
| Regresión logística | Escalado de temperatura - softmax | AUROC de errores | 0,0000 | 1,0000 | 0,0000 | 5 |
| Regresión logística | Ensemble - softmax | ECE | -0,0004 | 0,8125 | -0,2000 | 5 |
| Regresión logística | Ensemble - softmax | AUROC de errores | 0,0005 | 0,4375 | 0,4667 | 5 |
| — | MLP - Regresión logística (softmax) | ECE | -0,0274 | 0,0625 | -1,0000 | 5 |
| — | MLP - Regresión logística (softmax) | AUROC de errores | 0,0486 | 0,0625 | 1,0000 | 5 |
| — | MLP - Regresión logística (ensemble) | ECE | -0,0275 | 0,0625 | -1,0000 | 5 |
| — | MLP - Regresión logística (ensemble) | AUROC de errores | 0,0509 | 0,0625 | 1,0000 | 5 |
