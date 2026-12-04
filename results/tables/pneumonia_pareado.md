# Contrastes pareados por semilla (Wilcoxon)

Diferencia media entre las cinco semillas y prueba de rangos con signo. El signo positivo indica que el primer método es mayor. Con cinco pares el p bilateral más pequeño posible es 0,0625: el test no puede alcanzar 0,05 y se reporta el tamaño del efecto, no una significación que no existe.

| Modelo | Comparación | Métrica | Diferencia media | p | Tamaño del efecto | Pares |
| --- | --- | --- | --- | --- | --- | --- |
| CNN | Escalado de temperatura - softmax | ECE | 0,0014 | 0,8125 | 0,2000 | 5 |
| CNN | Escalado de temperatura - softmax | AUROC de errores | 0,0000 | 1,0000 | 0,0000 | 5 |
| CNN | MC Dropout - softmax | ECE | -0,0072 | 0,0625 | -1,0000 | 5 |
| CNN | MC Dropout - softmax | AUROC de errores | -0,0089 | 0,0625 | -1,0000 | 5 |
| CNN | Ensemble - softmax | ECE | -0,0041 | 0,4375 | -0,4667 | 5 |
| CNN | Ensemble - softmax | AUROC de errores | -0,0113 | 0,3125 | -0,6000 | 5 |
