# Intervalos de confianza por bootstrap sobre el conjunto de prueba

Media entre semillas e intervalo percentil al 95 % de 1000 remuestreos del conjunto de prueba. El intervalo describe el ruido de muestreo de la prueba; la variabilidad entre semillas aparece en la tabla de métricas.

| Modelo | Método | Métrica | Media | Intervalo |
| --- | --- | --- | --- | --- |
| CNN | Softmax | Exactitud | 0,8558 | [0,8301; 0,8801] |
| CNN | Softmax | ECE | 0,0903 | [0,0740; 0,1185] |
| CNN | Softmax | Brier | 0,2326 | [0,1928; 0,2758] |
| CNN | Softmax | NLL | 0,5577 | [0,4375; 0,6899] |
| CNN | Softmax | AUROC de errores | 0,7536 | [0,7029; 0,8000] |
| CNN | Softmax | AURC | 0,0663 | [0,0444; 0,0919] |
| CNN | Temperature scaling | Exactitud | 0,8558 | [0,8301; 0,8801] |
| CNN | Temperature scaling | ECE | 0,0917 | [0,0752; 0,1196] |
| CNN | Temperature scaling | Brier | 0,2340 | [0,1938; 0,2775] |
| CNN | Temperature scaling | NLL | 0,5789 | [0,4537; 0,7180] |
| CNN | Temperature scaling | AUROC de errores | 0,7536 | [0,7030; 0,8000] |
| CNN | Temperature scaling | AURC | 0,0663 | [0,0443; 0,0915] |
| CNN | MC Dropout | Exactitud | 0,8571 | [0,8314; 0,8811] |
| CNN | MC Dropout | ECE | 0,0832 | [0,0686; 0,1120] |
| CNN | MC Dropout | Brier | 0,2318 | [0,1925; 0,2745] |
| CNN | MC Dropout | NLL | 0,5312 | [0,4202; 0,6552] |
| CNN | MC Dropout | AUROC de errores | 0,7447 | [0,6949; 0,7921] |
| CNN | MC Dropout | AURC | 0,0673 | [0,0454; 0,0929] |
| CNN | Deep Ensemble | Exactitud | 0,8587 | [0,8321; 0,8833] |
| CNN | Deep Ensemble | ECE | 0,0862 | [0,0700; 0,1129] |
| CNN | Deep Ensemble | Brier | 0,2262 | [0,1859; 0,2696] |
| CNN | Deep Ensemble | NLL | 0,5749 | [0,4458; 0,7194] |
| CNN | Deep Ensemble | AUROC de errores | 0,7424 | [0,6869; 0,7951] |
| CNN | Deep Ensemble | AURC | 0,0699 | [0,0469; 0,0964] |
