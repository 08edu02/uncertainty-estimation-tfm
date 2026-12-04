# Intervalos de confianza por bootstrap sobre el conjunto de prueba

Media entre semillas e intervalo percentil al 95 % de 1000 remuestreos del conjunto de prueba. El intervalo describe el ruido de muestreo de la prueba; la variabilidad entre semillas aparece en la tabla de métricas.

| Modelo | Método | Métrica | Media | Intervalo |
| --- | --- | --- | --- | --- |
| MLP | Softmax | Exactitud | 0,8220 | [0,8124; 0,8317] |
| MLP | Softmax | ECE | 0,0178 | [0,0148; 0,0259] |
| MLP | Softmax | Brier | 0,2722 | [0,2607; 0,2835] |
| MLP | Softmax | NLL | 0,4358 | [0,4208; 0,4509] |
| MLP | Softmax | AUROC de errores | 0,6910 | [0,6757; 0,7072] |
| MLP | Softmax | AURC | 0,1023 | [0,0934; 0,1117] |
| MLP | Temperature scaling | Exactitud | 0,8220 | [0,8124; 0,8317] |
| MLP | Temperature scaling | ECE | 0,0182 | [0,0143; 0,0269] |
| MLP | Temperature scaling | Brier | 0,2722 | [0,2609; 0,2834] |
| MLP | Temperature scaling | NLL | 0,4356 | [0,4210; 0,4503] |
| MLP | Temperature scaling | AUROC de errores | 0,6910 | [0,6757; 0,7072] |
| MLP | Temperature scaling | AURC | 0,1023 | [0,0934; 0,1117] |
| MLP | MC Dropout | Exactitud | 0,8221 | [0,8124; 0,8318] |
| MLP | MC Dropout | ECE | 0,0175 | [0,0149; 0,0258] |
| MLP | MC Dropout | Brier | 0,2722 | [0,2608; 0,2835] |
| MLP | MC Dropout | NLL | 0,4357 | [0,4209; 0,4507] |
| MLP | MC Dropout | AUROC de errores | 0,6906 | [0,6752; 0,7063] |
| MLP | MC Dropout | AURC | 0,1022 | [0,0932; 0,1115] |
| MLP | Deep Ensemble | Exactitud | 0,8225 | [0,8123; 0,8325] |
| MLP | Deep Ensemble | ECE | 0,0173 | [0,0126; 0,0262] |
| MLP | Deep Ensemble | Brier | 0,2710 | [0,2597; 0,2823] |
| MLP | Deep Ensemble | NLL | 0,4334 | [0,4187; 0,4486] |
| MLP | Deep Ensemble | AUROC de errores | 0,6939 | [0,6786; 0,7102] |
| MLP | Deep Ensemble | AURC | 0,1000 | [0,0911; 0,1093] |
| Regresión logística | Softmax | Exactitud | 0,8139 | [0,8036; 0,8231] |
| Regresión logística | Softmax | ECE | 0,0452 | [0,0367; 0,0545] |
| Regresión logística | Softmax | Brier | 0,2914 | [0,2804; 0,3034] |
| Regresión logística | Softmax | NLL | 0,4682 | [0,4534; 0,4836] |
| Regresión logística | Softmax | AUROC de errores | 0,6424 | [0,6245; 0,6610] |
| Regresión logística | Softmax | AURC | 0,1336 | [0,1223; 0,1453] |
| Regresión logística | Temperature scaling | Exactitud | 0,8139 | [0,8036; 0,8231] |
| Regresión logística | Temperature scaling | ECE | 0,0451 | [0,0367; 0,0546] |
| Regresión logística | Temperature scaling | Brier | 0,2915 | [0,2805; 0,3034] |
| Regresión logística | Temperature scaling | NLL | 0,4682 | [0,4535; 0,4835] |
| Regresión logística | Temperature scaling | AUROC de errores | 0,6424 | [0,6245; 0,6610] |
| Regresión logística | Temperature scaling | AURC | 0,1336 | [0,1223; 0,1453] |
| Regresión logística | Deep Ensemble | Exactitud | 0,8137 | [0,8034; 0,8228] |
| Regresión logística | Deep Ensemble | ECE | 0,0448 | [0,0364; 0,0545] |
| Regresión logística | Deep Ensemble | Brier | 0,2914 | [0,2804; 0,3033] |
| Regresión logística | Deep Ensemble | NLL | 0,4681 | [0,4533; 0,4834] |
| Regresión logística | Deep Ensemble | AUROC de errores | 0,6429 | [0,6252; 0,6617] |
| Regresión logística | Deep Ensemble | AURC | 0,1335 | [0,1223; 0,1452] |
