# Calibración, detección de errores y clasificación selectiva

Media y desviación estándar entre las cinco semillas. La temperatura, el umbral de abstención y el cuantil conforme se fijaron antes de mirar el conjunto de prueba. El error a cobertura fija se lee sobre la curva riesgo-cobertura de prueba; la tabla selectiva usa, en cambio, el umbral fijado en validación y mide la cobertura que alcanza en prueba.

| Modelo | Método | Exactitud | ECE | Brier | NLL | AUROC de errores | AURC | Error con cobertura 90 % | Error con cobertura 80 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | Softmax | 0,8220 ± 0,0013 | 0,0178 ± 0,0039 | 0,2722 ± 0,0006 | 0,4358 ± 0,0009 | 0,6910 ± 0,0041 | 0,1023 ± 0,0013 | 0,1537 ± 0,0010 | 0,1351 ± 0,0013 |
| MLP | Temperature scaling | 0,8220 ± 0,0013 | 0,0182 ± 0,0047 | 0,2722 ± 0,0007 | 0,4356 ± 0,0010 | 0,6910 ± 0,0041 | 0,1023 ± 0,0013 | 0,1537 ± 0,0010 | 0,1351 ± 0,0013 |
| MLP | MC Dropout | 0,8221 ± 0,0012 | 0,0175 ± 0,0043 | 0,2722 ± 0,0006 | 0,4357 ± 0,0008 | 0,6906 ± 0,0043 | 0,1022 ± 0,0014 | 0,1537 ± 0,0011 | 0,1348 ± 0,0011 |
| MLP | Deep Ensemble | 0,8225 ± 0,0007 | 0,0173 ± 0,0017 | 0,2710 ± 0,0004 | 0,4334 ± 0,0008 | 0,6939 ± 0,0031 | 0,1000 ± 0,0007 | 0,1526 ± 0,0004 | 0,1341 ± 0,0011 |
| Regresión logística | Softmax | 0,8139 ± 0,0005 | 0,0452 ± 0,0006 | 0,2914 ± 0,0002 | 0,4682 ± 0,0002 | 0,6424 ± 0,0016 | 0,1336 ± 0,0004 | 0,1626 ± 0,0004 | 0,1455 ± 0,0005 |
| Regresión logística | Temperature scaling | 0,8139 ± 0,0005 | 0,0451 ± 0,0006 | 0,2915 ± 0,0001 | 0,4682 ± 0,0002 | 0,6424 ± 0,0016 | 0,1336 ± 0,0004 | 0,1626 ± 0,0004 | 0,1455 ± 0,0005 |
| Regresión logística | Deep Ensemble | 0,8137 ± 0,0004 | 0,0448 ± 0,0007 | 0,2914 ± 0,0001 | 0,4681 ± 0,0002 | 0,6429 ± 0,0012 | 0,1335 ± 0,0001 | 0,1625 ± 0,0003 | 0,1456 ± 0,0002 |
