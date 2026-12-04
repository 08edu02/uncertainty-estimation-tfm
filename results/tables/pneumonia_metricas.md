# Calibración, detección de errores y clasificación selectiva

Media y desviación estándar entre las cinco semillas. La temperatura, el umbral de abstención y el cuantil conforme se fijaron antes de mirar el conjunto de prueba. El error a cobertura fija se lee sobre la curva riesgo-cobertura de prueba; la tabla selectiva usa, en cambio, el umbral fijado en validación y mide la cobertura que alcanza en prueba.

| Modelo | Método | Exactitud | ECE | Brier | NLL | AUROC de errores | AURC | Error con cobertura 90 % | Error con cobertura 80 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN | Softmax | 0,8558 ± 0,0088 | 0,0903 ± 0,0080 | 0,2326 ± 0,0084 | 0,5577 ± 0,0235 | 0,7536 ± 0,0206 | 0,0663 ± 0,0052 | 0,1093 ± 0,0051 | 0,0936 ± 0,0050 |
| CNN | Temperature scaling | 0,8558 ± 0,0088 | 0,0917 ± 0,0077 | 0,2340 ± 0,0087 | 0,5789 ± 0,0264 | 0,7536 ± 0,0206 | 0,0663 ± 0,0052 | 0,1093 ± 0,0051 | 0,0936 ± 0,0050 |
| CNN | MC Dropout | 0,8571 ± 0,0077 | 0,0832 ± 0,0058 | 0,2318 ± 0,0083 | 0,5312 ± 0,0199 | 0,7447 ± 0,0171 | 0,0673 ± 0,0046 | 0,1103 ± 0,0055 | 0,0960 ± 0,0069 |
| CNN | Deep Ensemble | 0,8587 ± 0,0041 | 0,0862 ± 0,0067 | 0,2262 ± 0,0056 | 0,5749 ± 0,0133 | 0,7424 ± 0,0096 | 0,0699 ± 0,0030 | 0,1050 ± 0,0045 | 0,0928 ± 0,0011 |
