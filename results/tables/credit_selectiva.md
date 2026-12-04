# Clasificación selectiva: umbral fijado en validación y medido en prueba

El umbral se elige en validación para responder a la cobertura nominal; la cobertura alcanzada y el error se miden en prueba. Si la cobertura alcanzada no coincide con la nominal, manda la alcanzada.

| Modelo | Método | Umbral 90 % | Cobertura 90 % | Error 90 % | Umbral 80 % | Cobertura 80 % | Error 80 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | Softmax | 0,6251 | 0,8987 | 0,1533 | 0,7164 | 0,8006 | 0,1351 |
| MLP | Temperature scaling | 0,6217 | 0,8987 | 0,1533 | 0,7110 | 0,8006 | 0,1351 |
| MLP | MC Dropout | 0,6246 | 0,8984 | 0,1532 | 0,7157 | 0,8009 | 0,1349 |
| MLP | Deep Ensemble | 0,6256 | 0,8991 | 0,1525 | 0,7134 | 0,8030 | 0,1348 |
| Regresión logística | Softmax | 0,6031 | 0,8976 | 0,1624 | 0,7215 | 0,8007 | 0,1455 |
| Regresión logística | Temperature scaling | 0,6026 | 0,8976 | 0,1624 | 0,7206 | 0,8007 | 0,1455 |
| Regresión logística | Deep Ensemble | 0,6028 | 0,8975 | 0,1621 | 0,7212 | 0,8015 | 0,1459 |
