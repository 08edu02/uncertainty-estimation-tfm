# Clasificación selectiva: umbral fijado en validación y medido en prueba

El umbral se elige en validación para responder a la cobertura nominal; la cobertura alcanzada y el error se miden en prueba. Si la cobertura alcanzada no coincide con la nominal, manda la alcanzada.

| Modelo | Método | Umbral 90 % | Cobertura 90 % | Error 90 % | Umbral 80 % | Cobertura 80 % | Error 80 % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN | Softmax | 0,9023 | 0,8218 | 0,0963 | 0,9665 | 0,7016 | 0,0794 |
| CNN | Temperature scaling | 0,9114 | 0,8218 | 0,0963 | 0,9713 | 0,7016 | 0,0794 |
| CNN | MC Dropout | 0,8837 | 0,8224 | 0,0965 | 0,9499 | 0,7045 | 0,0859 |
| CNN | Deep Ensemble | 0,8995 | 0,8096 | 0,0938 | 0,9525 | 0,7183 | 0,0866 |
