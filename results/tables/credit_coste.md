# Precio de cada método junto a su calidad (media entre semillas)

Latencia medida en NVIDIA GeForce RTX 3090, con lotes de 256 casos y la mediana de 100 lotes, sobre modelos de la misma arquitectura sin entrenar: el tiempo de una pasada depende de las formas y del lote, no de los pesos. El ensemble guarda 5 copias del modelo. La predicción conforme no aparece porque cuesta una pasada, igual que softmax; su calidad se mide en la tabla de cobertura.

| Modelo y método | Entrenamientos | Pasadas | Latencia (µs/caso) | ECE | AUROC de errores | AURC |
| --- | --- | --- | --- | --- | --- | --- |
| MLP · Softmax | 1 | 1 | 1,6 | 0,0178 | 0,6910 | 0,1023 |
| MLP · Temperature scaling | 1 | 1 | 1,8 | 0,0182 | 0,6910 | 0,1023 |
| MLP · MC Dropout | 1 | 50 | 80,2 | 0,0175 | 0,6906 | 0,1022 |
| MLP · Deep Ensemble | 5 | 5 | 8,2 | 0,0173 | 0,6939 | 0,1000 |
| Regresión logística · Softmax | 1 | 1 | 1,0 | 0,0452 | 0,6424 | 0,1336 |
| Regresión logística · Temperature scaling | 1 | 1 | 1,0 | 0,0451 | 0,6424 | 0,1336 |
| Regresión logística · Deep Ensemble | 5 | 5 | 4,4 | 0,0448 | 0,6429 | 0,1335 |
