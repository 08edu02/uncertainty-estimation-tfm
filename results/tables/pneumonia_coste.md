# Precio de cada método junto a su calidad (media entre semillas)

Latencia medida en NVIDIA GeForce RTX 3090, con lotes de 256 casos y la mediana de 100 lotes, sobre modelos de la misma arquitectura sin entrenar: el tiempo de una pasada depende de las formas y del lote, no de los pesos. El ensemble guarda 5 copias del modelo. La predicción conforme no aparece porque cuesta una pasada, igual que softmax; su calidad se mide en la tabla de cobertura.

| Modelo y método | Entrenamientos | Pasadas | Latencia (µs/caso) | ECE | AUROC de errores | AURC |
| --- | --- | --- | --- | --- | --- | --- |
| CNN · Softmax | 1 | 1 | 2,5 | 0,0903 | 0,7536 | 0,0663 |
| CNN · Temperature scaling | 1 | 1 | 2,6 | 0,0917 | 0,7536 | 0,0663 |
| CNN · MC Dropout | 1 | 50 | 131,2 | 0,0832 | 0,7447 | 0,0673 |
| CNN · Deep Ensemble | 5 | 5 | 13,9 | 0,0862 | 0,7424 | 0,0699 |
