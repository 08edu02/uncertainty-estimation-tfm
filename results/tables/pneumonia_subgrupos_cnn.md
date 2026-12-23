# Resultados por subgrupos: CNN

Cada fila resume un subgrupo del conjunto de prueba y cada celda es la media entre las cinco semillas. El AUROC se promedia sobre las semillas en que está definido. La cobertura conforme es empírica en prueba y la garantía no es condicional al subgrupo. El CSV guarda además la prevalencia, el tamaño medio del conjunto, los conjuntos vacíos y las métricas de todos los métodos.

| Subgrupo | n | Error softmax | ECE Softmax | ECE Temperature scaling | ECE MC Dropout | ECE Deep Ensemble | AUROC Softmax | AUROC Temperature scaling | AUROC MC Dropout | AUROC Deep Ensemble | Cobertura marginal | Cobertura Mondrian |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clase verdadera: normal (0) | 234 | 0,3624 | 0,2479 | 0,2508 | 0,2280 | 0,2340 | 0,4506 | 0,4506 | 0,4254 | 0,4391 | 0,4214 | 0,6103 |
| Clase verdadera: neumonía (1) | 390 | 0,0133 | 0,0129 | 0,0129 | 0,0141 | 0,0128 | 0,9923 | 0,9923 | 0,9911 | 0,9930 | 0,9605 | 0,9241 |
