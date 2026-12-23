# Resultados por subgrupos: Regresión logística

Cada fila resume un subgrupo del conjunto de prueba y cada celda es la media entre las cinco semillas. El AUROC se promedia sobre las semillas en que está definido. La cobertura conforme es empírica en prueba y la garantía no es condicional al subgrupo. El CSV guarda además la prevalencia, el tamaño medio del conjunto, los conjuntos vacíos y las métricas de todos los métodos.

| Subgrupo | n | Error softmax | ECE Softmax | ECE Temperature scaling | ECE Deep Ensemble | AUROC Softmax | AUROC Temperature scaling | AUROC Deep Ensemble | Cobertura marginal | Cobertura Mondrian |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sexo: hombre (1) | 2346 | 0,1986 | 0,0459 | 0,0466 | 0,0457 | 0,6348 | 0,6348 | 0,6359 | 0,8838 | 0,8833 |
| Sexo: mujer (2) | 3644 | 0,1781 | 0,0449 | 0,0444 | 0,0444 | 0,6443 | 0,6443 | 0,6444 | 0,8874 | 0,9017 |
| Educación: nivel 1 (posgrado) | 2188 | 0,1717 | 0,0461 | 0,0459 | 0,0464 | 0,6249 | 0,6249 | 0,6243 | 0,8836 | 0,9023 |
| Educación: nivel 2 (universidad) | 2772 | 0,1929 | 0,0472 | 0,0469 | 0,0461 | 0,6426 | 0,6426 | 0,6433 | 0,8848 | 0,8929 |
| Educación: nivel 3 (secundaria) | 945 | 0,2106 | 0,0443 | 0,0446 | 0,0425 | 0,6491 | 0,6491 | 0,6520 | 0,8897 | 0,8789 |
| Educación: otros (0, 4-6) | 85 | 0,0659 | 0,0522 | 0,0533 | 0,0534 | 0,5847 | 0,5847 | 0,5516 | 0,9412 | 0,9176 |
| Edad: < 30 años | 1949 | 0,2047 | 0,0294 | 0,0303 | 0,0294 | 0,6817 | 0,6817 | 0,6831 | 0,8761 | 0,9026 |
| Edad: 30-39 años | 2294 | 0,1724 | 0,0557 | 0,0549 | 0,0544 | 0,6413 | 0,6413 | 0,6404 | 0,8904 | 0,9016 |
| Edad: 40-49 años | 1256 | 0,1775 | 0,0606 | 0,0609 | 0,0613 | 0,6014 | 0,6014 | 0,6030 | 0,8860 | 0,8939 |
| Edad: ≥ 50 años | 491 | 0,1988 | 0,0933 | 0,0941 | 0,0922 | 0,5903 | 0,5903 | 0,5913 | 0,9043 | 0,8305 |
